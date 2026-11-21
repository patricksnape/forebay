//! forebay-manifest: build a forebay manifest from a Lance dataset.
use clap::Parser;
use std::collections::HashMap;

#[derive(Parser)]
#[command(
    about = "Build a forebay manifest (per-sample byte ranges + planner metadata) from a Lance dataset"
)]
struct Cli {
    /// Lance dataset URI (s3://..., file path, ...).
    uri: String,
    /// Output directory.
    #[arg(long)]
    out: std::path::PathBuf,
    /// Blob columns to locate.
    #[arg(long = "blob", required = true)]
    blobs: Vec<String>,
    /// Columns to carry into the manifest (planner metadata).
    #[arg(long = "column")]
    columns: Vec<String>,
    /// Dataset version to pin (default: latest).
    #[arg(long)]
    version: Option<u64>,
    #[arg(long, default_value_t = 65536)]
    batch_size: usize,
    /// Object-store options, e.g. aws_endpoint=http://localhost:9000.
    #[arg(long = "storage-option", value_parser = kv)]
    storage_options: Vec<(String, String)>,
}

fn kv(s: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .ok_or_else(|| format!("expected K=V, got {s}"))
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let opts = forebay_lance::BuildOptions {
        uri: &cli.uri,
        version: cli.version,
        blob_columns: cli.blobs,
        columns: cli.columns,
        storage_options: cli.storage_options.into_iter().collect::<HashMap<_, _>>(),
        batch_size: cli.batch_size,
    };
    let s = forebay_lance::build(&opts, &cli.out).await?;
    println!(
        "manifest: {} rows, {} objects, {} fragments, v{}, fallback rows {}; open {:.2}s, scan+write {:.2}s; {:.2} MB on disk ({:.1} B/row); peak RSS {:.0} MB",
        s.rows,
        s.objects,
        s.fragments,
        s.dataset_version,
        s.fallback_rows,
        s.open_s,
        s.scan_s,
        s.bytes as f64 / 1e6,
        s.bytes as f64 / s.rows.max(1) as f64,
        peak_rss_mb()
    );
    Ok(())
}
