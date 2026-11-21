//! Ranged-GET throughput sweep against an S3-compatible endpoint (object_store client).
use bytes::Bytes;
use clap::{Parser, Subcommand};
use futures::stream::{self, StreamExt};
use object_store::{aws::AmazonS3Builder, path::Path, ObjectStore, ObjectStoreExt, PutPayload};
use rand::Rng;
use std::{sync::Arc, time::Instant};

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "http://localhost:9000")]
    endpoint: String,
    #[arg(long, default_value = "bench")]
    bucket: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Upload `count` objects of `size_mb` random bytes.
    Put { #[arg(long, default_value_t = 16)] count: usize, #[arg(long, default_value_t = 256)] size_mb: usize },
    /// Random ranged GETs: sweep read sizes (KiB) x concurrency, each cell moves ~`total_mb`.
    Get {
        #[arg(long, default_value_t = 16)] count: usize,
        #[arg(long, default_value_t = 256)] size_mb: usize,
        #[arg(long, value_delimiter = ',', default_value = "64,256,1024,4096,16384,65536")] read_kb: Vec<u64>,
        #[arg(long, value_delimiter = ',', default_value = "1,4,16,64,256")] conc: Vec<usize>,
        #[arg(long, default_value_t = 1024)] total_mb: u64,
    },
}

fn store(cli: &Cli) -> Arc<dyn ObjectStore> {
    Arc::new(
        AmazonS3Builder::new()
            .with_endpoint(&cli.endpoint)
            .with_allow_http(true)
            .with_bucket_name(&cli.bucket)
            .with_region("us-east-1")
            .with_access_key_id("spike")
            .with_secret_access_key("spikespike")
            .build()
            .unwrap(),
    )
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p) as usize]
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let s = store(&cli);
    match cli.cmd {
        Cmd::Put { count, size_mb } => {
            for i in 0..count {
                let mut buf = vec![0u8; size_mb << 20];
                rand::rng().fill(&mut buf[..]);
                let t = Instant::now();
                s.put(&Path::from(format!("blob/{i:04}")), PutPayload::from(Bytes::from(buf))).await.unwrap();
                println!("put {i} {:.2}s", t.elapsed().as_secs_f64());
            }
        }
        Cmd::Get { count, size_mb, ref read_kb, ref conc, total_mb } => {
            let obj = (size_mb as u64) << 20;
            println!("{:>8} {:>5} {:>8} {:>9} {:>9} {:>9}", "read_KiB", "conc", "GB/s", "req/s", "p50_ms", "p99_ms");
            for &rk in read_kb {
                for &c in conc {
                    let rb = rk << 10;
                    let n = ((total_mb << 20) / rb).max(c as u64 * 4).min(20_000);
                    let reqs: Vec<(usize, u64)> = (0..n)
                        .map(|_| { let mut r = rand::rng(); (r.random_range(0..count), r.random_range(0..(obj - rb) / 4096) * 4096) })
                        .collect();
                    let t = Instant::now();
                    let mut lat: Vec<f64> = stream::iter(reqs)
                        .map(|(o, off)| { let s = s.clone(); async move {
                            let t = Instant::now();
                            let b = s.get_range(&Path::from(format!("blob/{o:04}")), off..off + rb).await.unwrap();
                            assert_eq!(b.len() as u64, rb);
                            t.elapsed().as_secs_f64() * 1e3
                        }})
                        .buffer_unordered(c)
                        .collect()
                        .await;
                    let dt = t.elapsed().as_secs_f64();
                    println!("{:>8} {:>5} {:>8.2} {:>9.0} {:>9.1} {:>9.1}", rk, c, (n * rb) as f64 / dt / 1e9, n as f64 / dt, pct(&mut lat, 0.5), pct(&mut lat, 0.99));
                }
            }
        }
    }
}
