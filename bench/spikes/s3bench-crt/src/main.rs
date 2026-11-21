//! Same ranged-GET sweep as s3bench, using mountpoint-s3-client (AWS CRT).
//! Note: CRT splits each ranged GET into `part_size` sub-requests and runs them in parallel.
use clap::Parser;
use futures::stream::{self, StreamExt};
use mountpoint_s3_client::config::{AddressingStyle, Allocator, EndpointConfig, S3ClientConfig, Uri};
use mountpoint_s3_client::types::GetObjectParams;
use mountpoint_s3_client::{ObjectClient, S3CrtClient};
use rand::Rng;
use std::{sync::Arc, time::Instant};

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "http://localhost:9000")] endpoint: String,
    #[arg(long, default_value = "bench")] bucket: String,
    #[arg(long, default_value_t = 16)] count: usize,
    #[arg(long, default_value_t = 256)] size_mb: usize,
    #[arg(long, value_delimiter = ',', default_value = "64,256,1024,4096,16384,65536")] read_kb: Vec<u64>,
    #[arg(long, value_delimiter = ',', default_value = "1,4,16,64,256")] conc: Vec<usize>,
    #[arg(long, default_value_t = 1024)] total_mb: u64,
    /// CRT part size in MiB (each GET is split into parts of this size).
    #[arg(long, default_value_t = 8)] part_mb: usize,
    #[arg(long, default_value_t = 10.0)] target_gbps: f64,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p) as usize]
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let ep = EndpointConfig::new("us-east-1")
        .endpoint(Uri::new_from_str(&Allocator::default(), &cli.endpoint).unwrap())
        .addressing_style(AddressingStyle::Path);
    let client = Arc::new(S3CrtClient::new(
        S3ClientConfig::new().endpoint_config(ep).part_size(cli.part_mb << 20).throughput_target_gbps(cli.target_gbps),
    ).unwrap());
    let obj = (cli.size_mb as u64) << 20;
    println!("part_size={}MiB target={}Gbps", cli.part_mb, cli.target_gbps);
    println!("{:>8} {:>5} {:>8} {:>9} {:>9} {:>9}", "read_KiB", "conc", "GB/s", "req/s", "p50_ms", "p99_ms");
    for &rk in &cli.read_kb {
        for &c in &cli.conc {
            let rb = rk << 10;
            let n = ((cli.total_mb << 20) / rb).max(c as u64 * 4).min(20_000);
            let reqs: Vec<(usize, u64)> = (0..n)
                .map(|_| { let mut r = rand::rng(); (r.random_range(0..cli.count), r.random_range(0..(obj - rb) / 4096) * 4096) })
                .collect();
            let t = Instant::now();
            let mut lat: Vec<f64> = stream::iter(reqs)
                .map(|(o, off)| { let client = client.clone(); let bucket = cli.bucket.clone(); async move {
                    let t = Instant::now();
                    let mut resp = client.get_object(&bucket, &format!("blob/{o:04}"), &GetObjectParams::new().range(Some(off..off + rb))).await.unwrap();
                    let mut got = 0u64;
                    while let Some(part) = resp.next().await { got += part.unwrap().data.len() as u64; }
                    assert_eq!(got, rb);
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
