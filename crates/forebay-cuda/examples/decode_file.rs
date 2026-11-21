//! Decode an Annex-B elementary stream with forebay's NVDEC path.
//!
//!   decode_file <file.h264|file.hevc> [--codec h264|hevc] [--chunk BYTES] [--md5 out.txt] [--reps N]
//!
//! `--md5` writes one MD5 per frame of the packed NV12 data, comparable with
//! `ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i X -vf hwdownload,format=nv12 -f framemd5 -`.
use forebay_cuda::{Codec, Decoder, DecoderConfig, Output};
use md5::{Digest, Md5};
use std::io::Write;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let opt = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .map(|i| args[i + 1].clone())
    };
    let codec = match opt("--codec").as_deref().unwrap_or("h264") {
        "hevc" | "h265" => Codec::Hevc,
        _ => Codec::H264,
    };
    let chunk: usize = opt("--chunk")
        .map(|s| s.parse().unwrap())
        .unwrap_or(1 << 20);
    let reps: usize = opt("--reps").map(|s| s.parse().unwrap()).unwrap_or(1);
    let data = std::fs::read(path)?;
    // --rgb native|WxH [--planar]: fused NV12->RGB(+resize) output instead of NV12.
    let output = match opt("--rgb") {
        None => Output::Nv12,
        Some(v) => Output::Rgb {
            size: (v != "native").then(|| {
                let (w, h) = v.split_once('x').unwrap();
                (w.parse().unwrap(), h.parse().unwrap())
            }),
            planar: args.iter().any(|a| a == "--planar"),
        },
    };
    let dump: Option<(u64, String)> =
        opt("--dump-frame").map(|n| (n.parse().unwrap(), opt("--dump-to").unwrap()));
    let ctx = cudarc::driver::CudaContext::new(0)?;
    let mut md5_out = opt("--md5").map(|p| std::fs::File::create(p).unwrap());
    for rep in 0..reps {
        let mut dec = Decoder::new(
            ctx.clone(),
            codec,
            DecoderConfig {
                output,
                ..Default::default()
            },
        )?;
        let mut frames = 0u64;
        let mut host = Vec::new();
        let t = Instant::now();
        let mut drain = |dec: &mut Decoder,
                         host: &mut Vec<u8>,
                         md5_out: &mut Option<std::fs::File>|
         -> Result<(), Box<dyn std::error::Error>> {
            while let Some(f) = dec.next_frame() {
                frames += 1;
                if let Some((n, path)) = &dump
                    && frames - 1 == *n
                {
                    host.resize(f.data.len(), 0);
                    dec.stream().memcpy_dtoh(&f.data, host.as_mut_slice())?;
                    std::fs::write(path, &host[..])?;
                }
                if let Some(out) = md5_out.as_mut() {
                    host.resize(f.data.len(), 0);
                    dec.stream().memcpy_dtoh(&f.data, host.as_mut_slice())?;
                    writeln!(out, "{:x}", Md5::digest(&host[..]))?;
                }
                dec.recycle(f);
            }
            Ok(())
        };
        for c in data.chunks(chunk) {
            dec.feed(c, None)?;
            drain(&mut dec, &mut host, &mut md5_out)?;
        }
        dec.finish()?;
        drain(&mut dec, &mut host, &mut md5_out)?;
        let dt = t.elapsed().as_secs_f64();
        let s = dec.stats();
        println!(
            "rep {rep}: {frames} frames in {dt:.2}s = {:.0} fps (decoded {}, {:.1} MB in)",
            frames as f64 / dt,
            s.pictures_decoded,
            s.bytes_in as f64 / 1e6
        );
        md5_out = None; // only hash the first rep
    }
    Ok(())
}
