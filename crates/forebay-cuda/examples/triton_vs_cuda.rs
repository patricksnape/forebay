//! crop_resize: the CUDA C kernel (NVRTC) vs its Triton port (compiled ahead of time by
//! `python -m forebay.kernels.aot DIR`), both launched from Rust on the same synthetic batch:
//! outputs compared, throughput timed with CUDA events.
//!
//!     cargo run --release -p forebay-cuda --example triton_vs_cuda -- DIR [batch] [iters]
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use forebay_cuda::kernels::{CropDesc, crop_resize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .ok_or("usage: triton_vs_cuda DIR [batch] [iters]")?;
    let batch: usize = args.get(2).map_or(Ok(256), |s| s.parse())?;
    let iters: usize = args.get(3).map_or(Ok(200), |s| s.parse())?;
    let meta: serde_like::Meta = serde_like::read(&format!("{dir}/crop_resize.json"))?;

    let ctx: Arc<CudaContext> = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // Synthetic batch: images 300-620 px, random crops (downscale 1-3x), flips and letterboxes.
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = |m: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % m
    };
    let (dw, dh) = (224i32, 224i32);
    let mut staging: Vec<u8> = Vec::new();
    let mut descs = Vec::with_capacity(batch);
    for b in 0..batch {
        let (w, h) = (300 + next(320) as i32, 300 + next(320) as i32);
        let off = staging.len() as u64;
        staging
            .extend((0..(w * h * 3) as usize).map(|i| ((i * 31 + b * 7) as u64 ^ next(256)) as u8));
        let cw = 150.0 + next(((w - 150) as u64).max(1)) as f32;
        let ch = 150.0 + next(((h - 150) as u64).max(1)) as f32;
        descs.push(CropDesc {
            offset: off,
            width: w,
            height: h,
            x: next(((w as f32 - cw) as u64).max(1)) as f32 - if b % 7 == 0 { 20.0 } else { 0.0 },
            y: next(((h as f32 - ch) as u64).max(1)) as f32,
            w: cw,
            h: ch,
            flip: (next(2) as i32) | if b % 7 == 0 { 2 } else { 0 },
        });
    }
    let d_staging = stream.clone_htod(&staging)?;
    let d_descs: CudaSlice<CropDesc> = stream.clone_htod(&descs)?;
    let n_out = batch * 3 * (dw * dh) as usize;
    let mut out_c: CudaSlice<u8> = stream.alloc_zeros(n_out)?;
    let mut out_t: CudaSlice<u8> = stream.alloc_zeros(n_out)?;

    let k_c = crop_resize(&ctx)?;
    let module = ctx.load_module(cudarc::nvrtc::Ptx::from_file(format!(
        "{dir}/crop_resize.cubin"
    )))?;
    let k_t = module.load_function(&meta.name)?;
    let cfg_c = LaunchConfig {
        grid_dim: (
            (dw as u32).div_ceil(32),
            (dh as u32).div_ceil(8),
            batch as u32,
        ),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    let cfg_t = LaunchConfig {
        grid_dim: (batch as u32, ((dw * dh) as u32).div_ceil(meta.block), 1),
        block_dim: (meta.num_warps * 32, 1, 1),
        shared_mem_bytes: meta.shared,
    };
    assert_eq!(
        meta.params,
        meta.user_params + 2,
        "Triton's ABI: the kernel's args + 2 scratch pointers"
    );
    let null = 0u64; // (Triton's global / profile scratch pointers: unused, size 0)
    let run_c = |out: &mut CudaSlice<u8>| -> Result<(), Box<dyn std::error::Error>> {
        let mut lb = stream.launch_builder(&k_c);
        lb.arg(&d_staging).arg(&d_descs).arg(out).arg(&dw).arg(&dh);
        // SAFETY: crop_resize(staging, descs, out, dw, dh); out holds batch x 3 x dw x dh bytes.
        unsafe { lb.launch(cfg_c) }?;
        Ok(())
    };
    let run_t = |out: &mut CudaSlice<u8>| -> Result<(), Box<dyn std::error::Error>> {
        let mut lb = stream.launch_builder(&k_t);
        // The descriptor array three times: Triton reads it as int64 / int32 / float32 views.
        lb.arg(&d_staging)
            .arg(&d_descs)
            .arg(&d_descs)
            .arg(&d_descs)
            .arg(out)
            .arg(&dw)
            .arg(&dh)
            .arg(&null)
            .arg(&null);
        // SAFETY: the compiled crop_resize(staging, d64, d32, df, out, dw, dh, scratch, scratch).
        unsafe { lb.launch(cfg_t) }?;
        Ok(())
    };
    run_c(&mut out_c)?;
    run_t(&mut out_t)?;
    let (a, b) = (stream.clone_dtoh(&out_c)?, stream.clone_dtoh(&out_t)?);
    let diff: Vec<i32> = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i32 - *y as i32).abs())
        .collect();
    let max = diff.iter().max().copied().unwrap_or(0);
    let n_diff = diff.iter().filter(|&&d| d > 0).count();
    println!(
        "outputs: {} bytes, {} differ ({:.4}%), max diff {max}",
        a.len(),
        n_diff,
        100.0 * n_diff as f64 / a.len() as f64
    );
    for (name, run) in [
        ("cuda c (nvrtc)", &run_c as &dyn Fn(&mut CudaSlice<u8>) -> _),
        ("triton (aot)", &run_t),
    ] {
        for _ in 0..10 {
            run(&mut out_c)?;
        }
        let e0 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let e1 = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        e0.record(&stream)?;
        for _ in 0..iters {
            run(&mut out_c)?;
        }
        e1.record(&stream)?;
        e1.synchronize()?;
        let ms = e0.elapsed_ms(&e1)? as f64 / iters as f64;
        println!(
            "{name:16} {ms:.3} ms per batch of {batch} = {:.0} images/s",
            batch as f64 / ms * 1e3
        );
    }
    Ok(())
}

/// The few fields of the AOT metadata JSON this example needs (no serde dependency).
mod serde_like {
    pub struct Meta {
        pub name: String,
        pub num_warps: u32,
        pub shared: u32,
        pub params: u32,
        pub user_params: u32,
        pub block: u32,
    }

    fn field<'a>(s: &'a str, k: &str) -> Result<&'a str, String> {
        let i = s.find(&format!("\"{k}\"")).ok_or(format!("{k} missing"))?;
        let rest = s[i + k.len() + 2..]
            .trim_start()
            .trim_start_matches(':')
            .trim_start();
        let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
        Ok(rest[..end].trim().trim_matches('"'))
    }

    pub fn read(path: &str) -> Result<Meta, Box<dyn std::error::Error>> {
        let s = std::fs::read_to_string(path)?;
        Ok(Meta {
            name: field(&s, "name")?.to_string(),
            num_warps: field(&s, "num_warps")?.parse()?,
            shared: field(&s, "shared")?.parse()?,
            params: field(&s, "params")?.parse()?,
            user_params: field(&s, "user_params")?.parse()?,
            block: field(&s, "block")?.parse()?,
        })
    }
}
