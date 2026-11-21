//! CUDA kernels, compiled at runtime with NVRTC (no nvcc needed to build forebay).
use cudarc::driver::{CudaContext, CudaFunction, DriverError};
use cudarc::nvrtc::Ptx;
use std::sync::{Arc, OnceLock};

const NV12_TO_RGB_SRC: &str = include_str!("kernels/nv12_to_rgb.cu");

fn nv12_to_rgb_ptx() -> &'static Result<Ptx, String> {
    static PTX: OnceLock<Result<Ptx, String>> = OnceLock::new();
    PTX.get_or_init(|| cudarc::nvrtc::compile_ptx(NV12_TO_RGB_SRC).map_err(|e| format!("{e:?}")))
}

/// Load the NV12 -> RGB kernel into `ctx`.
pub fn nv12_to_rgb(ctx: &Arc<CudaContext>) -> Result<CudaFunction, DriverError> {
    let ptx = match nv12_to_rgb_ptx() {
        Ok(p) => p.clone(),
        Err(e) => panic!("NVRTC failed to compile nv12_to_rgb.cu (a bug in forebay): {e}"),
    };
    ctx.load_module(ptx)?.load_function("nv12_to_rgb")
}
