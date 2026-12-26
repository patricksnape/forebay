//! NVDEC video decoding with zero-copy DLPack frames.
use forebay_gpu::dlpack::KDL_CUDA;
use forebay_gpu::{Codec, Decoder, DecoderConfig, Output};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use std::sync::{Arc, Mutex};

/// Fail with a clear error (not a panic) when no NVIDIA driver is installed: the CUDA build loads libcuda at
/// run time, so it imports anywhere, and everything that touches a GPU checks first.
pub(crate) fn require_driver() -> PyResult<()> {
    // SAFETY: only loads (or fails to load) the driver library; no CUDA call is made.
    if unsafe { cudarc::driver::sys::is_culib_present() } {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            if cfg!(windows) {
                "no NVIDIA driver found (nvcuda.dll could not be loaded): forebay's GPU lanes and stages need an \
                 NVIDIA GPU and its driver"
            } else {
                "no NVIDIA driver found (libcuda.so.1 could not be loaded): forebay's GPU lanes and stages need an \
                 NVIDIA GPU and its driver"
            },
        ))
    }
}

/// A CUDA context on `device`, after [`require_driver`].
pub(crate) fn context(device: usize) -> PyResult<std::sync::Arc<cudarc::driver::CudaContext>> {
    require_driver()?;
    cudarc::driver::CudaContext::new(device)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
}

/// Whether an NVIDIA driver can be loaded (no GPU work is done).
#[pyfunction]
fn cuda_driver_present() -> bool {
    // SAFETY: as in require_driver.
    unsafe { cudarc::driver::sys::is_culib_present() }
}

/// GPUs visible to this process (CUDA_VISIBLE_DEVICES applied by the driver); 0 without a driver.
#[pyfunction]
fn cuda_device_count() -> usize {
    if !cuda_driver_present() {
        return 0;
    }
    cudarc::driver::result::init()
        .ok()
        .and_then(|_| cudarc::driver::CudaContext::device_count().ok())
        .map_or(0, |n| n.max(0) as usize)
}

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Decodes an H.264/HEVC Annex-B bitstream on the GPU (NVDEC).
#[pyclass(module = "forebay._forebay")]
pub struct VideoDecoder {
    inner: Mutex<Decoder>,
    device: i32,
}

#[pymethods]
impl VideoDecoder {
    /// `output`: "rgb" (HWC uint8), "rgb_planar" (CHW uint8) or "nv12". `size`: (width, height) resize.
    #[new]
    #[pyo3(signature = (codec="h264", output="rgb", size=None, device=0))]
    fn new(codec: &str, output: &str, size: Option<(u32, u32)>, device: usize) -> PyResult<Self> {
        let codec = match codec {
            "h264" | "avc" => Codec::H264,
            "hevc" | "h265" => Codec::Hevc,
            "vp9" => Codec::Vp9,
            "av1" => Codec::Av1,
            c => return Err(PyValueError::new_err(format!("unknown codec {c}"))),
        };
        let output = match output {
            "nv12" if size.is_none() => Output::Nv12,
            "nv12" => return Err(PyValueError::new_err("resize needs an RGB output")),
            "rgb" => Output::Rgb {
                size,
                planar: false,
            },
            "rgb_planar" => Output::Rgb { size, planar: true },
            o => return Err(PyValueError::new_err(format!("unknown output {o}"))),
        };
        let ctx = context(device)?;
        let dec = Decoder::new(
            ctx,
            codec,
            DecoderConfig {
                output,
                ..Default::default()
            },
        )
        .map_err(err)?;
        Ok(Self {
            inner: Mutex::new(dec),
            device: device as i32,
        })
    }

    /// Feed bitstream bytes; returns the frames that became ready (display order).
    fn feed(&self, py: Python<'_>, data: &[u8]) -> PyResult<Vec<Frame>> {
        let device = self.device;
        py.detach(|| {
            let mut d = self.inner.lock().unwrap();
            d.feed(data, None).map_err(err)?;
            Ok(drain(&mut d, device))
        })
    }

    /// Flush at end of stream (or between independent clips); returns the remaining frames.
    fn finish(&self, py: Python<'_>) -> PyResult<Vec<Frame>> {
        let device = self.device;
        py.detach(|| {
            let mut d = self.inner.lock().unwrap();
            d.finish().map_err(err)?;
            Ok(drain(&mut d, device))
        })
    }
}

fn drain(d: &mut Decoder, device: i32) -> Vec<Frame> {
    let stream = d.stream().clone();
    let mut out = Vec::new();
    while let Some(f) = d.next_frame() {
        let (shape, pts) = (f.shape(), f.pts);
        let t = forebay_runtime::device::DeviceTensor::owned(
            stream.context().clone(),
            f.data,
            stream.clone(),
            shape.clone(),
            None,
            forebay_runtime::device::DType::U8,
            Arc::new(f.ready),
        );
        out.push(Frame {
            shape,
            pts,
            inner: Mutex::new(Some(t)),
            device,
        });
    }
    out
}

/// A decoded frame on the GPU. Consume it with `torch.from_dlpack(frame)` (zero-copy, once).
#[pyclass(module = "forebay._forebay")]
pub struct Frame {
    inner: Mutex<Option<forebay_runtime::device::DeviceTensor>>,
    #[pyo3(get)]
    shape: Vec<i64>,
    #[pyo3(get)]
    pts: Option<i64>,
    device: i32,
}

#[pymethods]
impl Frame {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (KDL_CUDA, self.device)
    }

    /// DLPack export (once; forebay's one exporter, as for lane batches): `stream` is the
    /// consumer's CUDA stream, made to wait on the frame's ready event.
    #[pyo3(signature = (stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<isize>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = (max_version, dl_device);
        crate::engine::export_dlpack(py, &self.inner, stream, copy)
    }
}

/// The compute capability (major, minor) of CUDA device `device`, from the driver (no framework
/// needed: forebay.kernels.ensure_compiled compiles for it).
#[pyfunction]
fn cuda_compute_capability(device: usize) -> PyResult<(i32, i32)> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let ctx = context(device)?;
    let attr = |a| {
        ctx.attribute(a)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
    };
    Ok((
        attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
    ))
}

/// Why NVDEC's library (libnvcuvid, from the driver) does not load here; None when it does.
#[pyfunction]
fn nvdec_load_error() -> Option<String> {
    forebay_gpu::nvcuvid::api().err().map(|e| e.to_string())
}

/// What GPU `device` and this install can do: name, compute capability, memory, and whether NVDEC
/// (libnvcuvid, from the driver), nvJPEG (`nvjpeg_lib` or the loader's path; with its backend) and
/// nvCOMP (`nvcomp_lib`) load. Values are the error text when a library does not load.
#[pyfunction]
#[pyo3(signature = (device, nvjpeg_lib=None, nvcomp_lib=None))]
fn cuda_probe<'py>(
    py: Python<'py>,
    device: usize,
    nvjpeg_lib: Option<String>,
    nvcomp_lib: Option<String>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let ctx = context(device)?;
    let e = |e: cudarc::driver::DriverError| PyRuntimeError::new_err(format!("{e:?}"));
    let d = pyo3::types::PyDict::new(py);
    d.set_item("name", ctx.name().map_err(e)?)?;
    d.set_item(
        "compute_capability",
        (
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .map_err(e)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .map_err(e)?,
        ),
    )?;
    d.set_item("memory_bytes", ctx.total_mem().map_err(e)?)?;
    match forebay_gpu::nvcuvid::api() {
        Ok(_) => d.set_item("nvdec", true)?,
        Err(err) => d.set_item("nvdec", format!("error: {err}"))?,
    }
    let jpeg =
        forebay_gpu::nvjpeg::Nvjpeg::load_backend(nvjpeg_lib.as_deref().map(std::path::Path::new));
    match jpeg {
        Ok(n) => d.set_item(
            "nvjpeg",
            match n.backend() {
                forebay_gpu::nvjpeg::Backend::Hardware => "hardware",
                _ => "gpu",
            },
        )?,
        Err(err) => d.set_item("nvjpeg", format!("error: {err}"))?,
    }
    match forebay_gpu::nvcomp::Nvcomp::load(nvcomp_lib.as_deref().map(std::path::Path::new)) {
        Ok(_) => d.set_item("nvcomp", true)?,
        Err(err) => d.set_item("nvcomp", format!("error: {err}"))?,
    }
    Ok(d)
}

/// Wait until all work queued on CUDA device `device` (its primary context, every stream) is done;
/// the GIL is released meanwhile. For callers without an array library (Pipeline.to_dlpack).
#[pyfunction]
fn cuda_synchronize(py: Python<'_>, device: usize) -> PyResult<()> {
    let ctx = context(device)?;
    py.detach(|| ctx.synchronize())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
}

/// Hand Rust's kernel launcher a cubin Triton compiled for this GPU (forebay.kernels.ensure_compiled):
/// `meta` is forebay.kernels.aot's JSON.
#[pyfunction]
fn register_triton_kernel(name: &str, cubin: Vec<u8>, meta: &str) -> PyResult<()> {
    let m =
        forebay_gpu::triton::Meta::parse(meta).map_err(pyo3::exceptions::PyValueError::new_err)?;
    forebay_gpu::triton::register(name, cubin, m);
    Ok(())
}

/// Where Rust's launcher loads kernel `name` from on device 0 now: "runtime" (a cubin for this GPU)
/// or "baseline" (the embedded PTX).
#[pyfunction]
fn triton_kernel_source(name: &str) -> PyResult<&'static str> {
    let ctx = context(0)?;
    let k = forebay_gpu::triton::load(&ctx, name)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))?;
    Ok(match k.source {
        forebay_gpu::triton::Source::Runtime => "runtime",
        forebay_gpu::triton::Source::Baseline => "baseline",
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VideoDecoder>()?;
    m.add_class::<Frame>()?;
    m.add_function(wrap_pyfunction!(cuda_compute_capability, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_driver_present, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_device_count, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_probe, m)?)?;
    m.add_function(wrap_pyfunction!(nvdec_load_error, m)?)?;
    m.add_function(wrap_pyfunction!(register_triton_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(triton_kernel_source, m)?)?;
    Ok(())
}
