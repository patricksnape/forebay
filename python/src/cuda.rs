//! NVDEC video decoding with zero-copy DLPack frames.
use forebay_cuda::dlpack::{self, KDL_CUDA};
use forebay_cuda::{Codec, Decoder, DecoderConfig, Output};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use std::sync::{Arc, Mutex};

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
        let ctx = cudarc::driver::CudaContext::new(device).map_err(err)?;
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
        out.push(Frame {
            shape: dlpack::frame_shape(&f),
            pts: f.pts,
            inner: Mutex::new(Some((f, stream.clone()))),
            device,
        });
    }
    out
}

/// A decoded frame on the GPU. Consume it with `torch.from_dlpack(frame)` (zero-copy, once).
#[pyclass(module = "forebay._forebay")]
pub struct Frame {
    inner: Mutex<Option<(forebay_cuda::Frame, Arc<cudarc::driver::CudaStream>)>>,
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

    /// DLPack export. `stream` is the consumer's CUDA stream (an int); it is made to wait on the
    /// frame's ready event, so no host synchronisation is needed.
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
        if copy == Some(true) {
            return Err(PyValueError::new_err(
                "forebay frames are exported without copying",
            ));
        }
        let (f, producer) = self
            .inner
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("frame already exported"))?;
        if let Some(s) = stream.filter(|&s| s != -1) {
            // 1 = legacy default stream, 2 = per-thread default stream (CUDA array interface rules).
            let consumer = match s {
                1 => std::ptr::null_mut(),
                2 => 0x2 as cudarc::driver::sys::CUstream, // CU_STREAM_PER_THREAD
                p => p as cudarc::driver::sys::CUstream,
            };
            // SAFETY: `consumer` is a stream handle supplied by the consumer per the DLPack protocol;
            // the event is live (owned by the frame).
            let r =
                unsafe { cudarc::driver::sys::cuStreamWaitEvent(consumer, f.ready.cu_event(), 0) };
            if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(PyRuntimeError::new_err(format!(
                    "cuStreamWaitEvent failed: {r:?}"
                )));
            }
        }
        let ptr = f.device_ptr(&producer);
        let mt = dlpack::into_dlpack(f, self.device, ptr);
        // SAFETY: `mt` is a valid DLManagedTensor; the capsule destructor calls its deleter only if
        // the consumer never took ownership (it renames the capsule to "used_dltensor" when it does).
        unsafe {
            let cap =
                pyo3::ffi::PyCapsule_New(mt.cast(), c"dltensor".as_ptr(), Some(capsule_destructor));
            if cap.is_null() {
                if let Some(d) = (*mt).deleter {
                    d(mt);
                }
                return Err(PyErr::fetch(py));
            }
            Ok(Bound::from_owned_ptr(py, cap).cast_into_unchecked())
        }
    }
}

unsafe extern "C" fn capsule_destructor(cap: *mut pyo3::ffi::PyObject) {
    // SAFETY: called by CPython with our capsule; only an unconsumed "dltensor" still owns the tensor.
    unsafe {
        if pyo3::ffi::PyCapsule_IsValid(cap, c"dltensor".as_ptr()) == 1 {
            let mt = pyo3::ffi::PyCapsule_GetPointer(cap, c"dltensor".as_ptr())
                .cast::<dlpack::DLManagedTensor>();
            if let Some(d) = (*mt).deleter {
                d(mt);
            }
        }
    }
}

/// The compute capability (major, minor) of CUDA device `device`, from the driver (no framework
/// needed: forebay.kernels.ensure_compiled compiles for it).
#[pyfunction]
fn cuda_compute_capability(device: usize) -> PyResult<(i32, i32)> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let ctx = cudarc::driver::CudaContext::new(device)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))?;
    let attr = |a| {
        ctx.attribute(a)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))
    };
    Ok((
        attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        attr(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
    ))
}

/// Hand Rust's kernel launcher a cubin Triton compiled for this GPU (forebay.kernels.ensure_compiled):
/// `meta` is forebay.kernels.aot's JSON.
#[pyfunction]
fn register_triton_kernel(name: &str, cubin: Vec<u8>, meta: &str) -> PyResult<()> {
    let m =
        forebay_cuda::triton::Meta::parse(meta).map_err(pyo3::exceptions::PyValueError::new_err)?;
    forebay_cuda::triton::register(name, cubin, m);
    Ok(())
}

/// Where Rust's launcher loads kernel `name` from on device 0 now: "runtime" (a cubin for this GPU)
/// or "baseline" (the embedded PTX).
#[pyfunction]
fn triton_kernel_source(name: &str) -> PyResult<&'static str> {
    let ctx = cudarc::driver::CudaContext::new(0)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))?;
    let k = forebay_cuda::triton::load(&ctx, name)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e:?}")))?;
    Ok(match k.source {
        forebay_cuda::triton::Source::Runtime => "runtime",
        forebay_cuda::triton::Source::Baseline => "baseline",
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VideoDecoder>()?;
    m.add_class::<Frame>()?;
    m.add_function(wrap_pyfunction!(cuda_compute_capability, m)?)?;
    m.add_function(wrap_pyfunction!(register_triton_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(triton_kernel_source, m)?)?;
    Ok(())
}
