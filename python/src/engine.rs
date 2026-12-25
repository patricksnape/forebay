//! Lanes: device batches for training loops (images, video, tensors), exported via DLPack; host
//! batches (HostTensor: DLPack kDLCPU and the buffer protocol) from lanes on the CPU.
use forebay_image::image::PreparedImage;
use forebay_image::image::{
    Extra, ExtraCodec, ImageClips, ImageConfig, ImageLane as Lane, Resize, Source,
};
use forebay_plan::Align;
use forebay_plan::Shuffle;
use forebay_runtime::Rank;
use forebay_runtime::device::{DType, DeviceTensor};
use forebay_source::example::Policy;
use forebay_source::{Engine, Start, Stop};
use forebay_tensor::tensor::{
    PreparedTensor, TensorCodec, TensorConfig, TensorLane as TLane, TensorSpec,
};
use forebay_video::video::{
    AudioOut, Crops, Short, SourceKind, Spacing, VideoConfig, VideoLane as VLane, VideoUnits,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyCapsule, PyDict};
use std::sync::{Arc, Mutex};

pub(crate) fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// A GPU tensor owned by forebay until exported (once) through DLPack. Exporting makes the
/// consumer's stream wait on the tensor's ready event: no host synchronisation.
#[pyclass(module = "forebay._forebay")]
pub struct GpuTensor {
    inner: Mutex<Option<DeviceTensor>>,
    #[pyo3(get)]
    shape: Vec<i64>,
    /// Element strides (None: contiguous).
    #[pyo3(get)]
    strides: Option<Vec<i64>>,
    /// The dtype's name ("uint8", "float32", ...).
    #[pyo3(get)]
    dtype: &'static str,
    /// The CUDA device ordinal.
    #[pyo3(get)]
    device: i32,
}

impl From<DeviceTensor> for GpuTensor {
    fn from(t: DeviceTensor) -> Self {
        GpuTensor {
            shape: t.shape.clone(),
            strides: t.strides.clone(),
            dtype: t.dtype.name(),
            device: t.device,
            inner: Mutex::new(Some(t)),
        }
    }
}

/// The tensor out of `slot` (each forebay tensor is handed over once).
fn take(slot: &Mutex<Option<DeviceTensor>>) -> PyResult<DeviceTensor> {
    slot.lock()
        .unwrap()
        .take()
        .ok_or_else(|| PyRuntimeError::new_err("tensor already exported"))
}

/// A consumer stream argument (DLPack's convention): 1 = the legacy default stream, 2 = the
/// per-thread default stream, else a CUstream handle. 0 is ambiguous and rejected.
fn consumer_stream(stream: isize) -> PyResult<cudarc::driver::sys::CUstream> {
    match stream {
        0 => Err(PyValueError::new_err(
            "stream 0 is ambiguous: pass 1 for the legacy default stream, 2 for the per-thread one, or a CUstream handle",
        )),
        1 => Ok(std::ptr::null_mut()),
        2 => Ok(0x2 as cudarc::driver::sys::CUstream),
        p if p < 0 => Err(PyValueError::new_err("stream: a CUstream handle, 1 or 2")),
        p => Ok(p as cudarc::driver::sys::CUstream),
    }
}

/// The __cuda_array_interface__ typestr of a dtype (None: bfloat16 has none).
fn typestr(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::U8 => "|u1",
        DType::Bool => "|b1",
        DType::I16 => "<i2",
        DType::U16 => "<u2",
        DType::I32 => "<i4",
        DType::I64 => "<i8",
        DType::F16 => "<f2",
        DType::F32 => "<f4",
        DType::F64 => "<f8",
        DType::BF16 => return None,
    })
}

/// A forebay tensor exported to a raw-pointer consumer (GpuTensor.export): the memory at `ptr`
/// stays valid until release() (or a `with` block's end, or garbage collection). The export stream
/// waits for the tensor to be ready; queue all work on that stream: on release the buffer is reused
/// only after the work queued there so far. Also a `__cuda_array_interface__` (v3) producer.
#[pyclass(module = "forebay._forebay")]
pub struct DeviceView {
    inner: Mutex<Option<DeviceTensor>>,
    #[pyo3(get)]
    shape: Vec<i64>,
    #[pyo3(get)]
    strides: Option<Vec<i64>>,
    #[pyo3(get)]
    dtype: &'static str,
    #[pyo3(get)]
    device: i32,
    /// Bytes from the first element to one past the last.
    #[pyo3(get)]
    nbytes: usize,
    /// The stream given to export().
    #[pyo3(get)]
    stream: isize,
    ptr: u64,
    dt: DType,
}

#[pymethods]
impl DeviceView {
    /// The device address of the first element (raises once released).
    #[getter]
    fn ptr(&self) -> PyResult<u64> {
        if self.inner.lock().unwrap().is_none() {
            return Err(PyRuntimeError::new_err("DeviceView already released"));
        }
        Ok(self.ptr)
    }

    #[getter]
    fn released(&self) -> bool {
        self.inner.lock().unwrap().is_none()
    }

    /// Give the memory back to forebay (after the work queued on the export stream so far).
    /// Idempotent.
    fn release(&self, py: Python<'_>) {
        let t = self.inner.lock().unwrap().take();
        py.detach(move || drop(t));
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, py: Python<'_>, _exc: &Bound<'_, pyo3::types::PyTuple>) -> bool {
        self.release(py);
        false
    }

    /// CUDA Array Interface v3 (Numba, CuPy, PyCUDA): strides in bytes; `stream` is the export
    /// stream (a consumer on another stream synchronises with it).
    #[getter]
    fn __cuda_array_interface__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let ts = typestr(self.dt).ok_or_else(|| {
            PyValueError::new_err(
                "bfloat16 has no __cuda_array_interface__ typestr: use DLPack (GpuTensor.__dlpack__)",
            )
        })?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("shape", pyo3::types::PyTuple::new(py, &self.shape)?)?;
        d.set_item("typestr", ts)?;
        d.set_item("data", (self.ptr()?, false))?;
        d.set_item("version", 3)?;
        match &self.strides {
            Some(st) => {
                let b: Vec<i64> = st.iter().map(|s| s * self.dt.size() as i64).collect();
                d.set_item("strides", pyo3::types::PyTuple::new(py, b)?)?
            }
            None => d.set_item("strides", py.None())?,
        }
        d.set_item("stream", self.stream)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "DeviceView({} {:?} on cuda:{}, stream {:#x}{})",
            self.dtype,
            self.shape,
            self.device,
            self.stream,
            if self.released() { ", released" } else { "" }
        )
    }
}

/// A host tensor owned by forebay (a CPU lane's batch, in the lane's staging memory): zero-copy to
/// NumPy (buffer protocol: np.asarray(t)) and to any DLPack consumer (kDLCPU, handed over once).
/// The memory goes back to the lane once the tensor and every array viewing it are gone.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct HostTensor {
    inner: Mutex<Option<forebay_runtime::device::HostTensor>>,
    /// Buffer-protocol views alive (the tensor is not handed over while any is).
    views: std::sync::atomic::AtomicUsize,
    #[pyo3(get)]
    shape: Vec<i64>,
    /// Element strides (None: contiguous).
    #[pyo3(get)]
    strides: Option<Vec<i64>>,
    /// The dtype's name ("uint8", "float32", ...).
    #[pyo3(get)]
    dtype: &'static str,
    dt: DType,
    /// Host address of the first element and the span's bytes.
    ptr: usize,
    span: usize,
    /// Shape and byte strides as the buffer protocol wants them.
    buf_shape: Vec<pyo3::ffi::Py_ssize_t>,
    buf_strides: Vec<pyo3::ffi::Py_ssize_t>,
}

impl From<forebay_runtime::device::HostTensor> for HostTensor {
    fn from(t: forebay_runtime::device::HostTensor) -> Self {
        let es = t.dtype.size() as i64;
        HostTensor {
            views: std::sync::atomic::AtomicUsize::new(0),
            shape: t.shape.clone(),
            strides: t.strides.clone(),
            dtype: t.dtype.name(),
            dt: t.dtype,
            ptr: t.ptr() as usize,
            span: t.span_bytes(),
            buf_shape: t
                .shape
                .iter()
                .map(|&d| d as pyo3::ffi::Py_ssize_t)
                .collect(),
            buf_strides: t
                .element_strides()
                .iter()
                .map(|&x| (x * es) as pyo3::ffi::Py_ssize_t)
                .collect(),
            inner: Mutex::new(Some(t)),
        }
    }
}

/// The buffer-protocol format of a dtype (None: bfloat16 has none).
fn buffer_format(d: DType) -> Option<&'static std::ffi::CStr> {
    Some(match d {
        DType::U8 => c"B",
        DType::Bool => c"?",
        DType::I16 => c"h",
        DType::U16 => c"H",
        DType::I32 => c"i",
        DType::I64 => c"q",
        DType::F16 => c"e",
        DType::F32 => c"f",
        DType::F64 => c"d",
        DType::BF16 => return None,
    })
}

impl HostTensor {
    /// The tensor, taken out to hand it over (not while NumPy arrays / memoryviews view it).
    fn take(&self) -> PyResult<forebay_runtime::device::HostTensor> {
        let mut g = self.inner.lock().unwrap();
        if self.views.load(std::sync::atomic::Ordering::Acquire) > 0 {
            return Err(PyRuntimeError::new_err(
                "HostTensor: arrays still view it (buffer protocol): hand it over before viewing, \
                 or copy the array",
            ));
        }
        g.take()
            .ok_or_else(|| PyRuntimeError::new_err("tensor already exported"))
    }
}

#[pymethods]
impl HostTensor {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (forebay_gpu::dlpack::KDL_CPU, 0)
    }

    /// DLPack export (once, kDLCPU). `stream` must be None or -1 (host memory has no stream).
    #[pyo3(signature = (stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<isize>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = max_version;
        if copy == Some(true) {
            return Err(PyValueError::new_err(
                "forebay tensors are exported without copying",
            ));
        }
        if !matches!(stream, None | Some(-1)) {
            return Err(PyValueError::new_err(
                "HostTensor: host memory takes no stream (stream=None)",
            ));
        }
        if dl_device.is_some_and(|d| d.0 != forebay_gpu::dlpack::KDL_CPU) {
            return Err(PyValueError::new_err(
                "HostTensor: in host memory (kDLCPU); copy it to a device with your array library",
            ));
        }
        let mt = self.take()?.into_dlpack();
        capsule(py, mt)
    }

    /// The device: -1 (host memory).
    #[getter]
    fn device(&self) -> i32 {
        -1
    }

    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    fn __repr__(&self) -> String {
        let gone = self.inner.lock().unwrap().is_none();
        format!(
            "HostTensor({} {:?} on cpu{})",
            self.dtype,
            self.shape,
            if gone { ", handed over" } else { "" }
        )
    }

    /// Bytes from the first element to one past the last the strides reach (= the element bytes
    /// when contiguous).
    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        match self.inner.lock().unwrap().as_ref() {
            Some(_) => Ok(self.span),
            None => Err(PyRuntimeError::new_err("tensor already exported")),
        }
    }

    /// The same bytes as `dtype` (a dtype name) with `shape` (contiguous tensors; the byte count
    /// must match). Consumes this tensor; returns the new one.
    /// The first `n` entries along the leading dimension (a view of the same memory). Consumes the
    /// tensor, as `reinterpret` does.
    fn narrow(&self, n: i64) -> PyResult<HostTensor> {
        let mut t = self.take()?;
        if let Err(e) = t.narrow(n) {
            *self.inner.lock().unwrap() = Some(t);
            return Err(PyValueError::new_err(e.to_string()));
        }
        Ok(HostTensor::from(t))
    }

    fn reinterpret(&self, dtype: &str, shape: Vec<i64>) -> PyResult<HostTensor> {
        let d = DType::parse(dtype).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut t = self.take()?;
        if let Err(e) = t.reinterpret(d, shape) {
            *self.inner.lock().unwrap() = Some(t);
            return Err(PyValueError::new_err(e.to_string()));
        }
        Ok(HostTensor::from(t))
    }

    /// Copy the tensor into `out` (a writable, C-contiguous buffer of exactly `nbytes` bytes).
    /// Consumes the tensor: its memory goes back to forebay.
    fn copy_to_host(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf = pyo3::buffer::PyBuffer::<u8>::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "copy_to_host: `out` must be a writable C-contiguous buffer",
            ));
        }
        let n = buf.len_bytes();
        // (checked before the tensor is taken: a wrong `out` leaves it in the batch)
        let have = self.inner.lock().unwrap().as_ref().map(|t| t.bytes());
        if have.is_some_and(|b| b != n) {
            return Err(PyValueError::new_err(format!(
                "copy_to_host: `out` holds {n} bytes, the tensor {}",
                have.unwrap_or(0)
            )));
        }
        let t = self.take()?;
        let addr = buf.buf_ptr() as usize;
        py.detach(move || {
            // SAFETY: `buf` (held by the caller's frame until we return) is a writable, contiguous
            // buffer of `n` bytes; nothing else writes it while the GIL is released here.
            let dst = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, n) };
            t.copy_to_host(dst)
        })
        .map_err(err)
    }

    /// NumPy's fallback when the buffer protocol fails (NumPy would otherwise make a 0-d object
    /// array): the reason as an error, else the buffer-protocol view (`dtype` / `copy` as NumPy's).
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        slf: &Bound<'py, Self>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let t = slf.get();
        if t.inner.lock().unwrap().is_none() {
            return Err(PyRuntimeError::new_err("tensor already exported"));
        }
        if buffer_format(t.dt).is_none() {
            return Err(PyValueError::new_err(
                "bfloat16 has no NumPy dtype: use DLPack (e.g. ml_dtypes) or reinterpret(\"uint16\", ...)",
            ));
        }
        let np = slf.py().import("numpy")?;
        let kw = pyo3::types::PyDict::new(slf.py());
        kw.set_item("dtype", dtype)?;
        let a = np.call_method(
            "asarray",
            (pyo3::types::PyMemoryView::from(slf.as_any())?,),
            Some(&kw),
        )?;
        if copy == Some(true) {
            return a.call_method0("copy");
        }
        Ok(a)
    }

    /// Buffer protocol (np.asarray(t), memoryview(t)): a writable view of the tensor in place.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        use pyo3::ffi;
        let t = slf.get();
        let fmt = buffer_format(t.dt).ok_or_else(|| {
            pyo3::exceptions::PyBufferError::new_err(
                "bfloat16 has no buffer-protocol format: use DLPack (HostTensor.__dlpack__)",
            )
        })?;
        let contiguous = t.strides.is_none();
        if !contiguous && flags & ffi::PyBUF_STRIDES != ffi::PyBUF_STRIDES {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "HostTensor: strided, the consumer must accept strides",
            ));
        }
        if t.shape.len() > 1 && flags & ffi::PyBUF_F_CONTIGUOUS == ffi::PyBUF_F_CONTIGUOUS {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "HostTensor: C-contiguous, not Fortran-contiguous",
            ));
        }
        let g = t.inner.lock().unwrap();
        if g.is_none() {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "tensor already exported",
            ));
        }
        t.views.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        drop(g);
        // SAFETY: `view` is the caller's Py_buffer to fill. The memory (t.span bytes at t.ptr) stays
        // alive while the exporter lives (view.obj holds a reference) and is not handed over while
        // a view is outstanding (`views`, decremented in __releasebuffer__); shape, strides and
        // format point into this frozen object (or a static) and outlive the view likewise.
        unsafe {
            (*view).buf = t.ptr as *mut std::ffi::c_void;
            (*view).obj = slf.clone().into_any().unbind().into_ptr();
            (*view).len = t.span as ffi::Py_ssize_t;
            (*view).readonly = 0;
            (*view).itemsize = t.dt.size() as ffi::Py_ssize_t;
            (*view).format = if flags & ffi::PyBUF_FORMAT == ffi::PyBUF_FORMAT {
                fmt.as_ptr() as *mut std::os::raw::c_char
            } else {
                std::ptr::null_mut()
            };
            (*view).ndim = t.shape.len() as std::os::raw::c_int;
            (*view).shape = if flags & ffi::PyBUF_ND == ffi::PyBUF_ND {
                t.buf_shape.as_ptr() as *mut ffi::Py_ssize_t
            } else {
                std::ptr::null_mut()
            };
            (*view).strides = if flags & ffi::PyBUF_STRIDES == ffi::PyBUF_STRIDES {
                t.buf_strides.as_ptr() as *mut ffi::Py_ssize_t
            } else {
                std::ptr::null_mut()
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {
        self.views.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

const NO_STREAM: &str = "a GPU array given to a CPU stage: pass one in host memory";

/// Import `obj` (any DLPack producer: PyTorch, JAX, CuPy, NumPy) for work on CUDA stream `stream`:
/// the producer orders its pending writes before that stream (DLPack's stream argument; host
/// arrays take none; `None` takes host arrays only). The returned value owns the producer's tensor until it drops.
pub(crate) fn import_array(
    obj: &Bound<'_, PyAny>,
    stream: Option<&Arc<cudarc::driver::CudaStream>>,
) -> PyResult<forebay_runtime::device::Imported> {
    // forebay's own GPU tensors are read in place, not consumed: a stage reading a batch's labels or fields leaves
    // them in the batch.
    if let Ok(g) = obj.cast::<GpuTensor>() {
        let g = g.borrow();
        let mut inner = g.inner.lock().unwrap();
        let t = inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("tensor already exported"))?;
        let stream = stream.ok_or_else(|| PyValueError::new_err(NO_STREAM))?;
        return forebay_runtime::device::Imported::borrow(t, stream).map_err(err);
    }
    // forebay's host tensors too: through a NumPy view of their buffer (the view holds the tensor, whose open
    // views keep it from being handed over).
    let view;
    let obj = if obj.cast::<HostTensor>().is_ok() {
        view = obj.py().import("numpy")?.call_method1("asarray", (obj,))?;
        &view
    } else {
        obj
    };
    let (dev, _id): (i32, i32) = obj.call_method0("__dlpack_device__")?.extract()?;
    let kw = pyo3::types::PyDict::new(obj.py());
    if dev == 2 {
        let stream = stream.ok_or_else(|| PyValueError::new_err(NO_STREAM))?;
        kw.set_item("stream", stream.cu_stream() as isize)?;
    }
    let cap = obj.call_method("__dlpack__", (), Some(&kw))?;
    let name = c"dltensor";
    // SAFETY: plain capsule API calls on a live object; renaming it marks it consumed (DLPack's
    // consumer protocol), so its destructor no longer calls the deleter: Imported owns it.
    unsafe {
        let p = pyo3::ffi::PyCapsule_GetPointer(cap.as_ptr(), name.as_ptr());
        if p.is_null() {
            return Err(PyErr::fetch(obj.py()));
        }
        if pyo3::ffi::PyCapsule_SetName(cap.as_ptr(), c"used_dltensor".as_ptr()) != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        forebay_runtime::device::Imported::from_raw(p.cast()).map_err(err)
    }
}

#[pymethods]
impl GpuTensor {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (forebay_gpu::dlpack::KDL_CUDA, self.device)
    }

    /// DLPack export (once). `stream` is the consumer's CUDA stream (an int); it is made to wait on
    /// the tensor's ready event, so no host synchronisation is needed.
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
        export_dlpack(py, &self.inner, stream, copy)
    }

    /// The number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    fn __repr__(&self) -> String {
        let gone = self.inner.lock().unwrap().is_none();
        format!(
            "GpuTensor({} {:?} on cuda:{}{})",
            self.dtype,
            self.shape,
            self.device,
            if gone { ", handed over" } else { "" }
        )
    }

    /// Bytes from the first element to one past the last the strides reach (= the element bytes
    /// when contiguous): the size of the host buffer copy_to_host() fills.
    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        let g = self.inner.lock().unwrap();
        Ok(g.as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("tensor already exported"))?
            .span_bytes())
    }

    /// Hand the tensor to a raw-pointer consumer on CUDA stream `stream` (1: the legacy default
    /// stream, 2: the per-thread default stream, else a CUstream handle): the stream waits until
    /// the tensor is ready. Consumes the tensor (like DLPack export).
    fn export(&self, stream: isize) -> PyResult<DeviceView> {
        let s = consumer_stream(stream)?;
        let mut t = take(&self.inner)?;
        t.export_to(Some(s)).map_err(err)?;
        Ok(DeviceView {
            shape: t.shape.clone(),
            strides: t.strides.clone(),
            dtype: t.dtype.name(),
            device: t.device,
            nbytes: t.span_bytes(),
            stream,
            ptr: t.ptr(),
            dt: t.dtype,
            inner: Mutex::new(Some(t)),
        })
    }

    /// The same bytes as `dtype` (a dtype name) with `shape` (contiguous tensors; the byte count
    /// must match). Consumes this tensor; returns the new one.
    /// The first `n` entries along the leading dimension (a view of the same memory). Consumes the
    /// tensor, as `reinterpret` does.
    fn narrow(&self, n: i64) -> PyResult<GpuTensor> {
        let mut t = take(&self.inner)?;
        if let Err(e) = t.narrow(n) {
            *self.inner.lock().unwrap() = Some(t);
            return Err(PyValueError::new_err(e.to_string()));
        }
        Ok(GpuTensor::from(t))
    }

    fn reinterpret(&self, dtype: &str, shape: Vec<i64>) -> PyResult<GpuTensor> {
        let d = DType::parse(dtype).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut t = take(&self.inner)?;
        if let Err(e) = t.reinterpret(d, shape) {
            *self.inner.lock().unwrap() = Some(t);
            return Err(PyValueError::new_err(e.to_string()));
        }
        Ok(GpuTensor::from(t))
    }

    /// Copy the tensor into `out` (a writable, C-contiguous buffer of exactly `nbytes` bytes, e.g.
    /// a NumPy array), after it is ready; returns once done (the GIL is released meanwhile).
    /// Consumes the tensor: its buffer goes back to forebay.
    fn copy_to_host(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf = pyo3::buffer::PyBuffer::<u8>::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "copy_to_host: `out` must be a writable C-contiguous buffer",
            ));
        }
        let n = buf.len_bytes();
        // (checked before the tensor is taken: a wrong `out` leaves it in the batch)
        let have = self.inner.lock().unwrap().as_ref().map(|t| t.bytes());
        if have.is_some_and(|b| b != n) {
            return Err(PyValueError::new_err(format!(
                "copy_to_host: `out` holds {n} bytes, the tensor {}",
                have.unwrap_or(0)
            )));
        }
        let t = take(&self.inner)?;
        let addr = buf.buf_ptr() as usize;
        py.detach(move || {
            // SAFETY: `buf` (held by the caller's frame until we return) is a writable, contiguous
            // buffer of `n` bytes; nothing else writes it while the GIL is released here.
            let dst = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, n) };
            t.copy_to_host(dst)
        })
        .map_err(err)
    }
}

/// The one DLPack export of forebay's device tensors (lane batches, executor outputs, decoded
/// frames): takes the tensor out of `slot` (exported once), makes the consumer's `stream` wait on
/// its ready event (1: the legacy default stream, 2: per-thread default, -1 / None: the consumer
/// synchronises) and wraps it in a "dltensor" capsule.
pub(crate) fn export_dlpack<'py>(
    py: Python<'py>,
    slot: &Mutex<Option<DeviceTensor>>,
    stream: Option<isize>,
    copy: Option<bool>,
) -> PyResult<Bound<'py, PyCapsule>> {
    if copy == Some(true) {
        return Err(PyValueError::new_err(
            "forebay tensors are exported without copying",
        ));
    }
    // DLPack: None / -1 = the consumer synchronises itself; otherwise the stream it will use (validated before the
    // tensor is taken, so a bad value leaves it exportable).
    let consumer = match stream {
        None | Some(-1) => None,
        Some(s) => Some(consumer_stream(s)?),
    };
    let t = take(slot)?;
    let mt = t.into_dlpack(consumer).map_err(err)?;
    capsule(py, mt)
}

/// A "dltensor" capsule owning `mt` (forebay's device and host tensors alike).
fn capsule<'py>(
    py: Python<'py>,
    mt: *mut forebay_gpu::dlpack::DLManagedTensor,
) -> PyResult<Bound<'py, PyCapsule>> {
    // SAFETY: `mt` is a valid DLManagedTensor; the capsule destructor calls its deleter only if the
    // consumer never took ownership (it renames the capsule to "used_dltensor" when it does).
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

unsafe extern "C" fn capsule_destructor(cap: *mut pyo3::ffi::PyObject) {
    // SAFETY: called by CPython with our capsule; only an unconsumed "dltensor" still owns the tensor.
    unsafe {
        if pyo3::ffi::PyCapsule_IsValid(cap, c"dltensor".as_ptr()) == 1 {
            let mt = pyo3::ffi::PyCapsule_GetPointer(cap, c"dltensor".as_ptr())
                .cast::<forebay_gpu::dlpack::DLManagedTensor>();
            if let Some(d) = (*mt).deleter {
                d(mt);
            }
        }
    }
}

struct OrderInner {
    f: Py<PyAny>,
    cache: Mutex<Vec<(u32, std::sync::Arc<Vec<u64>>)>>,
}

impl OrderInner {
    fn epoch(&self, e: u32) -> std::sync::Arc<Vec<u64>> {
        if let Some((_, v)) = self.cache.lock().unwrap().iter().find(|(k, _)| *k == e) {
            return v.clone();
        }
        let bytes: Vec<u8> = Python::attach(|py| {
            self.f
                .call1(py, (e,))
                .and_then(|r| r.extract::<Vec<u8>>(py))
                .unwrap_or_else(|err| panic!("forebay.Order: epoch {e}: {err}"))
        });
        let v = std::sync::Arc::new(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect::<Vec<u64>>(),
        );
        let mut c = self.cache.lock().unwrap();
        if !c.iter().any(|(k, _)| *k == e) {
            if c.len() >= 4 {
                c.remove(0);
            }
            c.push((e, v.clone()));
        }
        v
    }
}

/// Each epoch's units for a plan with an explicit order: `f(epoch)` returns the epoch's unit ids as
/// little-endian uint64 bytes (forebay.Order's wrapper: validated, never raising). Epochs are cached;
/// `prefetch` computes one ahead (before lanes start, so no lane thread waits on Python for it).
#[pyclass(module = "forebay._forebay", frozen)]
pub struct EpochOrders {
    inner: std::sync::Arc<OrderInner>,
}

impl EpochOrders {
    pub(crate) fn order(&self) -> forebay_plan::Order {
        let inner = self.inner.clone();
        forebay_plan::Order::new(move |e| inner.epoch(e))
    }
}

#[pymethods]
impl EpochOrders {
    #[new]
    fn new(f: Py<PyAny>) -> Self {
        EpochOrders {
            inner: std::sync::Arc::new(OrderInner {
                f,
                cache: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Compute (and cache) epoch `e`'s order now; returns its length.
    fn prefetch(&self, e: u32) -> usize {
        self.inner.epoch(e).len()
    }
}

/// The plan's epoch end: 'wrap', 'drop' or 'partial' (forebay.Last's values).
pub(crate) fn parse_draws(s: &str) -> PyResult<forebay_plan::Draws> {
    match s {
        "per-use" => Ok(forebay_plan::Draws::PerUse),
        "per-epoch" => Ok(forebay_plan::Draws::PerEpoch),
        "per-row" => Ok(forebay_plan::Draws::PerRow),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "draws {s:?}: per-use, per-epoch or per-row"
        ))),
    }
}

pub(crate) fn parse_last(s: &str) -> PyResult<forebay_plan::Last> {
    Ok(match s {
        "wrap" => forebay_plan::Last::Wrap,
        "drop" => forebay_plan::Last::Drop,
        "partial" => forebay_plan::Last::Partial,
        _ => {
            return Err(PyValueError::new_err(format!(
                "last: 'wrap', 'drop' or 'partial', not {s:?}"
            )));
        }
    })
}

pub(crate) fn parse_shuffle(s: &str, batch: usize) -> PyResult<Shuffle> {
    match s.split_once(':') {
        None if s == "global" => Ok(Shuffle::GLOBAL),
        None if s == "none" => Ok(Shuffle::NONE),
        Some(("runs", k)) => {
            let k: u64 = k
                .parse()
                .map_err(|_| PyValueError::new_err("shuffle='runs:K'"))?;
            Ok(Shuffle {
                block: k.max(1),
                window: (batch as u64 / k.max(1)).max(1),
            })
        }
        Some(("block", spec)) => {
            let (b, w) = spec.split_once(',').unwrap_or((spec, "64"));
            let p = |v: &str| {
                v.parse::<u64>()
                    .map_err(|_| PyValueError::new_err("shuffle='block:B[,W]'"))
            };
            Ok(Shuffle {
                block: p(b)?.max(1),
                window: p(w)?.max(1),
            })
        }
        _ => Err(PyValueError::new_err(
            "shuffle: 'global', 'none', 'runs:K' or 'block:B[,W]'",
        )),
    }
}

/// Per-item values as little-endian bytes Python views as a NumPy array (writable: a bytearray), one buffer per
/// column instead of a Python object per value.
fn le_buffer<'py, const N: usize>(
    py: Python<'py>,
    v: impl Iterator<Item = [u8; N]>,
) -> Bound<'py, PyByteArray> {
    let bytes: Vec<u8> = v.flatten().collect();
    PyByteArray::new(py, &bytes)
}

/// [`le_buffer`] of int64 values.
pub(crate) fn i64_buffer<'py>(
    py: Python<'py>,
    v: impl Iterator<Item = i64>,
) -> Bound<'py, PyByteArray> {
    le_buffer(py, v.map(i64::to_le_bytes))
}

/// A NumPy array's memory for a lane's `Pipeline.fields` column: read by the lane without the GIL, kept alive (and
/// unchanged: forebay owns the array) by the buffer.
struct FieldValues {
    buf: pyo3::buffer::PyBuffer<u8>,
}

impl AsRef<[u8]> for FieldValues {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: a C-contiguous buffer of len_bytes, alive while `buf` holds it.
        unsafe { std::slice::from_raw_parts(self.buf.buf_ptr() as *const u8, self.buf.len_bytes()) }
    }
}

/// A lane's `fields=` argument: per column (name, a C-contiguous uint8 view of the values, the values' dtype
/// name, and for a list column (a C-contiguous int64 array of offsets, the offsets' key, the lengths' key)).
/// A list column's offsets, the keys of the batch's offsets and lengths, one row's shape, and the rows to pad to.
type FieldListArg<'py> = (Bound<'py, PyAny>, String, String, Vec<i64>, Option<usize>);
pub(crate) type FieldArgs<'py> =
    Vec<(String, Bound<'py, PyAny>, String, Option<FieldListArg<'py>>)>;

/// A C-contiguous buffer of `values` (a field's).
fn field_buffer(name: &str, values: &Bound<'_, PyAny>) -> PyResult<FieldValues> {
    let buf = pyo3::buffer::PyBuffer::<u8>::get(values)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "fields: {name}: values must be C-contiguous"
        )));
    }
    Ok(FieldValues { buf })
}

/// `Pipeline.fields` columns of a lane's `fields=` argument ([`FieldArgs`]).
pub(crate) fn field_columns(
    fields: FieldArgs<'_>,
) -> PyResult<Vec<forebay_runtime::device::FieldColumn>> {
    fields
        .into_iter()
        .map(|(name, values, dtype, list)| {
            let values = field_buffer(&name, &values)?;
            let dtype = DType::parse(&dtype)
                .map_err(|e| PyValueError::new_err(format!("fields: {name}: {e}")))?;
            let list = match list {
                None => None,
                Some((offsets, offsets_key, length_key, row, pad)) => {
                    let offsets = field_buffer(&name, &offsets)?;
                    let n = offsets.as_ref().len();
                    let rows = n / 8;
                    let size = dtype.size() * row.iter().product::<i64>().max(0) as usize;
                    let ok = n.is_multiple_of(8) && rows >= 1 && {
                        let o = |r: usize| {
                            i64::from_le_bytes(offsets.as_ref()[r * 8..r * 8 + 8].try_into().unwrap())
                        };
                        o(0) == 0
                            && (1..rows).all(|r| o(r) >= o(r - 1))
                            && size > 0
                            && o(rows - 1) as usize * size == values.as_ref().len()
                    };
                    if !ok {
                        return Err(PyValueError::new_err(format!(
                            "fields: {name}: list offsets must be int64, from 0, non-decreasing, ending at the \
                             values' length"
                        )));
                    }
                    Some(forebay_runtime::device::FieldList {
                        row,
                        pad,
                        offsets: std::sync::Arc::new(offsets),
                        offsets_key,
                        length_key,
                    })
                }
            };
            Ok(forebay_runtime::device::FieldColumn {
                name,
                values: std::sync::Arc::new(values),
                dtype,
                list,
            })
        })
        .collect()
}

/// One gathered field output: key, little-endian values, numpy dtype name, shape.
type GatheredField<'py> = (String, Bound<'py, PyByteArray>, &'static str, Vec<i64>);

/// The `Pipeline.fields` gather of lanes that assemble their batches in Python (fields alone, raw bytes, the
/// Python stage, decoders): the engine lanes' gather, run on the caller's thread.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct FieldGather {
    cols: Vec<forebay_runtime::device::FieldColumn>,
}

#[pymethods]
impl FieldGather {
    #[new]
    fn new(fields: FieldArgs<'_>) -> PyResult<Self> {
        Ok(FieldGather {
            cols: field_columns(fields)?,
        })
    }

    /// The fields of `rows` (int64): per output (key, little-endian values, numpy dtype name, shape); the rows
    /// from `valid` on (a partial batch's padding) hold empty lists.
    fn gather<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        valid: usize,
    ) -> PyResult<Vec<GatheredField<'py>>> {
        let rows = crate::borrowed::Borrowed::<i64>::get(rows, "FieldGather.gather: rows")?;
        let idx: Vec<u64> = rows.slice().iter().map(|&r| r.max(0) as u64).collect();
        // (without the GIL, as NumPy's gathers: the Python stage's reader thread runs meanwhile)
        let got = py
            .detach(|| forebay_runtime::device::gather_fields(&self.cols, &idx, valid))
            .map_err(err)?;
        Ok(got
            .into_iter()
            .map(|(name, bytes, dtype, shape)| {
                (name, PyByteArray::new(py, &bytes), dtype.name(), shape)
            })
            .collect())
    }
}

/// A lane that is dropped with the GIL released.
///
/// Dropping a lane stops and joins its threads, and those threads can be waiting for the GIL (an IO task computing
/// a `forebay.Order` epoch calls into Python). Python drops the lane object with the GIL held, so the join would
/// wait for a thread that waits for the GIL. During interpreter shutdown, when the GIL cannot be released, the
/// lane is dropped as it is.
pub(crate) struct Unattached<T: Send>(std::mem::ManuallyDrop<T>);

impl<T: Send> Unattached<T> {
    pub(crate) fn new(v: T) -> Self {
        Unattached(std::mem::ManuallyDrop::new(v))
    }
}

impl<T: Send> std::ops::Deref for Unattached<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Send> std::ops::DerefMut for Unattached<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Send> Drop for Unattached<T> {
    fn drop(&mut self) {
        // SAFETY: taken once, here; the field is not used after this.
        let v = unsafe { std::mem::ManuallyDrop::take(&mut self.0) };
        let _ = Python::try_attach(|py| py.detach(move || drop(v)));
    }
}

/// Run `f` on a lane under its lock, with the GIL released while waiting for the lock. `next` holds the lock for a
/// whole batch, and a batch can call back into Python (a `Plan(order=)` epoch), so waiting for the lock with the
/// GIL held deadlocks: every lane method takes the lock through this.
pub(crate) fn locked<L: Send, R: Send>(
    py: Python<'_>,
    lane: &Mutex<L>,
    f: impl FnOnce(&mut L) -> R + Send,
) -> R {
    py.detach(|| f(&mut lane.lock().unwrap()))
}

/// Run `f` on an open lane under its lock (as [`locked`]); raises once `close` freed the lane.
pub(crate) fn open_lane<L: Send, R: Send>(
    py: Python<'_>,
    lane: &Mutex<Option<L>>,
    kind: &str,
    f: impl FnOnce(&mut L) -> R + Send,
) -> PyResult<R> {
    py.detach(|| lane.lock().unwrap().as_mut().map(f))
        .ok_or_else(|| closed(kind))
}

/// The error of a call on a closed lane.
pub(crate) fn closed(kind: &str) -> PyErr {
    PyRuntimeError::new_err(format!("forebay: the {kind} engine is closed"))
}

/// A lane its methods share without a lock (reads run in parallel): each call holds its own reference ([`Held`]),
/// so `close` frees the lane once the calls in flight return; whoever drops the last reference frees it with the
/// GIL released.
pub(crate) struct Shared<T: Send + Sync> {
    lane: Mutex<Option<Arc<T>>>,
    kind: &'static str,
}

impl<T: Send + Sync> Shared<T> {
    pub(crate) fn new(v: T, kind: &'static str) -> Self {
        Shared {
            lane: Mutex::new(Some(Arc::new(v))),
            kind,
        }
    }

    /// The open lane; raises once closed.
    pub(crate) fn get(&self) -> PyResult<Held<T>> {
        let l = self.lane.lock().unwrap().clone();
        l.map(|a| Held(Some(a))).ok_or_else(|| closed(self.kind))
    }

    /// Take the lane out (later calls raise) and drop this reference.
    pub(crate) fn close(&self, py: Python<'_>) {
        let l = Held(self.lane.lock().unwrap().take());
        py.detach(move || drop(l));
    }
}

impl<T: Send + Sync> Drop for Shared<T> {
    fn drop(&mut self) {
        drop(Held(self.lane.get_mut().unwrap().take()));
    }
}

/// A call's reference to a [`Shared`] lane: the last one frees the lane with the GIL released.
pub(crate) struct Held<T: Send + Sync>(Option<Arc<T>>);

impl<T: Send + Sync> std::ops::Deref for Held<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0.as_ref().expect("a held engine")
    }
}

impl<T: Send + Sync> Drop for Held<T> {
    fn drop(&mut self) {
        // (only the last reference frees the lane: the others drop at no cost, with the GIL as it is)
        if let Some(v) = self.0.take().and_then(Arc::into_inner) {
            let _ = Python::try_attach(|py| py.detach(move || drop(v)));
        }
    }
}

/// Take the lane out (later calls raise [`closed`]) and drop it with the GIL released: for a lane with no `finish`.
pub(crate) fn drop_lane<L: Send>(py: Python<'_>, lane: &Mutex<Option<L>>) {
    py.detach(|| drop(lane.lock().unwrap().take()));
}

/// Take the lane out (later calls raise [`closed`]), finish it and free it, all with the GIL released; a second
/// call does nothing.
pub(crate) fn close_lane<L: Engine<Error: std::fmt::Display + Send> + Send>(
    py: Python<'_>,
    lane: &Mutex<Option<L>>,
) -> PyResult<()> {
    py.detach(|| {
        let Some(mut l) = lane.lock().unwrap().take() else {
            return Ok(());
        };
        let r = l.finish();
        drop(l);
        r
    })
    .map_err(err)
}

/// A batch's failed examples: those replaced, as (slot, source slot) pairs, and the slots delivered zeroed with their
/// planned identity (see `forebay_source::example`).
type Settled = (Vec<(usize, usize)>, Vec<usize>);

/// (step, images, positions, (rows, failures, crops as f32 x, y, w, h per image (bytes), flips as one byte per image
/// (empty: not drawn), extra, units, epochs, valid items), [(field, tensor)], short-edge (height, width) per item
/// (empty otherwise), failed examples ([`Settled`]), draw keys (from a delivery thread), where the elements a
/// stage kept come from as (key, (slot, index) pairs, elements per slot)); positions, rows, units, epochs,
/// sizes and draw keys as int64 buffers.
pub(crate) type NextBatch<'py> = (
    u64,
    LaneTensor,
    Bound<'py, PyByteArray>,
    (
        Bound<'py, PyByteArray>,
        usize,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Option<LaneTensor>,
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
        u64,
    ),
    Vec<(String, LaneTensor)>,
    Bound<'py, PyByteArray>,
    Settled,
    Option<Bound<'py, PyByteArray>>,
    Vec<(String, Bound<'py, PyByteArray>, Vec<usize>)>,
    // (each further output's images, crops and flips)
    Vec<(LaneTensor, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
);
/// A lane batch's tensor as Python receives it: a GpuTensor, or a HostTensor from a CPU lane.
#[derive(IntoPyObject)]
pub enum LaneTensor {
    Gpu(GpuTensor),
    Host(HostTensor),
}

impl From<forebay_runtime::device::BatchTensor> for LaneTensor {
    fn from(t: forebay_runtime::device::BatchTensor) -> Self {
        match t {
            forebay_runtime::device::BatchTensor::Cuda(t) => LaneTensor::Gpu(t.into()),
            forebay_runtime::device::BatchTensor::Host(t) => LaneTensor::Host(t.into()),
        }
    }
}

/// Image clip units: (first row, frames, box [x0, y0, x1, y1]).
type ClipUnits = Vec<(u64, u32, [f32; 4])>;

/// Image training lane (RandomResizedCrop + flip -> uint8 [B, 3, H, W] on the GPU).
/// A window-plan spec from the Python arguments (None: classic plan).
pub(crate) fn window_spec(
    window_reuse: u32,
    window_pool_mb: u64,
    window_block_mb: u64,
    rule: &str,
    rule_policy: &str,
    groups: Option<Vec<u32>>,
) -> PyResult<Option<forebay_runtime::window_io::WindowSpec>> {
    use forebay_plan::Policy;
    use forebay_runtime::window_io::{RuleSpec, WindowSpec};
    if window_reuse == 0 && rule == "none" {
        return Ok(None);
    }
    let policy = match rule_policy {
        "carry" => Policy::Carry,
        "relax" => Policy::Relax,
        "strict" => Policy::Strict,
        o => {
            return Err(PyValueError::new_err(format!(
                "rule_policy {o}: carry, relax or strict"
            )));
        }
    };
    let rule = match rule.split_once(':') {
        None if rule == "none" => RuleSpec::None,
        None if rule == "homogeneous" => RuleSpec::Homogeneous(policy),
        None if rule == "distinct" => RuleSpec::Distinct(policy),
        Some(("perbatch", k)) => RuleSpec::PerBatch(
            k.parse()
                .map_err(|_| PyValueError::new_err("rule='perbatch:K'"))?,
            policy,
        ),
        _ => {
            return Err(PyValueError::new_err(
                "rule: 'none', 'homogeneous', 'distinct' or 'perbatch:K'",
            ));
        }
    };
    Ok(Some(WindowSpec {
        reuse: window_reuse.max(1),
        pool_bytes: window_pool_mb << 20,
        block_bytes: window_block_mb << 20,
        rule,
        groups: groups.map(std::sync::Arc::new),
        unit_bytes: None,
        plan: None,
    }))
}

/// A window plan built once for a pipeline: the planners that preview it and the lanes that read it all take this
/// one plan (`window_plan=`), so a preview, the delivered steps and every lane of a join compose the same batches.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct WindowPlan(pub(crate) std::sync::Arc<forebay_plan::WindowPlan>);

#[pymethods]
impl WindowPlan {
    /// The units (rows) the plan covers.
    #[getter]
    fn units(&self) -> u64 {
        self.0.layout().units()
    }

    /// The stored bytes of each of the plan's blocks.
    #[getter]
    fn block_bytes(&self) -> Vec<u64> {
        let l = self.0.layout();
        (0..l.blocks()).map(|b| l.block_bytes(b)).collect()
    }

    /// Whether `other` is this very plan (not an equal one).
    fn same(&self, other: PyRef<'_, WindowPlan>) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The local manifest directory of the dataset at `uri` (a remote dataset's is fetched).
pub(crate) fn manifest_dir(
    uri: &str,
    endpoint: Option<&str>,
    region: &str,
    manifest: Option<&std::path::PathBuf>,
) -> forebay_runtime::Result<std::path::PathBuf> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(forebay_runtime::dataset::Dataset::open(uri, endpoint, region, manifest, &rt)?.manifest)
}

/// Set a lane's window spec from the plan: the columns whose stored bytes size its windows (read from the manifest
/// in `dir`), and the window plan the pipeline shares. Either without a window spec is an error.
fn sized_window(
    py: Python<'_>,
    window: Option<&mut forebay_runtime::window_io::WindowSpec>,
    columns: Option<Vec<String>>,
    plan: Option<PyRef<'_, WindowPlan>>,
    dir: impl FnOnce() -> forebay_runtime::Result<std::path::PathBuf> + Send,
) -> PyResult<()> {
    let Some(w) = window else {
        if columns.is_some() || plan.is_some() {
            return Err(PyValueError::new_err(
                "window_columns and window_plan need a window plan (a StorageWindow or a rule)",
            ));
        }
        return Ok(());
    };
    if let Some(c) = columns {
        let bytes = py
            .detach(|| forebay_runtime::window_io::column_bytes(&dir()?, &c))
            .map_err(err)?;
        w.unit_bytes = Some(std::sync::Arc::new(bytes));
    }
    if let Some(p) = plan {
        w.plan = Some(p.0.clone());
    }
    Ok(())
}

/// [`sized_window`] for an image lane or planner: columns need a dataset's manifest (not a pack).
fn image_window(
    py: Python<'_>,
    cfg: &mut forebay_image::image::ImageConfig,
    columns: Option<Vec<String>>,
    plan: Option<PyRef<'_, WindowPlan>>,
) -> PyResult<()> {
    let at = match &cfg.source {
        forebay_image::image::Source::Manifest {
            uri,
            endpoint,
            region,
        } => Some((uri.clone(), endpoint.clone(), region.clone())),
        _ => None,
    };
    if at.is_none() && columns.is_some() {
        return Err(PyValueError::new_err(
            "window columns: windows sized by named columns need a dataset's manifest",
        ));
    }
    sized_window(py, cfg.window.as_mut(), columns, plan, move || {
        let (uri, endpoint, region) = at.expect("checked above");
        manifest_dir(&uri, endpoint.as_deref(), &region, None)
    })
}

/// A lane's device from the Python argument: a CUDA ordinal, or None for the CPU.
fn device_of(device: Option<usize>) -> forebay_runtime::device::Device {
    match device {
        None => forebay_runtime::device::Device::Cpu,
        Some(d) => forebay_runtime::device::Device::Cuda(d),
    }
}

/// The image lane's configuration from the Python arguments (ImageLane and ImagePlanner).
/// An image lane's sample layout from its wire form, (channels, "u8" / "u16" / "f32", whether samples are values);
/// None: 8-bit RGB.
fn parse_pixels(p: Option<(u32, String, bool)>) -> PyResult<forebay_codec::image::native::Pixels> {
    use forebay_codec::image::native::{Depth, Pixels};
    let Some((channels, depth, values)) = p else {
        return Ok(Pixels::RGB8);
    };
    let depth = match depth.as_str() {
        "u8" => Depth::U8,
        "u16" => Depth::U16,
        "f32" => Depth::F32,
        o => {
            return Err(PyValueError::new_err(format!(
                "pixels depth {o}: u8, u16 or f32"
            )));
        }
    };
    Ok(Pixels {
        channels,
        depth,
        values,
    })
}

#[allow(clippy::too_many_arguments)]
fn image_cfg(
    source: &str,
    batch: usize,
    size: (u32, u32),
    seed: u64,
    start_step: u64,
    dp_size: u64,
    dp_rank: u64,
    shuffle: &str,
    scale: (f64, f64),
    ratio: (f64, f64),
    flip: bool,
    dct_scaling: bool,
    threads: usize,
    lookahead: usize,
    device: Option<usize>,
    max_batches_out: usize,
    io_limit: usize,
    endpoint: Option<String>,
    region: &str,
    kind: &str,
    resize: &str,
    clip_frames: u32,
    clip_units: Option<ClipUnits>,
    clip_jitter: (f32, f32),
    clip_extra: Option<(String, usize, String, usize)>,
    staging_mb: usize,
    clip_extra_rows: Option<Vec<u64>>,
    format: &str,
    gpu_decompress: bool,
    nvcomp_lib: Option<std::path::PathBuf>,
    merge_batches: usize,
    window_reuse: u32,
    window_pool_mb: u64,
    window_block_mb: u64,
    rule: &str,
    rule_policy: &str,
    weights: Option<Vec<f64>>,
    mixture: Option<MixtureT>,
    last: &str,
    draws: &str,
    order: Option<Py<EpochOrders>>,
    groups: Option<Vec<u32>>,
) -> PyResult<ImageConfig> {
    let src = match (kind, source.strip_prefix("s3://")) {
        ("manifest", _) => Source::Manifest {
            uri: source.into(),
            endpoint,
            region: region.into(),
        },
        ("pack", Some(rest)) => {
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            Source::S3 {
                endpoint,
                bucket: bucket.into(),
                prefix: prefix.into(),
                region: region.into(),
            }
        }
        ("pack", None) => Source::File(source.into()),
        _ => return Err(PyValueError::new_err("kind: 'manifest' or 'pack'")),
    };
    let shuffle = parse_shuffle(shuffle, batch)?;
    let mut cfg = ImageConfig::new(src, batch);
    cfg.size = size;
    cfg.seed = seed;
    cfg.start_step = start_step;
    let extra = match clip_extra {
        None => None,
        Some((blob, bytes, codec, elem)) => Some(Extra {
            blob,
            bytes,
            codec: match codec.as_str() {
                "raw" => ExtraCodec::Raw,
                "shuffle-zstd" => ExtraCodec::ShuffleZstd { elem: elem.max(1) },
                "fbzc" => ExtraCodec::Fbzc,
                o => {
                    return Err(PyValueError::new_err(format!(
                        "extra codec {o}: raw, shuffle-zstd or fbzc"
                    )));
                }
            },
        }),
    };
    cfg.clips = clip_units.map(|units| ImageClips {
        frames: clip_frames.max(1),
        units,
        jitter: clip_jitter,
        extra,
        extra_rows: clip_extra_rows.unwrap_or_default(),
    });
    cfg.staging_bytes = staging_mb << 20;
    cfg.format = image_format(format)?;
    cfg.gpu_decompress = gpu_decompress;
    cfg.merge_batches = merge_batches;
    cfg.weights = weights;
    cfg.mixture = mixture_spec(mixture)?;
    cfg.last = parse_last(last)?;
    cfg.draws = parse_draws(draws)?;
    cfg.order = order.map(|o| o.get().order());
    cfg.window = window_spec(
        window_reuse,
        window_pool_mb,
        window_block_mb,
        rule,
        rule_policy,
        groups,
    )?;
    cfg.nvcomp_lib = nvcomp_lib;
    cfg.rank = Rank {
        size: dp_size.max(1),
        rank: dp_rank,
    };
    cfg.shuffle = shuffle;
    cfg.scale = scale;
    cfg.ratio = ratio;
    cfg.flip = flip;
    cfg.dct_scaling = dct_scaling;
    cfg.resize = match resize {
        "gpu" => Resize::Gpu,
        "cpu" => Resize::Cpu,
        _ => return Err(PyValueError::new_err("resize: 'gpu' or 'cpu'")),
    };
    cfg.threads = threads;
    cfg.lookahead = lookahead;
    cfg.device = device_of(device);
    cfg.max_batches_out = max_batches_out;
    cfg.io_limit = io_limit;
    Ok(cfg)
}

fn read_plan_dict(
    r: &forebay_image::image::ReadPlan,
) -> std::collections::HashMap<&'static str, u64> {
    [
        ("steps", r.steps),
        ("samples", r.samples),
        ("reads", r.reads),
        ("bytes", r.bytes),
        ("fetched", r.fetched),
        ("gets", r.gets),
        ("baked_gets", r.baked_gets),
        ("window", r.window),
        ("adjacent_same_label_ppm", r.adjacent_same_label_ppm),
        ("chance_same_label_ppm", r.chance_same_label_ppm),
    ]
    .into_iter()
    .collect()
}

#[pyclass(module = "forebay._forebay")]
pub struct ImageLane {
    /// Its delivery thread (`deliver`), which ends before the lane.
    delivery: Unattached<crate::delivery::Thread>,
    /// None once closed: `close` frees the engine at once, not when the object is collected.
    pub(crate) lane: Unattached<Arc<Mutex<Option<Lane>>>>,
    /// The lane's stop handle, outside its lock: `close` signals it before it waits for the lock.
    pub(crate) stop: Stop,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl ImageLane {
    #[new]
    #[pyo3(signature = (source, batch, size=(224, 224), seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global",
        scale=(0.08, 1.0), ratio=(0.75, 4.0 / 3.0), flip=true, dct_scaling=true, threads=6,
        lookahead=4, device=Some(0), max_batches_out=4, io_limit=16, endpoint=None, region="us-east-1",
        kind="manifest", resize="gpu", clip_frames=0, clip_units=None,
        clip_jitter=(0.0, 0.0), clip_extra=None, staging_mb=0, clip_extra_rows=None, format="auto", gpu_decompress=false, nvcomp_lib=None, merge_batches=0, window_reuse=0,
        window_pool_mb=256, window_block_mb=16, rule="none", rule_policy="carry", weights=None, mixture=None, last="wrap", draws="per-use", order=None,
        groups=None, gpu_pool_mb=0, crop_mode="random_resized", crop_resize=None, letterbox=false, buckets=None, sample_buckets=None, blob="image", tuning=None, window_columns=None, window_plan=None, jpeg_decode="cpu", jpeg_share=0.25, nvjpeg_lib=None, short_edge=None, item_sizes=None, interpolation="bilinear", fields=None, pixels=None, jpeg2000="cpu", nvjpeg2k_lib=None, tiff="cpu", nvtiff_lib=None, pool_sizes=None, on_failure="replace", report_failures=false, failure_log=None, feed=None, media=None, draw_salt=0, more=Vec::new(), sets=None, points=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        source: &str,
        batch: usize,
        size: (u32, u32),
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        scale: (f64, f64),
        ratio: (f64, f64),
        flip: bool,
        dct_scaling: bool,
        threads: usize,
        lookahead: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        kind: &str,
        resize: &str,
        clip_frames: u32,
        clip_units: Option<ClipUnits>,
        clip_jitter: (f32, f32),
        clip_extra: Option<(String, usize, String, usize)>,
        staging_mb: usize,
        clip_extra_rows: Option<Vec<u64>>,
        format: &str,
        gpu_decompress: bool,
        nvcomp_lib: Option<std::path::PathBuf>,
        merge_batches: usize,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        groups: Option<Values<u32>>,
        gpu_pool_mb: usize,
        crop_mode: &str,
        crop_resize: Option<Vec<u32>>,
        letterbox: bool,
        buckets: Option<Vec<(u32, u32)>>,
        sample_buckets: Option<Vec<u32>>,
        blob: &str,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        window_columns: Option<Vec<String>>,
        window_plan: Option<PyRef<'_, WindowPlan>>,
        jpeg_decode: &str,
        jpeg_share: f32,
        nvjpeg_lib: Option<std::path::PathBuf>,
        short_edge: Option<(Vec<u32>, u32, u32)>,
        item_sizes: Option<Vec<(u32, u32)>>,
        interpolation: &str,
        fields: Option<FieldArgs<'_>>,
        pixels: Option<(u32, String, bool)>,
        jpeg2000: &str,
        nvjpeg2k_lib: Option<std::path::PathBuf>,
        tiff: &str,
        nvtiff_lib: Option<std::path::PathBuf>,
        pool_sizes: Option<Vec<(u32, u32)>>,
        on_failure: &str,
        report_failures: bool,
        failure_log: Option<PyRef<'_, crate::failures::FailureLog>>,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
        media: Option<PyRef<'_, crate::media::MediaFeed>>,
        draw_salt: u64,
        more: Vec<OutputArg>,
        sets: Option<PyRef<'_, crate::sets::SetPlanner>>,
        points: Option<Values<f32>>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        // (fed by a media plan: its image steps, each one bucket of its own batch size)
        let (batch, start_step) = match &media {
            Some(m) => (m.largest_batch() as usize, m.first_step()),
            None => (
                sets.as_ref().map_or(batch, |p| p.plan.most_rows() as usize),
                start_step,
            ),
        };
        if device.is_some() {
            crate::cuda::require_driver()?;
        }
        let mut cfg = image_cfg(
            source,
            batch,
            size,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            scale,
            ratio,
            flip,
            dct_scaling,
            threads,
            lookahead,
            device,
            max_batches_out,
            io_limit,
            endpoint,
            region,
            kind,
            resize,
            clip_frames,
            clip_units,
            clip_jitter,
            clip_extra,
            staging_mb,
            clip_extra_rows,
            format,
            gpu_decompress,
            nvcomp_lib,
            merge_batches,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            weights,
            mixture,
            last,
            draws,
            order,
            groups,
        )?;
        cfg.draw_salt = draw_salt;
        cfg.more = parse_outputs(more)?;
        cfg.pixels = parse_pixels(pixels)?;
        cfg.fields = field_columns(fields.unwrap_or_default())?;
        cfg.failures = Policy::parse(on_failure, report_failures).map_err(err)?;
        cfg.failure_log = failure_log.map(|l| l.0.clone()).unwrap_or_default();
        cfg.tuning = tuning_of(tuning.as_ref())?;
        image_window(py, &mut cfg, window_columns, window_plan)?;
        cfg.jpeg = match jpeg_decode {
            "cpu" => forebay_image::image::JpegDecode::Cpu,
            "gpu" => forebay_image::image::JpegDecode::Gpu,
            "hardware" => {
                if !(0.0..=1.0).contains(&jpeg_share) {
                    return Err(PyValueError::new_err("jpeg_share: a fraction in [0, 1]"));
                }
                forebay_image::image::JpegDecode::Hardware { share: jpeg_share }
            }
            o => {
                return Err(PyValueError::new_err(format!(
                    "jpeg: 'cpu', 'gpu' or 'hardware', not {o:?}"
                )));
            }
        };
        cfg.nvjpeg_lib = nvjpeg_lib;
        cfg.jpeg2000 = match jpeg2000 {
            "cpu" => forebay_image::image::J2kDecode::Cpu,
            "gpu" => forebay_image::image::J2kDecode::Gpu,
            o => {
                return Err(PyValueError::new_err(format!(
                    "jpeg2000: 'cpu' or 'gpu', not {o:?}"
                )));
            }
        };
        cfg.nvjpeg2k_lib = nvjpeg2k_lib;
        cfg.tiff = match tiff {
            "cpu" => forebay_image::image::TiffDecode::Cpu,
            "gpu" => forebay_image::image::TiffDecode::Gpu,
            o => {
                return Err(PyValueError::new_err(format!(
                    "tiff: 'cpu' or 'gpu', not {o:?}"
                )));
            }
        };
        cfg.nvtiff_lib = nvtiff_lib;
        cfg.interpolation = parse_interpolation(interpolation)?;
        cfg.gpu_pool_bytes = gpu_pool_mb << 20;
        cfg.pool_sizes = pool_sizes.map(std::sync::Arc::new);
        cfg.crop = if crop_mode == "short_edge" {
            let Some((choices, max_size, div)) = &short_edge else {
                return Err(PyValueError::new_err(
                    "crop='short_edge' needs short_edge=(choices, max_size, divisibility)",
                ));
            };
            if item_sizes.is_none() {
                return Err(PyValueError::new_err(
                    "crop='short_edge' needs item_sizes (the rows' width, height)",
                ));
            }
            forebay_image::image::CropMode::ShortEdge(forebay_image::image::ShortEdge::new(
                choices, *max_size, *div,
            ))
        } else {
            parse_crop(crop_mode, crop_resize.as_deref(), letterbox, size)?
        };
        cfg.item_sizes = item_sizes.map(std::sync::Arc::new);
        cfg.blob = blob.into();
        cfg.buckets = buckets.unwrap_or_default();
        cfg.sample_buckets = sample_buckets.map(std::sync::Arc::new);
        cfg.sets = sets.as_ref().map(|p| p.plan.clone());
        if let Some(p) = points {
            let points: Vec<[f32; 2]> = p.0.as_chunks::<2>().0.to_vec();
            cfg.crop = cfg.crop.at_points().ok_or_else(|| {
                PyValueError::new_err("image engine: this crop is not centred on a point")
            })?;
            cfg.points = Some(std::sync::Arc::new(points));
        }
        if let Some(m) = &media {
            if feed.is_some() {
                return Err(PyValueError::new_err(
                    "image engine: a media plan's engine is not part of a join",
                ));
            }
            let keys = m.buckets();
            let sizes = &m.plan().config().buckets;
            cfg.buckets = keys.iter().map(|(k, _)| sizes[k.bucket as usize]).collect();
            cfg.bucket_batch = keys.iter().map(|(_, n)| *n).collect();
            cfg.sample_buckets = Some(std::sync::Arc::new(m.row_buckets()));
        }
        if cfg.crop != forebay_image::image::CropMode::RandomResized && cfg.clips.is_some() {
            return Err(PyValueError::new_err(
                "crop modes apply to item mode, not clips",
            ));
        }
        let shared = crate::join::shared(feed.as_ref(), report_failures)?;
        // (a later lane of a join reads the window plan its first lane built)
        if let (Some(j), Some(w)) = (shared, cfg.window.as_mut())
            && let Some(p) = j.window()
        {
            w.plan = Some(p);
        }
        let media_groups = media.as_ref().map(|m| m.row_groups());
        let lane = py
            .detach(|| {
                let prepared = PreparedImage::new(cfg)?;
                if let Some(g) = media_groups {
                    return prepared.start(g);
                }
                match shared {
                    Some(j) => {
                        let tap = j.tap(prepared.feed(), prepared.feed())?;
                        prepared.start(tap)
                    }
                    None => {
                        let feed = prepared.feed();
                        prepared.start(feed)
                    }
                }
            })
            .map_err(err)?;
        let len = lane.len();
        Ok(ImageLane {
            stop: lane.stop_handle(),
            delivery: Unattached::new(Default::default()),
            lane: Unattached::new(Arc::new(Mutex::new(Some(lane)))),
            len,
        })
    }

    /// Signal the lane to stop, without waiting for it: a pending `next` returns with an error.
    fn stop(&self) {
        self.stop.stop();
    }

    /// Stop the lane and join its threads; raise an error that arrived after the last batch. Signals the lane
    /// before it waits for the lock, so a pending `next` returns. A second call does nothing.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stop.stop();
        py.detach(|| self.delivery.close());
        close_lane(py, &self.lane)
    }

    /// The step the next batch will be.
    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "image", |l| {
            let s = l.scheduler().stats().to_string();
            match l.window_scheduler() {
                Some(w) => format!("{s}; window reads: {}", w.stats()),
                None => s,
            }
        })
    }

    /// Predicted reads of `steps` steps (no IO): with `shuffle` ('global', 'runs:K', 'block:B[,W]';
    /// default: the lane's), reads merged `gap` bytes apart (default: the lane's) within groups of
    /// `window` consecutive batches (0: as the lane would for that shuffle). Returns steps,
    /// samples, reads, bytes, fetched, gets, baked_gets, window.
    #[pyo3(signature = (steps, shuffle=None, gap=None, window=0))]
    fn read_plan(
        &self,
        py: Python<'_>,
        steps: u64,
        shuffle: Option<&str>,
        gap: Option<u64>,
        window: usize,
    ) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        let batch = open_lane(py, &self.lane, "image", |l| l.planner().batch())?;
        let sh = shuffle.map(|s| parse_shuffle(s, batch)).transpose()?;
        let r = open_lane(py, &self.lane, "image", |l| {
            l.planner().read_plan(steps, sh, gap, window)
        })?;
        Ok(read_plan_dict(&r))
    }

    fn step(&self, py: Python<'_>) -> PyResult<u64> {
        open_lane(py, &self.lane, "image", |l| l.step())
    }

    /// Counters since start (images, png, jpeg, bytes, extra_bytes, decode_ns).
    fn counters(&self, py: Python<'_>) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        open_lane(py, &self.lane, "image", |l| {
            l.counters().into_iter().collect()
        })
    }

    /// Each item's source rectangle (x, y, w, h) and flip as its decode drew them, for an (oh, ow)
    /// batch: see forebay_image::image::ImageLane::item_crops.
    /// (float32 [n x 4] bytes, uint8 [n] bytes): flat arguments and results (the hot path).
    fn item_crops<'py>(
        &self,
        py: Python<'py>,
        out: (u32, u32),
        widths: Values<i64>,
        heights: Values<i64>,
        draws: Values<i64>,
        output: usize,
    ) -> PyResult<(
        Bound<'py, pyo3::types::PyBytes>,
        Bound<'py, pyo3::types::PyBytes>,
    )> {
        let sizes: Vec<(u32, u32)> = widths
            .0
            .into_iter()
            .zip(heights.0)
            .map(|(w, h)| (w as u32, h as u32))
            .collect();
        let draws: Vec<u64> = draws.0.into_iter().map(|p| p as u64).collect();
        let got = open_lane(py, &self.lane, "image", |l| {
            l.item_crops(output, out, &sizes, &draws)
        })?;
        let (crops, flips): (Vec<_>, Vec<_>) = got.into_iter().unzip();
        Ok(drawn_bytes(py, &crops, &flips))
    }

    /// Next batch ([`NextBatch`]). The GIL is released while waiting.
    fn next<'py>(&self, py: Python<'py>) -> PyResult<NextBatch<'py>> {
        match self.delivery.next(py) {
            Some(b) => {
                let b = b
                    .ok_or_else(|| closed("image"))?
                    .map_err(crate::delivery::Error::raise)?;
                let crate::delivery::Batch {
                    mut parts,
                    draws,
                    made,
                    kept,
                    ..
                } = b;
                let Some(crate::join::Part::Image(mut b)) = parts.pop() else {
                    unreachable!("an image lane delivers images");
                };
                b.fields.extend(made);
                Ok(image_next(py, b, Some(draws), kept))
            }
            None => {
                let b = open_lane(py, &self.lane, "image", |l| l.next_batch())?;
                Ok(image_next(
                    py,
                    b.map_err(crate::failures::engine_err)?,
                    None,
                    Vec::new(),
                ))
            }
        }
    }

    /// Finish the batches on a thread of the lane's own: `next` then returns them after `stages`, run with the plan's
    /// draw keys (`draws`, `seed`), up to `depth` made ahead. `trim`: cut each batch to its real items first. Call it
    /// once, before the first `next`.
    #[pyo3(signature = (stages, *, draws, seed, trim, depth, most=1))]
    fn deliver(
        &self,
        stages: Vec<PyRef<'_, crate::delivery::DeliveryStage>>,
        draws: &str,
        seed: u64,
        trim: bool,
        depth: usize,
        most: u64,
    ) -> PyResult<()> {
        let keys = crate::delivery::Keys {
            draws: parse_draws(draws)?,
            seed,
            most,
        };
        let (lane, stop) = (Arc::clone(&self.lane), self.stop.clone());
        let finish = crate::delivery::Finish {
            keys,
            cut: trim,
            stages: &stages,
            depth,
        };
        self.delivery.over_images(lane, finish, stop)
    }

    /// Each delivery stage's (name, host time in ns, batches) so far.
    fn stage_times(&self, py: Python<'_>) -> Vec<(String, u64, u64)> {
        self.delivery.stage_times(py)
    }
}

/// The crop of the settings `mode`, `resize` and `letterbox` for outputs of `size`.
fn parse_crop(
    mode: &str,
    resize: Option<&[u32]>,
    letterbox: bool,
    size: (u32, u32),
) -> PyResult<forebay_image::image::CropMode> {
    use forebay_image::image::{CenterResize as CR, CropMode as CM};
    Ok(match (mode, resize) {
        ("random_resized", _) => CM::RandomResized,
        ("random_shaped", _) => CM::Area {
            shaped: true,
            at_point: false,
        },
        ("none", _) if letterbox => CM::Letterbox,
        ("none", _) => CM::Whole,
        ("center", Some([h, w])) if letterbox => CM::Center(CR::Letterbox(*h, *w)),
        ("center", Some([n])) => CM::Center(CR::Short(*n)),
        ("center", Some([h, w])) => CM::Center(CR::Squash(*h, *w)),
        ("center", None) => CM::Center(CR::Short(size.0.max(size.1) * 8 / 7)),
        ("cover", _) => CM::Center(CR::Cover),
        ("patch", _) => CM::Patch,
        ("grid", Some([dy, dx])) => CM::Grid(*dy, *dx),
        _ => {
            return Err(PyValueError::new_err(
                "crop: 'random_resized', 'random_shaped', 'center' (crop_resize = short side or (h, w)), 'cover', 'patch', 'grid' (crop_resize = the steps) or 'none'",
            ));
        }
    })
}

fn parse_interpolation(name: &str) -> PyResult<forebay_image::image::Interp> {
    use forebay_image::image::Interp;
    Ok(match name {
        "bilinear" => Interp::Bilinear,
        "bicubic" => Interp::Bicubic,
        "area" => Interp::Area,
        "nearest" => Interp::Nearest,
        "lanczos" => Interp::Lanczos,
        _ => {
            return Err(PyValueError::new_err(
                "interpolation: 'bilinear', 'bicubic', 'lanczos', 'area' or 'nearest'",
            ));
        }
    })
}

/// A further output of an image engine (`ImageLane`'s `more`), as [`forebay_image::image::Output`]: the crop as
/// (mode, resize, letterbox).
type OutputArg = (
    String,
    (u32, u32),
    (f64, f64),
    (f64, f64),
    bool,
    (String, Option<Vec<u32>>, bool),
    String,
    u64,
);

fn parse_outputs(args: Vec<OutputArg>) -> PyResult<Vec<forebay_image::image::Output>> {
    args.into_iter()
        .map(
            |(name, size, scale, ratio, flip, (mode, resize, letterbox), interpolation, salt)| {
                Ok(forebay_image::image::Output {
                    name,
                    size,
                    scale,
                    ratio,
                    flip,
                    crop: parse_crop(&mode, resize.as_deref(), letterbox, size)?,
                    interpolation: parse_interpolation(&interpolation)?,
                    draw_salt: salt,
                })
            },
        )
        .collect()
}

/// Crops and flips as bytes: one buffer each, not a Python object per value.
fn drawn_bytes<'py>(
    py: Python<'py>,
    crops: &[[f32; 4]],
    flips: &[bool],
) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
    let crops: Vec<u8> = crops
        .iter()
        .flat_map(|c| c.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    let flips: Vec<u8> = flips.iter().map(|&f| f as u8).collect();
    (PyBytes::new(py, &crops), PyBytes::new(py, &flips))
}

/// An image batch as Python receives it ([`NextBatch`]).
pub(crate) fn image_next(
    py: Python<'_>,
    b: forebay_image::image::ImageBatch,
    draws: Option<Vec<u64>>,
    kept: Vec<crate::delivery::Kept>,
) -> NextBatch<'_> {
    let (crops, flips) = drawn_bytes(py, &b.crops, &b.flips);
    (
        b.step,
        LaneTensor::from(b.images),
        i64_buffer(py, b.positions.iter().map(|&p| p as i64)),
        (
            i64_buffer(py, b.rows.iter().map(|&r| r as i64)),
            b.failures,
            crops,
            flips,
            b.extra.map(LaneTensor::from),
            i64_buffer(py, b.units.iter().map(|&u| u as i64)),
            i64_buffer(py, b.epochs.iter().map(|&e| e as i64)),
            b.valid,
        ),
        b.fields
            .into_iter()
            .map(|(n, t)| (n, LaneTensor::from(t)))
            .collect::<Vec<_>>(),
        i64_buffer(py, b.image_sizes.iter().flatten().copied()),
        (b.replaced, b.zeroed),
        draws.map(|d| i64_buffer(py, d.into_iter().map(|k| k as i64))),
        kept.into_iter()
            .map(|k| {
                (
                    k.key,
                    i64_buffer(py, k.from.into_iter().flatten()),
                    k.counts,
                )
            })
            .collect(),
        b.more
            .into_iter()
            .map(|o| {
                let (crops, flips) = drawn_bytes(py, &o.crops, &o.flips);
                (LaneTensor::from(o.images), crops, flips)
            })
            .collect(),
    )
}

/// (step, frames, audio, rows, positions, starts, meta, [(field, tensor)]): rows and positions as int64 buffers,
/// starts as float64.
pub(crate) type NextClips<'py> = (
    u64,
    LaneTensor,
    Option<LaneTensor>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    ClipMeta<'py>,
    Vec<(String, LaneTensor)>,
);

/// (decode failures, ((slot, source slot) replacements, zeroed slots), bucket, short,
/// frame index [B * T] (int64), crop rects (float32 x4), plan unit per clip (int64), feature windows and their rows
/// per clip (int64), epochs (int64), real clips in the batch).
pub(crate) type ClipMeta<'py> = (
    usize,
    Settled,
    u32,
    usize,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Vec<(LaneTensor, Bound<'py, PyByteArray>)>,
    Bound<'py, PyByteArray>,
    u64,
);
/// Explicit unit table: (video, start, end) columns.
type UnitTable = (Vec<u64>, Vec<f64>, Vec<f64>);

/// Video training lane (T-frame clips -> uint8 [B, T, 3, H, W] on the GPU, NVDEC).
/// What an image lane will read, without reading or a GPU (same arguments as ImageLane).
#[pyclass(module = "forebay._forebay")]
pub struct ImagePlanner {
    planner: forebay_image::image::ImagePlanner,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl ImagePlanner {
    /// The window plan the planner composes batches from: the one every planner and lane of the pipeline reads.
    #[getter]
    fn window_plan(&self) -> Option<WindowPlan> {
        self.planner.window_plan().cloned().map(WindowPlan)
    }

    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position); None when this lane
    /// makes its batches its own way (the caller walks the plan instead).
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> Option<Vec<(u32, u64)>> {
        self.planner.row_positions(row, &epochs)
    }

    /// What the lane holds while it runs: one dict per allocation (`what`, `place`, `bytes`,
    /// `up_front`, `knob`), computed as the lane sizes them.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        footprint_dicts(py, self.planner.footprint())
    }

    /// First global step of epoch `e` (a step belongs to the epoch of its first item).
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_first_step(e))
    }

    /// The samples epoch `e` delivers over every rank (its real items: a partial end's padding and a budget plan's
    /// filler batches left out).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_samples(e))
    }

    /// This rank's real items in step `step` (its local batch, but in a `last='partial'` epoch's
    /// padded last step).
    fn valid(&self, py: Python<'_>, step: u64) -> u64 {
        py.detach(|| self.planner.valid(step))
    }

    /// The epoch of each stream position (a batch's `position` values).
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> Vec<u32> {
        py.detach(|| self.planner.epochs_of(&positions))
    }

    #[new]
    #[pyo3(signature = (source, batch, size=(224, 224), seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global",
        scale=(0.08, 1.0), ratio=(0.75, 4.0 / 3.0), flip=true, dct_scaling=true, threads=6,
        lookahead=4, device=Some(0), max_batches_out=4, io_limit=16, endpoint=None, region="us-east-1",
        kind="manifest", resize="gpu", clip_frames=0, clip_units=None,
        clip_jitter=(0.0, 0.0), clip_extra=None, staging_mb=0, clip_extra_rows=None, format="auto", gpu_decompress=false, nvcomp_lib=None, merge_batches=0, window_reuse=0,
        window_pool_mb=256, window_block_mb=16, rule="none", rule_policy="carry", weights=None, mixture=None, last="wrap", draws="per-use", order=None,
        groups=None, blob="image", tuning=None, window_columns=None, window_plan=None, gpu_pool_mb=0, pool_sizes=None, pixels=None, draw_salt=0, more=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    #[allow(unused_variables)]
    fn new(
        py: Python<'_>,
        source: &str,
        batch: usize,
        size: (u32, u32),
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        scale: (f64, f64),
        ratio: (f64, f64),
        flip: bool,
        dct_scaling: bool,
        threads: usize,
        lookahead: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        kind: &str,
        resize: &str,
        clip_frames: u32,
        clip_units: Option<ClipUnits>,
        clip_jitter: (f32, f32),
        clip_extra: Option<(String, usize, String, usize)>,
        staging_mb: usize,
        clip_extra_rows: Option<Vec<u64>>,
        format: &str,
        gpu_decompress: bool,
        nvcomp_lib: Option<std::path::PathBuf>,
        merge_batches: usize,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        groups: Option<Values<u32>>,
        blob: &str,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        window_columns: Option<Vec<String>>,
        window_plan: Option<PyRef<'_, WindowPlan>>,
        gpu_pool_mb: usize,
        pool_sizes: Option<Vec<(u32, u32)>>,
        pixels: Option<(u32, String, bool)>,
        draw_salt: u64,
        more: Vec<OutputArg>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        let mut cfg = image_cfg(
            source,
            batch,
            size,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            scale,
            ratio,
            flip,
            dct_scaling,
            threads,
            lookahead,
            device,
            max_batches_out,
            io_limit,
            endpoint,
            region,
            kind,
            resize,
            clip_frames,
            clip_units,
            clip_jitter,
            clip_extra,
            staging_mb,
            clip_extra_rows,
            format,
            gpu_decompress,
            nvcomp_lib,
            merge_batches,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            weights,
            mixture,
            last,
            draws,
            order,
            groups,
        )?;
        cfg.tuning = tuning_of(tuning.as_ref())?;
        image_window(py, &mut cfg, window_columns, window_plan)?;
        cfg.blob = blob.into();
        cfg.gpu_pool_bytes = gpu_pool_mb << 20;
        cfg.pool_sizes = pool_sizes.map(std::sync::Arc::new);
        cfg.pixels = parse_pixels(pixels)?;
        cfg.draw_salt = draw_salt;
        cfg.more = parse_outputs(more)?;
        let planner = py
            .detach(|| forebay_image::image::ImagePlanner::new(cfg))
            .map_err(err)?;
        let len = planner.len();
        Ok(ImagePlanner { planner, len })
    }

    /// The rows in the order steps `[start, end)` first plan them, then the rest of `0..n`
    /// (`forebay.priming`'s plan order), as an int64 buffer: `chunk` steps at a time, the GIL released.
    fn first_use_order<'py>(
        &self,
        py: Python<'py>,
        n: u64,
        start: u64,
        end: u64,
        chunk: u64,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        crate::prime::first_use_buffer(py, n, start, end, chunk, |s, k| {
            let st = self.planner.tables(Some(s), k, None).0;
            Ok(st
                .row
                .iter()
                .zip(&st.rows)
                .flat_map(|(&r, &c)| r..r + c as u64)
                .collect())
        })
    }

    /// Steps [start, start + steps) (start: the configured start step if None), with `shuffle`
    /// (default: the configured one): (samples, steps) as dicts of column lists. samples: step,
    /// slot, position, epoch, unit, row, rows, label, bytes. steps: step, merge_group (first step of
    /// the merge group), samples, reads, bytes, gets, fetched (merged reads split by bytes).
    #[pyo3(signature = (steps, start=None, shuffle=None))]
    fn tables<'py>(
        &self,
        py: Python<'py>,
        steps: u64,
        start: Option<u64>,
        shuffle: Option<&str>,
    ) -> PyResult<(
        Bound<'py, pyo3::types::PyDict>,
        Bound<'py, pyo3::types::PyDict>,
    )> {
        let sh = shuffle
            .map(|s| parse_shuffle(s, self.planner.batch()))
            .transpose()?;
        let (st, tt) = py.detach(|| self.planner.tables(start, steps, sh));
        let a = pyo3::types::PyDict::new(py);
        a.set_item("step", st.step)?;
        a.set_item("slot", st.slot)?;
        a.set_item("position", st.position)?;
        a.set_item("epoch", st.epoch)?;
        a.set_item("unit", st.unit)?;
        a.set_item("row", st.row)?;
        a.set_item("rows", st.rows)?;
        a.set_item("label", st.label)?;
        a.set_item("bytes", st.bytes)?;
        a.set_item("copy", st.copy)?;
        a.set_item("pool_hit", st.pool_hit)?;
        a.set_item("window", st.window)?;
        a.set_item("read_window", st.read_window)?;
        let b = pyo3::types::PyDict::new(py);
        b.set_item("step", tt.step)?;
        b.set_item("merge_group", tt.group)?;
        b.set_item("window", tt.window)?;
        b.set_item("well_formed", tt.well_formed)?;
        b.set_item("pool_hits", tt.pool_hits)?;
        b.set_item("samples", tt.samples)?;
        b.set_item("reads", tt.reads)?;
        b.set_item("bytes", tt.bytes)?;
        b.set_item("gets", tt.gets)?;
        b.set_item("fetched", tt.fetched)?;
        Ok((a, b))
    }

    /// Predicted reads summed over `steps` steps (see ImageLane.read_plan).
    #[pyo3(signature = (steps, shuffle=None, gap=None, window=0))]
    fn read_plan(
        &self,
        py: Python<'_>,
        steps: u64,
        shuffle: Option<&str>,
        gap: Option<u64>,
        window: usize,
    ) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        let sh = shuffle
            .map(|s| parse_shuffle(s, self.planner.batch()))
            .transpose()?;
        let r = py.detach(|| self.planner.read_plan(steps, sh, gap, window));
        Ok(read_plan_dict(&r))
    }
}

/// A tensor column per clip: (column, rows per second or None: from the row's start, rows per clip, dtype, shape
/// of one row).
type FeatArg = (String, Option<f64>, usize, String, Vec<i64>);

/// VideoLane's configuration from the Python arguments (also its planner's).
#[allow(clippy::too_many_arguments)]
fn video_cfg(
    uri: &str,
    batch: usize,
    frames: u32,
    stride: Option<u32>,
    fps: Option<f64>,
    size: (u32, u32),
    seed: u64,
    start_step: u64,
    dp_size: u64,
    dp_rank: u64,
    shuffle: &str,
    sessions: usize,
    lookahead: usize,
    device: Option<usize>,
    max_batches_out: usize,
    io_limit: usize,
    arena_mb: usize,
    endpoint: Option<String>,
    region: &str,
    manifest: Option<String>,
    audio_rate: Option<u32>,
    audio_channels: u32,
    audio_seconds: Option<f64>,
    feats: Vec<FeatArg>,
    source: &str,
    align: &str,
    short: &str,
    segments: Option<(f64, f64, f64)>,
    table: Option<UnitTable>,
    weights: Option<Vec<f64>>,
    mixture: Option<MixtureT>,
    last: &str,
    draws: &str,
    order: Option<Py<EpochOrders>>,
    buckets: Option<Vec<(u32, u32, u32)>>,
    sample_buckets: Option<Vec<u32>>,
    index_cache: bool,
    index_builders: usize,
    cpu_decoders: usize,
    crops: Option<Vec<[f32; 4]>>,
    crops_per_unit: bool,
    crop_jitter: (f32, f32),
    fit: &str,
    pad: Option<(u8, u8, u8)>,
    window_reuse: u32,
    window_pool_mb: u64,
    window_block_mb: u64,
    rule: &str,
    rule_policy: &str,
    groups: Option<Vec<u32>>,
    offsets: Option<Vec<f64>>,
    spread: Option<f64>,
    whole: bool,
    unit_clamp: Option<Vec<(f64, f64)>>,
    blob: &str,
    clock: Option<String>,
) -> PyResult<forebay_video::video::VideoConfig> {
    let mut cfg = VideoConfig::new(uri, batch, frames);
    cfg.unit_clamp = unit_clamp.map(std::sync::Arc::new);
    cfg.blob = blob.into();
    cfg.clock = clock;
    cfg.cpu_decoders = cpu_decoders;
    cfg.crops = crops.map(|c| {
        if crops_per_unit {
            Crops::PerUnit(c)
        } else {
            Crops::PerVideo(c)
        }
    });
    cfg.crop_jitter = crop_jitter;
    cfg.fit = match fit {
        "squash" => forebay_video::video::Fit::Squash,
        "contain" => forebay_video::video::Fit::Contain,
        f => {
            return Err(PyValueError::new_err(format!(
                "fit {f:?}: 'squash' or 'contain'"
            )));
        }
    };
    cfg.pad = pad.map(|(r, g, b)| [r, g, b]);
    cfg.source = match source {
        "manifest" => SourceKind::Manifest,
        "folder" => SourceKind::Folder,
        o => {
            return Err(PyValueError::new_err(format!(
                "source {o}: manifest or folder"
            )));
        }
    };
    cfg.align = match align {
        "random" => Align::Random,
        "keyframe" => Align::Keyframe,
        o => {
            return Err(PyValueError::new_err(format!(
                "align {o}: random or keyframe"
            )));
        }
    };
    cfg.short = match short {
        "pad" => Short::Pad,
        "skip" => Short::Skip,
        o => return Err(PyValueError::new_err(format!("short {o}: pad or skip"))),
    };
    cfg.units = match (segments, table) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err("give segments or table, not both"));
        }
        (Some((len, stride, min_tail)), None) => VideoUnits::Segments {
            len,
            stride,
            min_tail,
        },
        (None, Some((sample, start, end))) => VideoUnits::Table { sample, start, end },
        (None, None) => VideoUnits::PerVideo,
    };
    cfg.weights = weights;
    cfg.mixture = mixture_spec(mixture)?;
    cfg.last = parse_last(last)?;
    cfg.draws = parse_draws(draws)?;
    cfg.order = order.map(|o| o.get().order());
    cfg.buckets = buckets.unwrap_or_default();
    cfg.sample_buckets = sample_buckets;
    cfg.index_cache = index_cache;
    cfg.index_builders = index_builders;
    cfg.audio = audio_rate.map(|rate| AudioOut {
        rate,
        channels: audio_channels,
        seconds: audio_seconds,
    });
    cfg.feats = feats
        .into_iter()
        .map(|(column, rate, rows, dtype, shape)| {
            let dtype = parse_dtype(&dtype)?;
            let per: i64 = shape.iter().product();
            if rate.is_some_and(|r| r <= 0.0) || rows == 0 || per <= 0 {
                return Err(PyValueError::new_err(
                    "feats: rate > 0 (or None), rows > 0 and a non-empty row shape",
                ));
            }
            Ok(forebay_video::video::FeatOut {
                column,
                rate,
                row_bytes: per as usize * dtype.size(),
                rows,
                dtype,
                shape,
            })
        })
        .collect::<PyResult<_>>()?;
    if let Some(sec) = spread
        && (sec.is_nan() || sec <= 0.0 || stride.is_some() || fps.is_some() || offsets.is_some())
    {
        return Err(PyValueError::new_err(
            "spread: seconds > 0, without stride / fps / offsets",
        ));
    }
    if whole && (spread.is_some() || stride.is_some() || fps.is_some() || offsets.is_some()) {
        return Err(PyValueError::new_err(
            "whole: every frame of the unit; without stride / fps / offsets / spread",
        ));
    }
    cfg.spacing = match (stride, fps, offsets) {
        _ if whole => Spacing::All,
        _ if spread.is_some() => Spacing::Spread(spread.unwrap_or(0.0)),
        (_, _, Some(o)) => {
            if o.is_empty()
                || o.windows(2).any(|w| w[1] < w[0])
                || stride.is_some()
                || fps.is_some()
            {
                return Err(PyValueError::new_err(
                    "offsets: ascending seconds, without stride / fps",
                ));
            }
            cfg.frames = o.len() as u32;
            Spacing::Offsets(o.into())
        }
        (Some(_), Some(_), None) => {
            return Err(PyValueError::new_err("give stride or fps, not both"));
        }
        (_, Some(f), None) => Spacing::Fps(f),
        (s, None, None) => Spacing::Stride(s.unwrap_or(1)),
    };
    cfg.size = size;
    cfg.seed = seed;
    cfg.start_step = start_step;
    cfg.rank = Rank {
        size: dp_size.max(1),
        rank: dp_rank,
    };
    cfg.shuffle = parse_shuffle(shuffle, batch)?;
    cfg.sessions = sessions;
    cfg.lookahead = lookahead;
    cfg.device = device_of(device);
    cfg.max_batches_out = max_batches_out;
    cfg.io_limit = io_limit;
    cfg.arena_bytes = arena_mb << 20;
    cfg.endpoint = endpoint;
    cfg.region = region.into();
    cfg.manifest = manifest.map(Into::into);
    cfg.plan_window = window_spec(
        window_reuse,
        window_pool_mb,
        window_block_mb,
        rule,
        rule_policy,
        groups,
    )?;
    Ok(cfg)
}

/// What a video lane will read and decode, without a GPU (same arguments as VideoLane; resolve reads the media indexes).
#[pyclass(module = "forebay._forebay")]
pub struct VideoPlanner {
    planner: forebay_video::video::VideoPlanner,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl VideoPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position); None when this lane
    /// makes its batches its own way (the caller walks the plan instead).
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> Option<Vec<(u32, u64)>> {
        self.planner.row_positions(row, &epochs)
    }

    /// What the lane holds while it runs: one dict per allocation (`what`, `place`, `bytes`,
    /// `up_front`, `knob`), computed as the lane sizes them.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        footprint_dicts(py, self.planner.footprint().map_err(err)?)
    }

    /// First global step of epoch `e` (a step belongs to the epoch of its first item).
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_first_step(e))
    }

    /// The samples epoch `e` delivers over every rank (its real items: a partial end's padding and a budget plan's
    /// filler batches left out).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_samples(e))
    }

    /// This rank's real items in step `step` (its local batch, but in a `last='partial'` epoch's
    /// padded last step).
    fn valid(&self, py: Python<'_>, step: u64) -> u64 {
        py.detach(|| self.planner.valid(step))
    }

    /// The epoch of each stream position (a batch's `position` values).
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> Vec<u32> {
        py.detach(|| self.planner.epochs_of(&positions))
    }

    #[new]
    #[pyo3(signature = (uri, batch, frames, stride=None, fps=None, size=(224, 224), seed=0, start_step=0, dp_size=1, dp_rank=0,
        shuffle="global", sessions=1, lookahead=32, device=Some(0), max_batches_out=3, io_limit=16,
        arena_mb=256, endpoint=None, region="us-east-1", manifest=None, audio_rate=None, audio_channels=1, audio_seconds=None, feats=Vec::new(), 
        source="manifest", align="random", short="pad", segments=None, table=None, weights=None, mixture=None, last="wrap", draws="per-use", order=None, buckets=None,
        sample_buckets=None, index_cache=true, index_builders=0, cpu_decoders=0, crops=None,
        crops_per_unit=false, crop_jitter=(0.0, 0.0), fit="squash", pad=None, window_reuse=0, window_pool_mb=256, window_block_mb=16,
        rule="none", rule_policy="carry", groups=None, offsets=None, spread=None, whole=false, tuning=None, gpu_pool_mb=0, unit_clamp=None, blob="media", clock=None))]
    #[allow(clippy::too_many_arguments)]
    #[allow(unused_variables)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        frames: u32,
        stride: Option<u32>,
        fps: Option<f64>,
        size: (u32, u32),
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        sessions: usize,
        lookahead: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        arena_mb: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        audio_rate: Option<u32>,
        audio_channels: u32,
        audio_seconds: Option<f64>,
        feats: Vec<FeatArg>,
        source: &str,
        align: &str,
        short: &str,
        segments: Option<(f64, f64, f64)>,
        table: Option<UnitTable>,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        buckets: Option<Vec<(u32, u32, u32)>>,
        sample_buckets: Option<Vec<u32>>,
        index_cache: bool,
        index_builders: usize,
        cpu_decoders: usize,
        crops: Option<Vec<[f32; 4]>>,
        crops_per_unit: bool,
        crop_jitter: (f32, f32),
        fit: &str,
        pad: Option<(u8, u8, u8)>,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        groups: Option<Values<u32>>,
        offsets: Option<Vec<f64>>,
        spread: Option<f64>,
        whole: bool,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        gpu_pool_mb: usize,
        unit_clamp: Option<Vec<(f64, f64)>>,
        blob: &str,
        clock: Option<String>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        let mut cfg = video_cfg(
            uri,
            batch,
            frames,
            stride,
            fps,
            size,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            sessions,
            lookahead,
            device,
            max_batches_out,
            io_limit,
            arena_mb,
            endpoint,
            region,
            manifest,
            audio_rate,
            audio_channels,
            audio_seconds,
            feats,
            source,
            align,
            short,
            segments,
            table,
            weights,
            mixture,
            last,
            draws,
            order,
            buckets,
            sample_buckets,
            index_cache,
            index_builders,
            cpu_decoders,
            crops,
            crops_per_unit,
            crop_jitter,
            fit,
            pad,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            groups,
            offsets,
            spread,
            whole,
            unit_clamp,
            blob,
            clock,
        )?;
        cfg.tuning = tuning_of(tuning.as_ref())?;
        cfg.gpu_pool_bytes = gpu_pool_mb << 20;
        let planner = py
            .detach(|| forebay_video::video::VideoPlanner::new(cfg))
            .map_err(err)?;
        let len = planner.len();
        Ok(VideoPlanner { planner, len })
    }

    /// The rows in the order steps `[start, end)` first plan them, then the rest of `0..n`
    /// (`forebay.priming`'s plan order), as an int64 buffer: `chunk` steps at a time, the GIL released.
    fn first_use_order<'py>(
        &self,
        py: Python<'py>,
        n: u64,
        start: u64,
        end: u64,
        chunk: u64,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        crate::prime::first_use_buffer(py, n, start, end, chunk, |s, k| {
            self.planner
                .tables(Some(s), k, false, None, 0)
                .map(|t| t.0.row)
                .map_err(|e| e.to_string())
        })
    }

    /// (samples, steps) of steps [start, start + steps) as dicts of column lists.
    #[pyo3(signature = (steps, start=None, resolve=false, shuffle=None, media_sample=32))]
    fn tables<'py>(
        &self,
        py: Python<'py>,
        steps: u64,
        start: Option<u64>,
        resolve: bool,
        shuffle: Option<&str>,
        media_sample: usize,
    ) -> PyResult<(
        Bound<'py, pyo3::types::PyDict>,
        Bound<'py, pyo3::types::PyDict>,
    )> {
        let sh = shuffle
            .map(|s| parse_shuffle(s, self.planner.batch()))
            .transpose()?;
        let (st, tt) = py
            .detach(|| self.planner.tables(start, steps, resolve, sh, media_sample))
            .map_err(err)?;
        let a = pyo3::types::PyDict::new(py);
        a.set_item("step", st.step)?;
        a.set_item("slot", st.slot)?;
        a.set_item("position", st.position)?;
        a.set_item("epoch", st.epoch)?;
        a.set_item("unit", st.unit)?;
        a.set_item("row", st.row)?;
        a.set_item("copy", st.copy)?;
        a.set_item("bucket", st.bucket)?;
        a.set_item("lo", st.lo)?;
        a.set_item("hi", st.hi)?;
        a.set_item("draw", st.draw)?;
        a.set_item("duration", st.duration)?;
        a.set_item("width", st.width)?;
        a.set_item("height", st.height)?;
        a.set_item("ok", st.ok)?;
        a.set_item("t0", st.t0)?;
        a.set_item("span", st.span)?;
        a.set_item("frames", st.frames)?;
        a.set_item("decoded", st.decoded)?;
        a.set_item("decoded_upper", st.decoded_upper)?;
        a.set_item("decoded_exact", st.decoded_exact)?;
        a.set_item("gets", st.gets)?;
        a.set_item("bytes", st.bytes)?;
        a.set_item("aligned", st.aligned)?;
        a.set_item("short", st.short)?;
        a.set_item("pool_hit", st.pool_hit)?;
        let b = pyo3::types::PyDict::new(py);
        b.set_item("step", tt.step)?;
        b.set_item("bucket", tt.bucket)?;
        b.set_item("samples", tt.samples)?;
        b.set_item("decoded", tt.decoded)?;
        b.set_item("decoded_px", tt.decoded_px)?;
        b.set_item("gets", tt.gets)?;
        b.set_item("bytes", tt.bytes)?;
        b.set_item("fetched", tt.fetched)?;
        b.set_item("pool_hits", tt.pool_hits)?;
        Ok((a, b))
    }
}

#[pyclass(module = "forebay._forebay")]
pub struct VideoLane {
    /// None once closed: `close` frees the engine at once, not when the object is collected.
    pub(crate) lane: Unattached<Arc<Mutex<Option<VLane>>>>,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl VideoLane {
    #[new]
    #[pyo3(signature = (uri, batch, frames, stride=None, fps=None, size=(224, 224), seed=0, start_step=0, dp_size=1, dp_rank=0,
        shuffle="global", sessions=1, lookahead=32, device=Some(0), max_batches_out=3, io_limit=16,
        arena_mb=256, endpoint=None, region="us-east-1", manifest=None, audio_rate=None, audio_channels=1, audio_seconds=None, feats=Vec::new(), 
        source="manifest", align="random", short="pad", segments=None, table=None, weights=None, mixture=None, last="wrap", draws="per-use", order=None, buckets=None,
        sample_buckets=None, index_cache=true, index_builders=0, cpu_decoders=0, crops=None,
        crops_per_unit=false, crop_jitter=(0.0, 0.0), fit="squash", pad=None, window_reuse=0, window_pool_mb=256, window_block_mb=16,
        rule="none", rule_policy="carry", groups=None, offsets=None, spread=None, whole=false, tuning=None, gpu_pool_mb=0, unit_clamp=None, blob="media", clock=None, fields=None, fields_by_unit=false, on_failure="replace",
        report_failures=false, failure_log=None, feed=None, media=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        frames: u32,
        stride: Option<u32>,
        fps: Option<f64>,
        size: (u32, u32),
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        sessions: usize,
        lookahead: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        arena_mb: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        audio_rate: Option<u32>,
        audio_channels: u32,
        audio_seconds: Option<f64>,
        feats: Vec<FeatArg>,
        source: &str,
        align: &str,
        short: &str,
        segments: Option<(f64, f64, f64)>,
        table: Option<UnitTable>,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        buckets: Option<Vec<(u32, u32, u32)>>,
        sample_buckets: Option<Vec<u32>>,
        index_cache: bool,
        index_builders: usize,
        cpu_decoders: usize,
        crops: Option<Vec<[f32; 4]>>,
        crops_per_unit: bool,
        crop_jitter: (f32, f32),
        fit: &str,
        pad: Option<(u8, u8, u8)>,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        groups: Option<Values<u32>>,
        offsets: Option<Vec<f64>>,
        spread: Option<f64>,
        whole: bool,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        gpu_pool_mb: usize,
        unit_clamp: Option<Vec<(f64, f64)>>,
        blob: &str,
        clock: Option<String>,
        fields: Option<FieldArgs<'_>>,
        fields_by_unit: bool,
        on_failure: &str,
        report_failures: bool,
        failure_log: Option<PyRef<'_, crate::failures::FailureLog>>,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
        media: Option<PyRef<'_, crate::media::MediaFeed>>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        // (fed by a media plan: its clip steps, each one key (frames, bucket) of its own batch size)
        let (batch, start_step, buckets, sample_buckets) = match &media {
            Some(m) => {
                if feed.is_some() {
                    return Err(PyValueError::new_err(
                        "video engine: a media plan's engine is not part of a join",
                    ));
                }
                let sizes = &m.plan().config().buckets;
                let shapes = m
                    .buckets()
                    .iter()
                    .map(|(k, _)| {
                        let (h, w) = sizes[k.bucket as usize];
                        (k.frames, h, w)
                    })
                    .collect();
                (
                    m.largest_batch() as usize,
                    m.first_step(),
                    Some(shapes),
                    Some(m.row_buckets()),
                )
            }
            None => (batch, start_step, buckets, sample_buckets),
        };
        if device.is_some() {
            crate::cuda::require_driver()?;
        }
        let mut cfg = video_cfg(
            uri,
            batch,
            frames,
            stride,
            fps,
            size,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            sessions,
            lookahead,
            device,
            max_batches_out,
            io_limit,
            arena_mb,
            endpoint,
            region,
            manifest,
            audio_rate,
            audio_channels,
            audio_seconds,
            feats,
            source,
            align,
            short,
            segments,
            table,
            weights,
            mixture,
            last,
            draws,
            order,
            buckets,
            sample_buckets,
            index_cache,
            index_builders,
            cpu_decoders,
            crops,
            crops_per_unit,
            crop_jitter,
            fit,
            pad,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            groups,
            offsets,
            spread,
            whole,
            unit_clamp,
            blob,
            clock,
        )?;
        cfg.fields = field_columns(fields.unwrap_or_default())?;
        cfg.fields_by_unit = fields_by_unit;
        cfg.failures = Policy::parse(on_failure, report_failures).map_err(err)?;
        cfg.failure_log = failure_log.map(|l| l.0.clone()).unwrap_or_default();
        cfg.tuning = tuning_of(tuning.as_ref())?;
        cfg.gpu_pool_bytes = gpu_pool_mb << 20;
        let shared = crate::join::shared(feed.as_ref(), report_failures)?;
        if let Some(m) = &media {
            cfg.bucket_batch = m.buckets().iter().map(|(_, n)| *n).collect();
            let clips = m.clips();
            let lane = py.detach(|| VLane::new_media(cfg, clips)).map_err(err)?;
            let len = lane.len();
            return Ok(VideoLane {
                lane: Unattached::new(Arc::new(Mutex::new(Some(lane)))),
                len,
            });
        }
        let lane = py
            .detach(|| {
                VLane::new_in(
                    cfg,
                    shared.map(|j| j as &dyn forebay_video::video::ClipJoining),
                )
            })
            .map_err(err)?;
        let len = lane.len();
        Ok(VideoLane {
            lane: Unattached::new(Arc::new(Mutex::new(Some(lane)))),
            len,
        })
    }

    /// Nothing to signal: the video lane has no stop handle (`close` waits for a pending `next`).
    fn stop(&self) {}

    /// Free the lane (its threads, buffers and device memory) with the GIL released; later calls raise. A second
    /// call does nothing.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        drop_lane(py, &self.lane);
        Ok(())
    }

    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "video", |l| {
            let s = l.scheduler().stats().to_string();
            match l.window_scheduler() {
                Some(w) => format!("{s}; window reads: {}", w.stats()),
                None => s,
            }
        })
    }

    fn step(&self, py: Python<'_>) -> PyResult<u64> {
        open_lane(py, &self.lane, "video", |l| l.step())
    }

    /// Next batch: (step, frames GpuTensor, labels, rows, positions, clip starts, failures).
    fn next<'py>(&self, py: Python<'py>) -> PyResult<NextClips<'py>> {
        let b = open_lane(py, &self.lane, "video", |l| l.next_batch())?
            .map_err(crate::failures::engine_err)?;
        Ok(video_next(py, b))
    }

    /// Lane counters since start (items, bytes, packets fed, lead-in, index builds, times in ns).
    fn counters(&self, py: Python<'_>) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        open_lane(py, &self.lane, "video", |l| {
            l.counters().into_iter().collect()
        })
    }

    /// What the lane reads: source kind, videos, units, objects, bytes, classes, shapes, per bucket.
    fn facts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let f = open_lane(py, &self.lane, "video", |l| l.facts().clone())?;
        let f = &f;
        let d = pyo3::types::PyDict::new(py);
        d.set_item(
            "source",
            match f.source {
                SourceKind::Manifest => "manifest",
                SourceKind::Folder => "folder",
            },
        )?;
        d.set_item("videos", f.videos)?;
        d.set_item("units", f.units)?;
        d.set_item("objects", f.objects)?;
        d.set_item("media_bytes", f.media_bytes)?;
        d.set_item("classes", f.classes.clone())?;
        d.set_item("shapes", f.shapes.clone())?;
        d.set_item("bucket_videos", f.bucket_videos.clone())?;
        d.set_item("remote", f.remote)?;
        Ok(d)
    }
}

/// A video lane's batch as `VideoLane.next` returns it.
pub(crate) fn video_next(py: Python<'_>, b: forebay_video::video::VideoBatch) -> NextClips<'_> {
    let audio = b.audio.map(LaneTensor::from);
    let fields: Vec<(String, LaneTensor)> = b
        .fields
        .into_iter()
        .map(|(n, t)| (n, LaneTensor::from(t)))
        .collect();
    (
        b.step,
        LaneTensor::from(b.frames),
        audio,
        i64_buffer(py, b.rows.iter().map(|&r| r as i64)),
        i64_buffer(py, b.positions.iter().map(|&p| p as i64)),
        le_buffer(py, b.starts.iter().map(|s| s.to_le_bytes())),
        (
            b.failures,
            (b.replaced, b.zeroed),
            b.bucket,
            b.short,
            i64_buffer(py, b.frame_index.iter().copied()),
            le_buffer(py, b.crops.iter().flatten().map(|v| v.to_le_bytes())),
            i64_buffer(py, b.units.iter().map(|&u| u as i64)),
            b.feats
                .into_iter()
                .map(|(t, n)| (LaneTensor::from(t), i64_buffer(py, n.into_iter())))
                .collect(),
            i64_buffer(py, b.epochs.iter().map(|&e| e as i64)),
            b.valid,
        ),
        fields,
    )
}

fn parse_dtype(s: &str) -> PyResult<DType> {
    DType::parse(s).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// (step, [(name, tensor)], rows, positions, failures, epochs, real items, [(field, tensor)], ragged lengths, failed
/// examples ([`Settled`]), draw keys (from a delivery thread)): rows, positions, epochs, lengths and draw keys as
/// int64 buffers.
pub(crate) type NextTensors<'py> = (
    u64,
    Vec<(String, LaneTensor)>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    usize,
    Bound<'py, PyByteArray>,
    u64,
    Vec<(String, LaneTensor)>,
    Vec<Bound<'py, PyByteArray>>,
    Settled,
    Option<Bound<'py, PyByteArray>>,
);

/// Precomputed-tensor lane: Lance blob columns of raw tensors -> device batches, streamed in chunks.
/// TensorLane's configuration from the Python arguments (also its planner's).
#[allow(clippy::too_many_arguments)]
fn tensor_cfg(
    uri: &str,
    batch: usize,
    tensors: Vec<(String, String, Vec<i64>, bool, String, bool)>,
    seed: u64,
    start_step: u64,
    dp_size: u64,
    dp_rank: u64,
    shuffle: &str,
    items_in_flight: usize,
    chunk_mb: usize,
    window: usize,
    arena_mb: usize,
    device: Option<usize>,
    max_batches_out: usize,
    io_limit: usize,
    endpoint: Option<String>,
    region: &str,
    manifest: Option<String>,
    window_reuse: u32,
    window_pool_mb: u64,
    window_block_mb: u64,
    rule: &str,
    rule_policy: &str,
    weights: Option<Vec<f64>>,
    mixture: Option<MixtureT>,
    last: &str,
    draws: &str,
    order: Option<Py<EpochOrders>>,
    groups: Option<Vec<u32>>,
) -> PyResult<forebay_tensor::tensor::TensorConfig> {
    let specs = tensors
        .into_iter()
        .map(|(name, dt, shape, ragged, codec, gpu_decompress)| {
            if ragged && shape.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "{name}: a ragged tensor needs a shape (max_len, ...)"
                )));
            }
            let codec = match codec.as_str() {
                "raw" => TensorCodec::Raw,
                "fbzc" => TensorCodec::Fbzc,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "{name}: a tensor column is stored raw or fbzc, not {other:?}"
                    )));
                }
            };
            Ok(TensorSpec {
                name,
                dtype: parse_dtype(&dt)?,
                codec,
                gpu_decompress,
                shape,
                ragged,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mut cfg = TensorConfig::new(uri, batch, specs);
    cfg.seed = seed;
    cfg.start_step = start_step;
    cfg.rank = Rank {
        size: dp_size.max(1),
        rank: dp_rank,
    };
    cfg.shuffle = parse_shuffle(shuffle, batch)?;
    cfg.items_in_flight = items_in_flight;
    cfg.chunk = chunk_mb << 20;
    cfg.window = window;
    cfg.arena_bytes = arena_mb << 20;
    cfg.device = device_of(device);
    cfg.max_batches_out = max_batches_out;
    cfg.io_limit = io_limit;
    cfg.endpoint = endpoint;
    cfg.region = region.into();
    cfg.manifest = manifest.map(Into::into);
    cfg.weights = weights;
    cfg.mixture = mixture_spec(mixture)?;
    cfg.last = parse_last(last)?;
    cfg.draws = parse_draws(draws)?;
    cfg.order = order.map(|o| o.get().order());
    cfg.plan_window = window_spec(
        window_reuse,
        window_pool_mb,
        window_block_mb,
        rule,
        rule_policy,
        groups,
    )?;
    Ok(cfg)
}

/// What a tensor lane will read, without reading or a GPU (same arguments as TensorLane).
#[pyclass(module = "forebay._forebay")]
pub struct TensorPlanner {
    planner: forebay_tensor::tensor::TensorPlanner,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl TensorPlanner {
    /// The window plan the planner composes batches from: the one every planner and lane of the pipeline reads.
    #[getter]
    fn window_plan(&self) -> Option<WindowPlan> {
        self.planner.window_plan().cloned().map(WindowPlan)
    }

    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position); None when this lane
    /// makes its batches its own way (the caller walks the plan instead).
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> Option<Vec<(u32, u64)>> {
        self.planner.row_positions(row, &epochs)
    }

    /// What the lane holds while it runs: one dict per allocation (`what`, `place`, `bytes`,
    /// `up_front`, `knob`), computed as the lane sizes them.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        footprint_dicts(py, self.planner.footprint())
    }

    /// First global step of epoch `e` (a step belongs to the epoch of its first item).
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_first_step(e))
    }

    /// The samples epoch `e` delivers over every rank (its real items: a partial end's padding and a budget plan's
    /// filler batches left out).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_samples(e))
    }

    /// This rank's real items in step `step` (its local batch, but in a `last='partial'` epoch's
    /// padded last step).
    fn valid(&self, py: Python<'_>, step: u64) -> u64 {
        py.detach(|| self.planner.valid(step))
    }

    /// The epoch of each stream position (a batch's `position` values).
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> Vec<u32> {
        py.detach(|| self.planner.epochs_of(&positions))
    }

    #[new]
    #[pyo3(signature = (uri, batch, tensors, seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global", items_in_flight=0,
        chunk_mb=1, window=0, arena_mb=256, device=Some(0), max_batches_out=3, io_limit=32, endpoint=None,
        region="us-east-1", manifest=None, window_reuse=0, window_pool_mb=256, window_block_mb=16, rule="none",
        rule_policy="carry", weights=None, mixture=None, last="wrap", draws="per-use", order=None, groups=None, tuning=None, window_columns=None, window_plan=None,
        threads=0, nvcomp_lib=None))]
    #[allow(clippy::too_many_arguments)]
    #[allow(unused_variables)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        tensors: Vec<(String, String, Vec<i64>, bool, String, bool)>,
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        items_in_flight: usize,
        chunk_mb: usize,
        window: usize,
        arena_mb: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        groups: Option<Values<u32>>,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        window_columns: Option<Vec<String>>,
        window_plan: Option<PyRef<'_, WindowPlan>>,
        threads: usize,
        nvcomp_lib: Option<String>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        let mut cfg = tensor_cfg(
            uri,
            batch,
            tensors,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            items_in_flight,
            chunk_mb,
            window,
            arena_mb,
            device,
            max_batches_out,
            io_limit,
            endpoint,
            region,
            manifest,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            weights,
            mixture,
            last,
            draws,
            order,
            groups,
        )?;
        cfg.tuning = tuning_of(tuning.as_ref())?;
        cfg.threads = threads;
        cfg.nvcomp_lib = nvcomp_lib.map(Into::into);
        let dir = (
            cfg.uri.clone(),
            cfg.endpoint.clone(),
            cfg.region.clone(),
            cfg.manifest.clone(),
        );
        sized_window(
            py,
            cfg.plan_window.as_mut(),
            window_columns,
            window_plan,
            move || manifest_dir(&dir.0, dir.1.as_deref(), &dir.2, dir.3.as_ref()),
        )?;
        let planner = py
            .detach(|| forebay_tensor::tensor::TensorPlanner::new(cfg))
            .map_err(err)?;
        let len = planner.len();
        Ok(TensorPlanner { planner, len })
    }

    /// The rows in the order steps `[start, end)` first plan them, then the rest of `0..n`
    /// (`forebay.priming`'s plan order), as an int64 buffer: `chunk` steps at a time, the GIL released.
    fn first_use_order<'py>(
        &self,
        py: Python<'py>,
        n: u64,
        start: u64,
        end: u64,
        chunk: u64,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        crate::prime::first_use_buffer(py, n, start, end, chunk, |s, k| {
            Ok(self.planner.tables(Some(s), k, None).0.row)
        })
    }

    /// (samples, steps) of steps [start, start + steps) as dicts of column lists.
    #[pyo3(signature = (steps, start=None, shuffle=None))]
    fn tables<'py>(
        &self,
        py: Python<'py>,
        steps: u64,
        start: Option<u64>,
        shuffle: Option<&str>,
    ) -> PyResult<(
        Bound<'py, pyo3::types::PyDict>,
        Bound<'py, pyo3::types::PyDict>,
    )> {
        let sh = shuffle
            .map(|s| parse_shuffle(s, self.planner.batch()))
            .transpose()?;
        let (st, tt) = py.detach(|| self.planner.tables(start, steps, sh));
        let a = pyo3::types::PyDict::new(py);
        a.set_item("step", st.step)?;
        a.set_item("slot", st.slot)?;
        a.set_item("position", st.position)?;
        a.set_item("epoch", st.epoch)?;
        a.set_item("row", st.row)?;
        a.set_item("label", st.label)?;
        a.set_item("bytes", st.bytes)?;
        a.set_item("ok", st.ok)?;
        let b = pyo3::types::PyDict::new(py);
        b.set_item("step", tt.step)?;
        b.set_item("samples", tt.samples)?;
        b.set_item("reads", tt.reads)?;
        b.set_item("bytes", tt.bytes)?;
        b.set_item("gets", tt.gets)?;
        b.set_item("fetched", tt.fetched)?;
        Ok((a, b))
    }
}

// ---------------------------------------------------------------------------------------------
// Lane arguments.

/// A lane's footprint (forebay_runtime::footprint) as Python dicts.
pub(crate) fn footprint_dicts<'py>(
    py: Python<'py>,
    uses: Vec<forebay_runtime::footprint::Use>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    uses.into_iter()
        .map(|u| {
            let d = PyDict::new(py);
            d.set_item("what", u.what)?;
            d.set_item("place", u.place.name())?;
            d.set_item("bytes", u.bytes)?;
            d.set_item("up_front", u.up_front)?;
            d.set_item("knob", u.knob)?;
            Ok(d)
        })
        .collect()
}

/// `kw[name]` or `default`.
pub(crate) fn kwarg<'py, T: FromPyObjectOwned<'py>>(
    kw: Option<&Bound<'py, pyo3::types::PyDict>>,
    name: &str,
    default: T,
) -> PyResult<T> {
    match kw.map(|d| d.get_item(name)).transpose()?.flatten() {
        Some(v) if !v.is_none() => v.extract::<T>().map_err(Into::into),
        _ => Ok(default),
    }
}

/// The `retry_*_ms` keys of forebay.Tuning.as_kw() (missing / None keys: defaults).
fn retry_of(d: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<forebay_io::Retry> {
    let ms = |key: &str, default: std::time::Duration| -> PyResult<std::time::Duration> {
        Ok(kwarg::<Option<f64>>(d, key, None)?
            .map_or(default, |v| std::time::Duration::from_secs_f64(v / 1e3)))
    };
    let r = forebay_io::Retry::default();
    Ok(forebay_io::Retry {
        timeout: ms("retry_timeout_ms", r.timeout)?,
        first_wait: ms("retry_first_wait_ms", r.first_wait)?,
        max_wait: ms("retry_max_wait_ms", r.max_wait)?,
        overload_first_wait: ms("retry_overload_first_wait_ms", r.overload_first_wait)?,
        overload_max_wait: ms("retry_overload_max_wait_ms", r.overload_max_wait)?,
    })
}

/// forebay_runtime::Tuning from forebay.Tuning.as_kw() (a dict; missing / None keys: defaults).
pub(crate) fn tuning_of(
    d: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<forebay_runtime::Tuning> {
    Ok(forebay_runtime::Tuning {
        io_threads: kwarg(d, "io_threads", None)?,
        part_size: kwarg(d, "part_size", None)?,
        chunk: kwarg(d, "chunk", None)?,
        local_staged: kwarg(d, "local_staged", None)?,
        remote_staged: kwarg(d, "remote_staged", None)?,
        local_window: kwarg(d, "local_window", None)?,
        remote_window: kwarg(d, "remote_window", None)?,
        tensor_pinned: kwarg(d, "tensor_pinned", None)?,
        gpu_pool: kwarg(d, "gpu_pool", None)?,
        inline_first: kwarg(d, "inline_first", None)?,
        max_inflight_bytes: kwarg(d, "max_inflight_bytes", None)?,
        coalesce_gap: kwarg(d, "coalesce_gap", None)?,
        retry: retry_of(d)?,
        staging_buffers: kwarg(d, "staging_buffers", None)?,
        decode_chunk: kwarg(d, "decode_chunk", None)?,
        hw_jpeg_batch: kwarg(d, "hw_jpeg_batch", None)?,
        hw_jpeg_workers: kwarg(d, "hw_jpeg_workers", None)?,
        gpu_huffman_px: kwarg(d, "gpu_huffman_px", None)?,
        read_arena: kwarg(d, "read_arena", None)?,
        cpu_decode_nice: kwarg(d, "cpu_decode_nice", None)?,
        hybrid_extra_mb: kwarg(d, "hybrid_extra_mb", None)?,
        cache: kwarg(d, "cache", None)?,
        cache_store: kwarg::<Option<String>>(d, "cache_store", None)?
            .map(|s| s.parse())
            .transpose()
            .map_err(pyo3::exceptions::PyValueError::new_err)?
            .unwrap_or_default(),
        cache_dir: kwarg(d, "cache_dir", None)?,
        cache_prefetch: kwarg(d, "cache_prefetch", None)?,
    })
}

/// The `tuning` dict of a **kw lane's arguments.
pub(crate) fn tuning_kw(
    kw: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<forebay_runtime::Tuning> {
    let d: Option<Bound<'_, pyo3::types::PyDict>> =
        match kw.map(|k| k.get_item("tuning")).transpose()?.flatten() {
            Some(v) if !v.is_none() => Some(
                v.cast_into::<pyo3::types::PyDict>()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            ),
            _ => None,
        };
    tuning_of(d.as_ref())
}

// ---------------------------------------------------------------------------------------------
// Row source (Pipeline.python: per-sample user code).

/// A read-only, zero-copy view of bytes forebay read (buffer protocol): memoryview(blob),
/// np.frombuffer(blob, np.uint8), cv2.imdecode(np.frombuffer(blob, np.uint8), ...) use the read
/// buffer in place; bytes(blob) copies. The buffer stays allocated while the Blob (or a view of
/// it) is alive: keep bytes(blob), not the Blob, beyond the sample.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct Blob {
    buf: forebay_core::Buf,
}

#[pymethods]
impl Blob {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if flags & pyo3::ffi::PyBUF_WRITABLE != 0 {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "Blob is read-only",
            ));
        }
        let b = &slf.get().buf;
        // SAFETY: `view` is the caller's Py_buffer; the bytes stay alive while the exporter (slf,
        // whose reference PyBuffer_FillInfo takes) lives, and are never written (readonly = 1).
        let r = unsafe {
            pyo3::ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                b.as_ptr() as *mut std::ffi::c_void,
                b.len() as pyo3::ffi::Py_ssize_t,
                1,
                flags,
            )
        };
        if r == -1 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}

    fn __len__(&self) -> usize {
        self.buf.len()
    }

    fn __bytes__<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        pyo3::types::PyBytes::new(py, &self.buf)
    }
}

/// A row source's configuration from `RowSource`'s (and a decode lane's) keyword arguments.
pub(crate) fn row_config(
    uri: &str,
    batch: usize,
    columns: Vec<String>,
    kw: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<forebay_runtime::rows::RowConfig> {
    let mut c = forebay_runtime::rows::RowConfig::new(uri, batch, columns);
    c.read_blobs = kwarg(kw, "read_blobs", true)?;
    c.tuning = tuning_kw(kw)?;
    c.seed = kwarg(kw, "seed", 0u64)?;
    c.rank = Rank {
        size: kwarg(kw, "dp_size", 1u64)?.max(1),
        rank: kwarg(kw, "dp_rank", 0u64)?,
    };
    c.shuffle = parse_shuffle(&kwarg(kw, "shuffle", "global".to_string())?, batch)?;
    c.io_limit = kwarg(kw, "io_limit", 32usize)?;
    c.arena_bytes = kwarg(kw, "arena_mb", 512usize)? << 20;
    c.endpoint = kwarg(kw, "endpoint", None::<String>)?;
    c.region = kwarg(kw, "region", "us-east-1".to_string())?;
    c.manifest = kwarg(kw, "manifest", None::<String>)?.map(Into::into);
    c.weights = kwarg(kw, "weights", None::<Vec<f64>>)?;
    c.mixture = mixture_spec(kwarg(kw, "mixture", None::<MixtureT>)?)?;
    c.last = parse_last(&kwarg(kw, "last", String::from("wrap"))?)?;
    c.draws = parse_draws(&kwarg(kw, "draws", String::from("per-use"))?)?;
    c.order = kwarg(kw, "order", None::<Py<EpochOrders>>)?.map(|o| o.get().order());
    c.plan_window = window_spec(
        kwarg(kw, "window_reuse", 0u32)?,
        kwarg(kw, "window_pool_mb", 256u64)?,
        kwarg(kw, "window_block_mb", 16u64)?,
        &kwarg(kw, "rule", "none".to_string())?,
        &kwarg(kw, "rule_policy", "carry".to_string())?,
        kwarg(kw, "groups", None::<Vec<u32>>)?,
    )?;
    Ok(c)
}

/// (row, position, epoch, copy, draw key) of one use.
type RowUseT = (u64, u64, u32, u32, i64);

/// The planner's rows per step and their blob bytes, for per-sample Python code (Pipeline.python).
#[pyclass(module = "forebay._forebay")]
pub struct RowSource {
    /// None once closed: `close` frees the source at once, not when the object is collected.
    src: Shared<forebay_runtime::rows::RowSource>,
    #[pyo3(get)]
    len: u64,
    #[pyo3(get)]
    columns: Vec<String>,
}

#[pymethods]
impl RowSource {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position); None when this lane
    /// makes its batches its own way (the caller walks the plan instead).
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> PyResult<Option<Vec<(u32, u64)>>> {
        Ok(self.src.get()?.row_positions(row, &epochs))
    }

    /// What the lane holds while it runs: one dict per allocation (`what`, `place`, `bytes`,
    /// `up_front`, `knob`), computed as the lane sizes them.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        footprint_dicts(py, self.src.get()?.footprint())
    }

    #[new]
    #[pyo3(signature = (uri, batch, columns=None, **kw))]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        columns: Option<Vec<String>>,
        kw: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Self> {
        let c = row_config(uri, batch, columns.unwrap_or_default(), kw)?;
        let src = py
            .detach(|| forebay_runtime::rows::RowSource::new(c))
            .map_err(err)?;
        Ok(RowSource {
            len: src.len(),
            columns: src.columns().to_vec(),
            src: Shared::new(src, "row source"),
        })
    }

    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> PyResult<u64> {
        let src = self.src.get()?;
        Ok(py.detach(|| src.epoch_first_step(e)))
    }

    /// The samples epoch `e` delivers over every rank (its real items).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> PyResult<u64> {
        let src = self.src.get()?;
        Ok(py.detach(|| src.epoch_samples(e)))
    }

    /// This rank's real items in step `step` (its local batch, but in a `last='partial'` epoch's
    /// padded last step).
    fn valid(&self, py: Python<'_>, step: u64) -> PyResult<u64> {
        let src = self.src.get()?;
        Ok(py.detach(|| src.valid(step)))
    }

    /// The epoch of each stream position (a batch's `position` values).
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> PyResult<Vec<u32>> {
        let src = self.src.get()?;
        Ok(py.detach(|| src.epochs_of(&positions)))
    }

    /// Uses of steps [start, start + count): per step a list of (row, position, epoch, copy, draw key). The
    /// steps are read next: a remote dataset's disk cache advances past them.
    fn steps(&self, py: Python<'_>, start: u64, count: u64) -> PyResult<Vec<Vec<RowUseT>>> {
        let src = self.src.get()?;
        Ok(py.detach(|| {
            (start..start + count)
                .map(|s| {
                    src.step(s)
                        .into_iter()
                        .map(|u| (u.row, u.position, u.epoch, u.copy, u.draw as i64))
                        .collect()
                })
                .collect()
        }))
    }

    /// Step `step`'s uses as one buffer of int64 `[5, n]`: the rows, positions, epochs, copies and draw keys
    /// (`np.frombuffer(b, np.int64).reshape(5, -1)`). The same uses as `steps`, for a pipeline that reads no
    /// blob (fields alone): no tuple per use.
    fn step_columns<'py>(&self, py: Python<'py>, step: u64) -> PyResult<Bound<'py, PyBytes>> {
        let src = self.src.get()?;
        let buf = py.detach(|| {
            let uses = src.step(step);
            let n = uses.len();
            let mut out = vec![0i64; 5 * n];
            for (i, u) in uses.iter().enumerate() {
                out[i] = u.row as i64;
                out[n + i] = u.position as i64;
                out[2 * n + i] = u.epoch as i64;
                out[3 * n + i] = u.copy as i64;
                out[4 * n + i] = u.draw as i64;
            }
            out
        });
        let bytes: Vec<u8> = buf.iter().flat_map(|v| v.to_ne_bytes()).collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// The uses of steps [start, start + count) as two buffers of int64: the uses of each step, and `[5, n]` as in
    /// `step_columns`. A preview: the disk cache is left as it is.
    fn preview_columns<'py>(
        &self,
        py: Python<'py>,
        start: u64,
        count: u64,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let src = self.src.get()?;
        let (counts, columns) = py.detach(|| {
            let mut counts = Vec::with_capacity(count as usize);
            let mut columns: [Vec<i64>; 5] = Default::default();
            for s in start..start + count {
                let uses = src.group(s).selection.uses;
                counts.push(uses.len() as i64);
                for u in uses {
                    let values = [
                        u.row as i64,
                        u.position as i64,
                        u.epoch as i64,
                        u.copy as i64,
                        u.draw as i64,
                    ];
                    for (column, v) in columns.iter_mut().zip(values) {
                        column.push(v);
                    }
                }
            }
            let bytes = |v: &[i64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
            (bytes(&counts), bytes(&columns.concat()))
        });
        Ok((PyBytes::new(py, &counts), PyBytes::new(py, &columns)))
    }

    /// Bytes of `columns` (names; None: all) of `rows`: per row a list of Blobs (zero-copy views;
    /// bytes with copy=True; None: unreadable). With `step`, that step's window is made resident
    /// first (window plans).
    #[pyo3(signature = (rows, columns=None, step=None, copy=false))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<u64>,
        columns: Option<Vec<String>>,
        step: Option<u64>,
        copy: bool,
    ) -> PyResult<Vec<Vec<Option<Bound<'py, PyAny>>>>> {
        let src = self.src.get()?;
        let idx: Option<Vec<usize>> = columns
            .map(|cs| {
                cs.iter()
                    .map(|c| {
                        src.columns().iter().position(|x| x == c).ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "column {c:?} not read (have {:?})",
                                src.columns()
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()
            })
            .transpose()?;
        let win = step.and_then(|s| src.step_window(s));
        let got = py
            .detach(|| src.read(&rows, idx.as_deref(), win))
            .map_err(err)?;
        got.into_iter()
            .map(|r| {
                r.into_iter()
                    .map(|b| {
                        b.ok()
                            .map(|buf| {
                                if copy {
                                    Ok(pyo3::types::PyBytes::new(py, &buf).into_any())
                                } else {
                                    Ok(Bound::new(py, Blob { buf })?.into_any())
                                }
                            })
                            .transpose()
                    })
                    .collect()
            })
            .collect()
    }

    /// Bytes per row of the read columns.
    fn row_bytes(&self, rows: Vec<u64>) -> PyResult<Vec<u64>> {
        let src = self.src.get()?;
        Ok(rows.into_iter().map(|r| src.row_bytes(r)).collect())
    }

    fn io_stats(&self) -> PyResult<String> {
        let src = self.src.get()?;
        let s = src.scheduler().stats().to_string();
        Ok(match src.window_scheduler() {
            Some(w) => format!("{s}; window reads: {}", w.stats()),
            None => s,
        })
    }

    /// Nothing to signal: a row source has no stop handle.
    fn stop(&self) {}

    /// Free the source (its scheduler, arena and cache) with the GIL released; later calls raise. A second call
    /// does nothing.
    fn close(&self, py: Python<'_>) {
        self.src.close(py);
    }
}

#[pyclass(module = "forebay._forebay")]
pub struct TensorLane {
    /// Its delivery thread (`deliver`), which ends before the lane.
    delivery: Unattached<crate::delivery::Thread>,
    /// None once closed: `close` frees the engine at once, not when the object is collected.
    pub(crate) lane: Unattached<Arc<Mutex<Option<TLane>>>>,
    /// The lane's stop handle, outside its lock: `close` signals it before it waits for the lock.
    pub(crate) stop: Stop,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl TensorLane {
    #[new]
    #[pyo3(signature = (uri, batch, tensors, seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global", items_in_flight=0,
        chunk_mb=1, window=0, arena_mb=256, device=Some(0), max_batches_out=3, io_limit=32, endpoint=None,
        region="us-east-1", manifest=None, window_reuse=0, window_pool_mb=256, window_block_mb=16, rule="none",
        rule_policy="carry", weights=None, mixture=None, last="wrap", draws="per-use", order=None, groups=None, tuning=None, window_columns=None, window_plan=None, fields=None,
        threads=0, nvcomp_lib=None, on_failure="replace", report_failures=false, failure_log=None, feed=None, media=None, shapes=None, sets=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        tensors: Vec<(String, String, Vec<i64>, bool, String, bool)>,
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        items_in_flight: usize,
        chunk_mb: usize,
        window: usize,
        arena_mb: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        groups: Option<Values<u32>>,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        window_columns: Option<Vec<String>>,
        window_plan: Option<PyRef<'_, WindowPlan>>,
        fields: Option<FieldArgs<'_>>,
        threads: usize,
        nvcomp_lib: Option<String>,
        on_failure: &str,
        report_failures: bool,
        failure_log: Option<PyRef<'_, crate::failures::FailureLog>>,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
        media: Option<PyRef<'_, crate::media::MediaFeed>>,
        shapes: Option<Vec<Vec<Vec<i64>>>>,
        sets: Option<PyRef<'_, crate::sets::SetPlanner>>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        // (fed by a media plan: every step, each one key of its own batch size and, per tensor, item shape)
        let (batch, start_step) = match &media {
            Some(m) => (m.largest_batch() as usize, m.first_step()),
            None => (
                sets.as_ref().map_or(batch, |p| p.plan.most_rows() as usize),
                start_step,
            ),
        };
        if device.is_some() {
            crate::cuda::require_driver()?;
        }
        let mut cfg = tensor_cfg(
            uri,
            batch,
            tensors,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            items_in_flight,
            chunk_mb,
            window,
            arena_mb,
            device,
            max_batches_out,
            io_limit,
            endpoint,
            region,
            manifest,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            weights,
            mixture,
            last,
            draws,
            order,
            groups,
        )?;
        cfg.fields = field_columns(fields.unwrap_or_default())?;
        cfg.tuning = tuning_of(tuning.as_ref())?;
        cfg.threads = threads;
        cfg.nvcomp_lib = nvcomp_lib.map(Into::into);
        cfg.failures = Policy::parse(on_failure, report_failures).map_err(err)?;
        cfg.failure_log = failure_log.map(|l| l.0.clone()).unwrap_or_default();
        if let Some(m) = &media {
            if feed.is_some() {
                return Err(PyValueError::new_err(
                    "tensor engine: a media plan's engine is not part of a join",
                ));
            }
            let keys = m.buckets();
            let shapes = match shapes {
                Some(s) if s.len() == keys.len() => s,
                Some(s) => {
                    return Err(PyValueError::new_err(format!(
                        "tensor engine: {} layouts' shapes for {} keys",
                        s.len(),
                        keys.len()
                    )));
                }
                None => vec![cfg.tensors.iter().map(|t| t.shape.clone()).collect(); keys.len()],
            };
            cfg.keyed = Some(forebay_tensor::tensor::Keyed {
                of_row: Some(std::sync::Arc::new(m.row_buckets())),
                layouts: keys.iter().map(|(_, n)| *n).zip(shapes).collect(),
            });
        } else if let Some(p) = &sets {
            cfg.sets = Some(p.plan.clone());
            let shapes: Vec<_> = cfg.tensors.iter().map(|t| t.shape.clone()).collect();
            cfg.keyed = Some(forebay_tensor::tensor::Keyed {
                of_row: None,
                layouts: p
                    .slot_counts()
                    .into_iter()
                    .map(|n| (n, shapes.clone()))
                    .collect(),
            });
        } else if shapes.is_some() {
            return Err(PyValueError::new_err(
                "tensor engine: shapes per layout are a media plan's (media=)",
            ));
        }
        let dir = (
            cfg.uri.clone(),
            cfg.endpoint.clone(),
            cfg.region.clone(),
            cfg.manifest.clone(),
        );
        sized_window(
            py,
            cfg.plan_window.as_mut(),
            window_columns,
            window_plan,
            move || manifest_dir(&dir.0, dir.1.as_deref(), &dir.2, dir.3.as_ref()),
        )?;
        let shared = crate::join::shared(feed.as_ref(), report_failures)?;
        // (a later lane of a join reads the window plan its first lane built)
        if let (Some(j), Some(w)) = (shared, cfg.plan_window.as_mut())
            && let Some(p) = j.window()
        {
            w.plan = Some(p);
        }
        let media_groups = media.as_ref().map(|m| m.row_groups());
        let lane = py
            .detach(|| {
                let prepared = PreparedTensor::new(cfg)?;
                if let Some(g) = media_groups {
                    return prepared.start(g);
                }
                match shared {
                    Some(j) => {
                        let tap = j.tap(prepared.feed(), prepared.feed())?;
                        prepared.start(tap)
                    }
                    None => {
                        let feed = prepared.feed();
                        prepared.start(feed)
                    }
                }
            })
            .map_err(err)?;
        let len = lane.len();
        Ok(TensorLane {
            delivery: Unattached::new(crate::delivery::Thread::default()),
            stop: lane.stop_handle(),
            lane: Unattached::new(Arc::new(Mutex::new(Some(lane)))),
            len,
        })
    }

    /// Signal the lane to stop, without waiting for it: a pending `next` returns with an error.
    fn stop(&self) {
        self.stop.stop();
    }

    /// Stop the lane and join its threads; raise an error that arrived after the last batch. Signals the lane
    /// before it waits for the lock, so a pending `next` returns. A second call does nothing.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stop.stop();
        py.detach(|| self.delivery.close());
        close_lane(py, &self.lane)
    }

    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "tensor", |l| {
            l.scheduler().stats().to_string()
        })
    }

    fn step(&self, py: Python<'_>) -> PyResult<u64> {
        open_lane(py, &self.lane, "tensor", |l| l.step())
    }

    fn next<'py>(&self, py: Python<'py>) -> PyResult<NextTensors<'py>> {
        let Some(b) = self.delivery.next(py) else {
            let b = open_lane(py, &self.lane, "tensor", |l| l.next_batch())?
                .map_err(crate::failures::engine_err)?;
            return Ok(tensor_next(py, b, None));
        };
        let b = b
            .ok_or_else(|| closed("tensor"))?
            .map_err(crate::delivery::Error::raise)?;
        let crate::delivery::Batch {
            mut parts,
            draws,
            made,
            ..
        } = b;
        let Some(crate::join::Part::Tensor(mut b)) = parts.pop() else {
            unreachable!("a tensor lane delivers tensors");
        };
        b.fields.extend(made);
        Ok(tensor_next(py, b, Some(draws)))
    }

    /// Finish the batches on a thread of the lane's own (see `ImageLane.deliver`).
    #[pyo3(signature = (stages, *, draws, seed, trim, depth, most=1))]
    fn deliver(
        &self,
        stages: Vec<PyRef<'_, crate::delivery::DeliveryStage>>,
        draws: &str,
        seed: u64,
        trim: bool,
        depth: usize,
        most: u64,
    ) -> PyResult<()> {
        let finish = crate::delivery::Finish {
            keys: crate::delivery::Keys {
                draws: parse_draws(draws)?,
                seed,
                most,
            },
            cut: trim,
            stages: &stages,
            depth,
        };
        let lane = Arc::clone(&self.lane);
        self.delivery.over_tensors(lane, finish, self.stop.clone())
    }

    /// Each delivery stage's (name, host time in ns, batches) so far.
    fn stage_times(&self, py: Python<'_>) -> Vec<(String, u64, u64)> {
        self.delivery.stage_times(py)
    }
}

/// A tensor batch as Python receives it ([`NextTensors`]).
pub(crate) fn tensor_next(
    py: Python<'_>,
    b: forebay_tensor::tensor::TensorBatch,
    draws: Option<Vec<u64>>,
) -> NextTensors<'_> {
    let ts = b
        .tensors
        .into_iter()
        .map(|(n, t)| (n, LaneTensor::from(t)))
        .collect();
    (
        b.step,
        ts,
        i64_buffer(py, b.rows.iter().map(|&r| r as i64)),
        i64_buffer(py, b.positions.iter().map(|&p| p as i64)),
        b.failures,
        i64_buffer(py, b.epochs.iter().map(|&e| e as i64)),
        b.valid,
        b.fields
            .into_iter()
            .map(|(n, t)| (n, LaneTensor::from(t)))
            .collect::<Vec<_>>(),
        b.ragged_lens
            .iter()
            .map(|l| i64_buffer(py, l.iter().copied()))
            .collect::<Vec<_>>(),
        (b.replaced, b.zeroed),
        draws.map(|d| i64_buffer(py, d.into_iter().map(|k| k as i64))),
    )
}

/// (step, audio tensor [B, C, T], (lengths, starts), rows, positions, bucket, failures, epochs, real items,
/// [(field, tensor)], (replaced (slot, source slot) pairs, slots delivered zeroed)):
/// lengths, starts, rows, positions and epochs as int64 buffers.
pub(crate) type NextAudio<'py> = (
    u64,
    LaneTensor,
    (Bound<'py, PyByteArray>, Bound<'py, PyByteArray>),
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    u32,
    usize,
    Bound<'py, PyByteArray>,
    u64,
    Vec<(String, LaneTensor)>,
    (Vec<(usize, usize)>, Vec<usize>),
);

/// Audio lane: Lance rows of audio files -> GPU waveform batches [B, C, T] (zero-padded) + lengths.
/// AudioLane's configuration from the Python arguments (also its planner's).
#[allow(clippy::too_many_arguments)]
fn audio_cfg(
    uri: &str,
    batch: usize,
    rate: u32,
    channels: u32,
    max_seconds: f64,
    window: Option<f64>,
    bucket_edges: Option<Vec<f64>>,
    blob: &str,
    seed: u64,
    start_step: u64,
    dp_size: u64,
    dp_rank: u64,
    shuffle: &str,
    threads: usize,
    lookahead: usize,
    device: Option<usize>,
    max_batches_out: usize,
    io_limit: usize,
    endpoint: Option<String>,
    region: &str,
    window_reuse: u32,
    window_pool_mb: u64,
    window_block_mb: u64,
    rule: &str,
    rule_policy: &str,
    weights: Option<Vec<f64>>,
    mixture: Option<MixtureT>,
    last: &str,
    draws: &str,
    order: Option<Py<EpochOrders>>,
    groups: Option<Vec<u32>>,
) -> PyResult<forebay_audio::audio::AudioConfig> {
    let mut cfg = forebay_audio::audio::AudioConfig::new(uri, batch);
    cfg.rate = rate;
    cfg.channels = channels;
    cfg.max_seconds = max_seconds;
    cfg.window = window;
    cfg.bucket_edges = bucket_edges.unwrap_or_default();
    cfg.blob = blob.into();
    cfg.seed = seed;
    cfg.start_step = start_step;
    cfg.rank = Rank {
        size: dp_size.max(1),
        rank: dp_rank,
    };
    cfg.shuffle = parse_shuffle(shuffle, batch)?;
    cfg.threads = threads;
    cfg.lookahead = lookahead;
    cfg.device = device_of(device);
    cfg.max_batches_out = max_batches_out;
    cfg.io_limit = io_limit;
    cfg.endpoint = endpoint;
    cfg.region = region.into();
    cfg.weights = weights;
    cfg.mixture = mixture_spec(mixture)?;
    cfg.last = parse_last(last)?;
    cfg.draws = parse_draws(draws)?;
    cfg.order = order.map(|o| o.get().order());
    cfg.plan_window = window_spec(
        window_reuse,
        window_pool_mb,
        window_block_mb,
        rule,
        rule_policy,
        groups,
    )?;
    Ok(cfg)
}

/// Python audio budget: (seconds, bucket seconds, quadratic, flush_epochs, padded).
type BudgetArgs = (f64, Vec<f64>, Option<f64>, bool, bool);

/// What an audio lane will read, without reading or a GPU (same arguments as AudioLane).
#[pyclass(module = "forebay._forebay")]
pub struct AudioPlanner {
    planner: forebay_audio::audio::AudioPlanner,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl AudioPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position); None when this lane
    /// makes its batches its own way (the caller walks the plan instead).
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> Option<Vec<(u32, u64)>> {
        self.planner.row_positions(row, &epochs)
    }

    /// What the lane holds while it runs: one dict per allocation (`what`, `place`, `bytes`,
    /// `up_front`, `knob`), computed as the lane sizes them.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        footprint_dicts(py, self.planner.footprint())
    }

    /// First global step of epoch `e` (a step belongs to the epoch of its first item).
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_first_step(e))
    }

    /// The samples epoch `e` delivers over every rank (its real items: a partial end's padding and a budget plan's
    /// filler batches left out).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_samples(e))
    }

    /// This rank's real items in step `step` (its local batch, but in a `last='partial'` epoch's
    /// padded last step).
    fn valid(&self, py: Python<'_>, step: u64) -> u64 {
        py.detach(|| self.planner.valid(step))
    }

    /// The epoch of each stream position (a batch's `position` values).
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> Vec<u32> {
        py.detach(|| self.planner.epochs_of(&positions))
    }

    #[new]
    #[pyo3(signature = (uri, batch, rate=16000, channels=1, max_seconds=30.0, window=None, bucket_edges=None,
        blob="audio", seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global", threads=6, lookahead=4,
        device=Some(0), max_batches_out=4, io_limit=32, endpoint=None, region="us-east-1", window_reuse=0,
        window_pool_mb=256, window_block_mb=16, rule="none", rule_policy="carry", weights=None, mixture=None, last="wrap", draws="per-use", order=None, groups=None, tuning=None, decoded_pool_mb=0, budget=None))]
    #[allow(clippy::too_many_arguments)]
    #[allow(unused_variables)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        rate: u32,
        channels: u32,
        max_seconds: f64,
        window: Option<f64>,
        bucket_edges: Option<Vec<f64>>,
        blob: &str,
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        threads: usize,
        lookahead: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        groups: Option<Values<u32>>,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        decoded_pool_mb: usize,
        budget: Option<BudgetArgs>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        let mut cfg = audio_cfg(
            uri,
            batch,
            rate,
            channels,
            max_seconds,
            window,
            bucket_edges,
            blob,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            threads,
            lookahead,
            device,
            max_batches_out,
            io_limit,
            endpoint,
            region,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            weights,
            mixture,
            last,
            draws,
            order,
            groups,
        )?;
        cfg.budget = budget.map(
            |(seconds, bucket_seconds, quadratic, flush_epochs, padded)| {
                forebay_audio::audio::AudioBudget {
                    seconds,
                    bucket_seconds,
                    quadratic,
                    flush_epochs,
                    padded,
                }
            },
        );
        cfg.tuning = tuning_of(tuning.as_ref())?;
        cfg.decoded_pool_bytes = decoded_pool_mb << 20;
        let planner = py
            .detach(|| forebay_audio::audio::AudioPlanner::new(cfg))
            .map_err(err)?;
        let len = planner.len();
        Ok(AudioPlanner { planner, len })
    }

    /// The rows in the order steps `[start, end)` first plan them, then the rest of `0..n`
    /// (`forebay.priming`'s plan order), as an int64 buffer: `chunk` steps at a time, the GIL released.
    fn first_use_order<'py>(
        &self,
        py: Python<'py>,
        n: u64,
        start: u64,
        end: u64,
        chunk: u64,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        crate::prime::first_use_buffer(py, n, start, end, chunk, |s, k| {
            Ok(self.planner.tables(Some(s), k, None).0.row)
        })
    }

    /// (samples, steps) of steps [start, start + steps) as dicts of column lists.
    #[pyo3(signature = (steps, start=None, shuffle=None))]
    fn tables<'py>(
        &self,
        py: Python<'py>,
        steps: u64,
        start: Option<u64>,
        shuffle: Option<&str>,
    ) -> PyResult<(
        Bound<'py, pyo3::types::PyDict>,
        Bound<'py, pyo3::types::PyDict>,
    )> {
        let sh = shuffle
            .map(|s| parse_shuffle(s, self.planner.batch()))
            .transpose()?;
        let (st, tt) = py.detach(|| self.planner.tables(start, steps, sh));
        let a = pyo3::types::PyDict::new(py);
        a.set_item("step", st.step)?;
        a.set_item("slot", st.slot)?;
        a.set_item("position", st.position)?;
        a.set_item("epoch", st.epoch)?;
        a.set_item("row", st.row)?;
        a.set_item("bucket", st.bucket)?;
        a.set_item("duration", st.duration)?;
        a.set_item("seconds", st.seconds)?;
        a.set_item("bytes", st.bytes)?;
        a.set_item("pool_hit", st.pool_hit)?;
        let b = pyo3::types::PyDict::new(py);
        b.set_item("step", tt.step)?;
        b.set_item("bucket", tt.bucket)?;
        b.set_item("samples", tt.samples)?;
        b.set_item("reads", tt.reads)?;
        b.set_item("bytes", tt.bytes)?;
        b.set_item("gets", tt.gets)?;
        b.set_item("fetched", tt.fetched)?;
        b.set_item("batch_seconds", tt.batch_seconds)?;
        b.set_item("audio_seconds", tt.audio_seconds)?;
        b.set_item("padded_seconds", tt.padded_seconds)?;
        b.set_item("pool_hits", tt.pool_hits)?;
        b.set_item("decoded_seconds", tt.decoded_seconds)?;
        Ok((a, b))
    }
}

#[pyclass(module = "forebay._forebay")]
pub struct AudioLane {
    /// None once closed: `close` frees the engine at once, not when the object is collected.
    pub(crate) lane: Unattached<Arc<Mutex<Option<forebay_audio::audio::AudioLane>>>>,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl AudioLane {
    #[new]
    #[pyo3(signature = (uri, batch, rate=16000, channels=1, max_seconds=30.0, window=None, bucket_edges=None,
        blob="audio", seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global", threads=6, lookahead=4,
        device=Some(0), max_batches_out=4, io_limit=32, endpoint=None, region="us-east-1", window_reuse=0,
        window_pool_mb=256, window_block_mb=16, rule="none", rule_policy="carry", weights=None, mixture=None, last="wrap", draws="per-use", order=None, groups=None, tuning=None, decoded_pool_mb=0, budget=None, fields=None, on_failure="replace", report_failures=false, failure_log=None, feed=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        rate: u32,
        channels: u32,
        max_seconds: f64,
        window: Option<f64>,
        bucket_edges: Option<Vec<f64>>,
        blob: &str,
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        threads: usize,
        lookahead: usize,
        device: Option<usize>,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        window_reuse: u32,
        window_pool_mb: u64,
        window_block_mb: u64,
        rule: &str,
        rule_policy: &str,
        weights: Option<Values<f64>>,
        mixture: Option<MixtureT>,
        last: &str,
        draws: &str,
        order: Option<Py<EpochOrders>>,
        groups: Option<Values<u32>>,
        tuning: Option<Bound<'_, pyo3::types::PyDict>>,
        decoded_pool_mb: usize,
        budget: Option<BudgetArgs>,
        fields: Option<FieldArgs<'_>>,
        on_failure: &str,
        report_failures: bool,
        failure_log: Option<PyRef<'_, crate::failures::FailureLog>>,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
    ) -> PyResult<Self> {
        let weights = weights.map(|v| v.0); // (read through the buffer protocol)
        let groups = groups.map(|v| v.0); // (read through the buffer protocol)
        if device.is_some() {
            crate::cuda::require_driver()?;
        }
        let mut cfg = audio_cfg(
            uri,
            batch,
            rate,
            channels,
            max_seconds,
            window,
            bucket_edges,
            blob,
            seed,
            start_step,
            dp_size,
            dp_rank,
            shuffle,
            threads,
            lookahead,
            device,
            max_batches_out,
            io_limit,
            endpoint,
            region,
            window_reuse,
            window_pool_mb,
            window_block_mb,
            rule,
            rule_policy,
            weights,
            mixture,
            last,
            draws,
            order,
            groups,
        )?;
        cfg.fields = field_columns(fields.unwrap_or_default())?;
        cfg.budget = budget.map(
            |(seconds, bucket_seconds, quadratic, flush_epochs, padded)| {
                forebay_audio::audio::AudioBudget {
                    seconds,
                    bucket_seconds,
                    quadratic,
                    flush_epochs,
                    padded,
                }
            },
        );
        cfg.tuning = tuning_of(tuning.as_ref())?;
        cfg.decoded_pool_bytes = decoded_pool_mb << 20;
        cfg.failures = Policy::parse(on_failure, report_failures).map_err(err)?;
        cfg.failure_log = failure_log.map(|l| l.0.clone()).unwrap_or_default();
        let shared = crate::join::shared(feed.as_ref(), report_failures)?;
        let lane = py
            .detach(|| {
                forebay_audio::audio::AudioLane::new_in(
                    cfg,
                    shared.map(|j| j as &dyn forebay_runtime::decode::Joining),
                )
            })
            .map_err(err)?;
        let len = lane.len();
        Ok(AudioLane {
            lane: Unattached::new(Arc::new(Mutex::new(Some(lane)))),
            len,
        })
    }

    /// Nothing to signal: the audio lane has no stop handle (`close` waits for a pending `next`).
    fn stop(&self) {}

    /// Free the lane (its threads, buffers and device memory) with the GIL released; later calls raise. A second
    /// call does nothing.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        drop_lane(py, &self.lane);
        Ok(())
    }

    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "audio", |l| {
            l.scheduler().stats().to_string()
        })
    }

    fn step(&self, py: Python<'_>) -> PyResult<u64> {
        open_lane(py, &self.lane, "audio", |l| l.step())
    }

    /// Counters (monotonic): clips, bytes, decode_ns, samples, padded, failed.
    fn counters(&self, py: Python<'_>) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        open_lane(py, &self.lane, "audio", |l| {
            l.counters().into_iter().collect()
        })
    }

    fn next<'py>(&self, py: Python<'py>) -> PyResult<NextAudio<'py>> {
        let b = open_lane(py, &self.lane, "audio", |l| l.next_batch())?
            .map_err(crate::failures::engine_err)?;
        Ok(audio_next(py, b))
    }
}

/// An audio lane's batch as `AudioLane.next` returns it.
pub(crate) fn audio_next(py: Python<'_>, b: forebay_audio::audio::AudioBatch) -> NextAudio<'_> {
    (
        b.step,
        LaneTensor::from(b.audio),
        (
            i64_buffer(py, b.lengths.iter().map(|&l| l as i64)),
            i64_buffer(py, b.starts.iter().map(|&s| s as i64)),
        ),
        i64_buffer(py, b.rows.iter().map(|&r| r as i64)),
        i64_buffer(py, b.positions.iter().map(|&p| p as i64)),
        b.bucket,
        b.failures,
        i64_buffer(py, b.epochs.iter().map(|&e| e as i64)),
        b.valid,
        b.fields
            .into_iter()
            .map(|(n, t)| (n, LaneTensor::from(t)))
            .collect::<Vec<_>>(),
        (b.replaced, b.zeroed),
    )
}

/// Open the forebay manifest in `dir` (decompressing into `cache_dir`, default the node cache);
/// returns its row count. For tests and timing (lanes open their manifests themselves).
#[pyfunction]
#[pyo3(signature = (dir, cache_dir=None))]
fn manifest_open(py: Python<'_>, dir: &str, cache_dir: Option<&str>) -> PyResult<u64> {
    py.detach(|| {
        let m = match cache_dir {
            Some(c) => forebay_manifest::Manifest::open_with_cache(dir, c.as_ref()),
            None => forebay_manifest::Manifest::open(dir),
        };
        m.map(|m| m.len())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

/// The stored bytes of the local manifest in `dir` (a `_forebay` directory or a version): its blob lengths summed
/// in place (forebay_manifest::Manifest::blob_bytes).
#[pyfunction]
fn manifest_blob_bytes(py: Python<'_>, dir: &str) -> PyResult<u64> {
    py.detach(|| {
        forebay_manifest::Manifest::open(dir)
            .map(|m| m.blob_bytes())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    })
}

/// Each video's class in the folder `uri` (its first sub-directory, -1 for none; int64 buffer) and the classes' names.
#[pyfunction]
#[pyo3(signature = (uri, endpoint=None, region="us-east-1"))]
fn video_folder_labels<'py>(
    py: Python<'py>,
    uri: &str,
    endpoint: Option<&str>,
    region: &str,
) -> PyResult<(Bound<'py, PyByteArray>, Vec<String>)> {
    let (labels, classes) = py
        .detach(|| forebay_video::folder_labels(uri, endpoint, region))
        .map_err(err)?;
    Ok((i64_buffer(py, labels.into_iter()), classes))
}

/// (codec, dtype, shape) of a column's kind as the manifest reader sees it; a ragged axis is None.
type KindT = (&'static str, Option<String>, Option<Vec<Option<usize>>>);

/// The blob columns' kinds of the local manifest in `dir` (a `_forebay` directory or a version), as the engine
/// reads them: columns.arrow's, with kinds.arrow's corrections over them. For tests (lanes read their own).
#[pyfunction]
fn manifest_kinds(
    py: Python<'_>,
    dir: &str,
) -> PyResult<std::collections::BTreeMap<String, KindT>> {
    py.detach(|| forebay_manifest::read_meta(dir.as_ref()))
        .map(|m| {
            m.kinds
                .into_iter()
                .map(|(c, k)| (c, (k.codec.name(), k.dtype, k.shape)))
                .collect()
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Pack an ImageFolder tree into `out` (images.pack + images.idx); returns the image count.
#[pyfunction]
#[pyo3(signature = (root, out, shuffle_seed=Some(0)))]
fn build_pack(py: Python<'_>, root: &str, out: &str, shuffle_seed: Option<u64>) -> PyResult<usize> {
    py.detach(|| forebay_codec::pack::build(root.as_ref(), out.as_ref(), shuffle_seed))
        .map_err(err)
}

fn image_format(f: &str) -> PyResult<forebay_codec::image::Format> {
    match f {
        "auto" => Ok(forebay_codec::image::Format::Auto),
        "fbzc" => Ok(forebay_codec::image::Format::Fbzc),
        _ => Err(PyValueError::new_err(
            "format: 'auto' (JPEG / PNG) or 'fbzc'",
        )),
    }
}

fn blob_filter(
    filter: &str,
    elem: usize,
    width: u32,
    height: u32,
) -> PyResult<forebay_codec::Filter> {
    match filter {
        "none" => Ok(forebay_codec::Filter::None),
        "shuffle" if elem > 0 => Ok(forebay_codec::Filter::Shuffle { elem }),
        "rgb8" if width > 0 && height > 0 => Ok(forebay_codec::Filter::Rgb8 { width, height }),
        _ => Err(PyValueError::new_err(
            "filter: 'none', 'shuffle' (elem > 0) or 'rgb8' (width, height > 0)",
        )),
    }
}

/// Encode bytes as an FBZC blob (forebay_codec): filter "none" | "shuffle" (elem bytes per
/// element) | "rgb8" (packed 8-bit RGB, width x height), then independent zstd chunks of `chunk`
/// bytes at `level`. Exact; decodes on the GPU (nvCOMP) or the CPU.
#[pyfunction]
#[pyo3(signature = (data, filter="none", elem=0, width=0, height=0, chunk=forebay_codec::DEFAULT_CHUNK, level=3))]
#[allow(clippy::too_many_arguments)]
fn encode_blob<'py>(
    py: Python<'py>,
    data: &[u8],
    filter: &str,
    elem: usize,
    width: u32,
    height: u32,
    chunk: usize,
    level: i32,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let f = blob_filter(filter, elem, width, height)?;
    let v = py
        .detach(|| forebay_codec::encode(data, f, chunk, level))
        .map_err(err)?;
    Ok(pyo3::types::PyBytes::new(py, &v))
}

/// Decode an FBZC blob on the CPU (for checks and tools).
#[pyfunction]
fn decode_blob<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let v = py.detach(|| forebay_codec::decode(data)).map_err(err)?;
    Ok(pyo3::types::PyBytes::new(py, &v))
}

/// Debug switches (forebay.debug): verify video frames against a separate decode; decode every
/// picture. None leaves a switch as it is.
#[pyfunction]
#[pyo3(signature = (verify=None, no_skip=None))]
fn set_debug(verify: Option<bool>, no_skip: Option<bool>) {
    if let Some(n) = no_skip {
        forebay_runtime::debug::set_no_skip(n);
    }
    if let Some(v) = verify {
        forebay_runtime::debug::set_verify(v);
    }
}

/// Test hook: rows whose reads (`io_rows`) or decodes (`decode_rows`) fail from now on.
#[pyfunction]
#[pyo3(signature = (io_rows=Vec::new(), decode_rows=Vec::new()))]
fn inject_failures(io_rows: Vec<u64>, decode_rows: Vec<u64>) {
    forebay_runtime::debug::inject_failures(&io_rows, &decode_rows);
}

/// Re-encode a PNG (any colour type forebay reads) as an FBZC RGB image.
#[pyfunction]
#[pyo3(signature = (png, level=3))]
fn png_to_fbzc<'py>(
    py: Python<'py>,
    png: &[u8],
    level: i32,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let v = py
        .detach(|| {
            let (w, h) = forebay_codec::image::png_size(png)?;
            let mut rgb = vec![0; (w * h * 3) as usize];
            forebay_codec::image::png_decode_rgb(png, &mut rgb, &mut Vec::new())?;
            forebay_codec::image::fbzc_encode_rgb(&rgb, w, h, level)
        })
        .map_err(err)?;
    Ok(pyo3::types::PyBytes::new(py, &v))
}

/// Decode a PNG, WebP, TIFF or JPEG 2000 (format "auto") or FBZC image (format "fbzc") to (height, width, packed RGB
/// bytes) on the CPU, for checks and tools.
#[pyfunction]
#[pyo3(signature = (data, format="auto"))]
fn decode_lossless<'py>(
    py: Python<'py>,
    data: &[u8],
    format: &str,
) -> PyResult<(u32, u32, Bound<'py, pyo3::types::PyBytes>)> {
    let f = image_format(format)?;
    let (w, h, v) = py
        .detach(|| {
            let (w, h) = forebay_codec::image::lossless_size(data, f)?;
            let mut rgb = vec![0; (w * h * 3) as usize];
            forebay_codec::image::lossless_decode_rgb(data, f, &mut rgb, &mut Vec::new())?;
            Ok::<_, forebay_codec::image::Error>((w, h, rgb))
        })
        .map_err(err)?;
    Ok((h, w, pyo3::types::PyBytes::new(py, &v)))
}

/// Start recording spans in memory (forebay.trace's context manager calls this).
#[pyfunction]
fn trace_start(max_events: usize, newest: bool) {
    forebay_core::trace::start(max_events, newest)
}

/// The recorded spans that overlap [from_ns, to_ns] (time.monotonic_ns()) as Chrome trace events separated by
/// commas, and their number: `pid` is a JSON value, `shift_ns` is added to every time.
#[pyfunction]
fn trace_events<'py>(
    py: Python<'py>,
    from_ns: u64,
    to_ns: u64,
    pid: &str,
    shift_ns: i64,
) -> (Bound<'py, PyBytes>, usize) {
    let (b, n) = py.detach(|| forebay_core::trace::events_between(from_ns, to_ns, pid, shift_ns));
    (PyBytes::new(py, &b), n)
}

/// Stop recording and write the spans as Chrome trace JSON to `path` (None: nowhere); returns (spans, dropped).
#[pyfunction]
fn trace_dump(py: Python<'_>, path: Option<std::path::PathBuf>) -> PyResult<(usize, usize)> {
    py.detach(|| forebay_core::trace::dump(path.as_deref()))
        .map_err(err)
}

/// Record a finished span (CLOCK_MONOTONIC ns: time.monotonic_ns()) on the calling thread.
#[pyfunction]
fn trace_record(name: &str, t0_ns: u64, t1_ns: u64) {
    forebay_core::trace::record(name, t0_ns, t1_ns)
}

/// Whether Nsight Systems' NVTX injection is attached (forebay's ranges are then recorded).
#[pyfunction]
fn nvtx_enabled() -> bool {
    forebay_gpu::nvtx::enabled()
}

/// Open an NVTX range (domain "forebay") on the calling thread; nvtx_pop closes it.
#[pyfunction]
fn nvtx_push(name: &str) -> PyResult<()> {
    let c = std::ffi::CString::new(name).map_err(|e| PyValueError::new_err(e.to_string()))?;
    forebay_gpu::nvtx::push(&c);
    Ok(())
}

#[pyfunction]
fn nvtx_pop() {
    forebay_gpu::nvtx::pop()
}

/// Each sample's draw key (forebay_plan::draw_key) from the plan `seed`, its unit, epoch and position
/// under `draws`: int64 arrays in, an int64 array (as bytes) out.
#[pyfunction]
fn draw_keys<'py>(
    py: Python<'py>,
    draws: &str,
    seed: u64,
    units: Values<i64>,
    epochs: Values<i64>,
    positions: Values<i64>,
) -> PyResult<Bound<'py, PyBytes>> {
    let d = parse_draws(draws)?;
    let out: Vec<u8> = units
        .0
        .iter()
        .zip(&epochs.0)
        .zip(&positions.0)
        .flat_map(|((&u, &e), &p)| {
            (forebay_plan::draw_key(d, seed, u as u64, e as u32, p as u64) as i64).to_le_bytes()
        })
        .collect();
    Ok(PyBytes::new(py, &out))
}

/// How a group's failures resolve (see the whole-example policy, `forebay_source::example::settle`), as
/// (src, zeroed): `src` is `None` when nothing is replaced, else the source slot of every slot; `zeroed` lists the
/// failed slots delivered zeroed (`on_failure="deliver"` when every example of the valid prefix failed). Raises
/// when every example of the valid prefix failed under `on_failure="replace"`.
#[pyfunction]
#[pyo3(signature = (failed, valid, step, on_failure="replace"))]
fn substitutes(
    failed: Vec<bool>,
    valid: usize,
    step: u64,
    on_failure: &str,
) -> PyResult<(Option<Vec<usize>>, Vec<usize>)> {
    use forebay_source::example::{Resolution, settle};
    let policy = Policy::parse(on_failure, false).map_err(err)?;
    Ok(
        match settle(&failed, valid, policy, "pipeline", step)
            .map_err(crate::failures::engine_err)?
        {
            Resolution::Intact | Resolution::Lost => (None, Vec::new()),
            Resolution::Substituted(src) => (Some(src), Vec::new()),
            Resolution::Zeroed => (None, (0..failed.len()).filter(|&i| failed[i]).collect()),
        },
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // (under Nsight Systems every trace span is an NVTX range too)
    if forebay_gpu::nvtx::enabled() {
        forebay_core::trace::set_nvtx(forebay_core::trace::Nvtx {
            push: forebay_gpu::nvtx::push,
            pop: forebay_gpu::nvtx::pop,
        });
    }
    m.add_function(wrap_pyfunction!(draw_keys, m)?)?;
    m.add_function(wrap_pyfunction!(substitutes, m)?)?;
    m.add_function(wrap_pyfunction!(image_size, m)?)?;
    m.add_function(wrap_pyfunction!(size_columns, m)?)?;
    m.add_function(wrap_pyfunction!(image_info, m)?)?;
    m.add_function(wrap_pyfunction!(transcode_image, m)?)?;
    m.add_function(wrap_pyfunction!(prime_chat_images, m)?)?;
    m.add_function(wrap_pyfunction!(chat_image_differences, m)?)?;
    m.add_function(wrap_pyfunction!(encode_image, m)?)?;
    m.add_function(wrap_pyfunction!(decode_image, m)?)?;
    m.add_function(wrap_pyfunction!(nvtx_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(nvtx_push, m)?)?;
    m.add_function(wrap_pyfunction!(nvtx_pop, m)?)?;
    m.add_function(wrap_pyfunction!(trace_dump, m)?)?;
    m.add_function(wrap_pyfunction!(trace_start, m)?)?;
    m.add_function(wrap_pyfunction!(trace_events, m)?)?;
    m.add_function(wrap_pyfunction!(trace_record, m)?)?;
    m.add_function(wrap_pyfunction!(encode_blob, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_open, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_blob_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_kinds, m)?)?;
    m.add_function(wrap_pyfunction!(video_folder_labels, m)?)?;
    m.add_function(wrap_pyfunction!(decode_blob, m)?)?;
    m.add_function(wrap_pyfunction!(png_to_fbzc, m)?)?;
    m.add_function(wrap_pyfunction!(decode_lossless, m)?)?;
    m.add_class::<GpuTensor>()?;
    m.add_class::<HostTensor>()?;
    m.add_class::<EpochOrders>()?;
    m.add_class::<DeviceView>()?;
    m.add_class::<ImageLane>()?;
    m.add_class::<ImagePlanner>()?;
    m.add_class::<WindowPlan>()?;
    m.add_class::<AudioPlanner>()?;
    m.add_class::<VideoPlanner>()?;
    m.add_class::<TensorPlanner>()?;
    m.add_class::<VideoLane>()?;
    m.add_class::<TensorLane>()?;
    m.add_class::<AudioLane>()?;
    m.add_class::<AugmentExec>()?;
    m.add_class::<crate::delivery::DeliveryStage>()?;
    m.add_class::<GeometricExec>()?;
    m.add_class::<KernelExec>()?;
    m.add_function(wrap_pyfunction!(quiesce, m)?)?;
    m.add_function(wrap_pyfunction!(set_debug, m)?)?;
    m.add_function(wrap_pyfunction!(inject_failures, m)?)?;
    m.add_class::<RowSource>()?;
    m.add_class::<Blob>()?;
    m.add_class::<FieldGather>()?;
    m.add_function(wrap_pyfunction!(build_pack, m)?)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The fused augment stage run from Rust (forebay_augment::augment_exec).

/// forebay.augment.fused's work in one call per batch: draws, one parameter upload and the Triton
/// kernels on the caller's stream (the array library's current stream), the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct AugmentExec {
    pub(crate) inner: Arc<Mutex<forebay_augment::augment_exec::AugmentExec>>,
}

#[pymethods]
impl AugmentExec {
    #[new]
    #[pyo3(signature = (geo, aug, *, device=0, out_dtype="float32", ra=None))]
    fn new(
        py: Python<'_>,
        geo: Vec<forebay_plan::augment::GeoOp>,
        aug: forebay_plan::augment::AugSpec,
        device: usize,
        out_dtype: &str,
        ra: Option<forebay_plan::augment::RaSpec>,
    ) -> PyResult<Self> {
        crate::cuda::require_driver()?;
        let spec = forebay_augment::augment_exec::AugmentSpec {
            geo,
            aug,
            out: parse_dtype(out_dtype)?,
            ra,
        };
        let ex = py
            .detach(|| {
                let ctx = cudarc::driver::CudaContext::new(device)
                    .map_err(forebay_augment::Error::from)?;
                forebay_augment::augment_exec::AugmentExec::new(ctx, spec)
            })
            .map_err(err)?;
        Ok(AugmentExec {
            inner: Arc::new(Mutex::new(ex)),
        })
    }

    /// (ch, cw) of the output for an (h, w) input.
    fn out_size(&self, py: Python<'_>, h: u32, w: u32) -> (u32, u32) {
        locked(py, &self.inner, |e| e.out_size(h, w))
    }

    /// Augment `x` (any DLPack array: uint8 [draws x frames, 3, H, W], contiguous, on this
    /// executor's GPU) for column `column`; `occlude`: fill Occlude's boxes (when the stage has
    /// one) last. Returns the output (a forebay tensor: wrap it with the array library's
    /// from_dlpack, zero-copy; it waits for the work on the consumer's stream). Every `rows` draws in turn are one
    /// sample's.
    #[pyo3(signature = (x, frames, draws, column, occlude, rows=1))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        frames: u32,
        draws: Values<i64>,
        column: u32,
        occlude: bool,
        rows: usize,
    ) -> PyResult<GpuTensor> {
        let Values(draws) = draws;
        let x = import_array(x, Some(&locked(py, &self.inner, |e| e.stream().clone())))?;
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        let t = locked(py, &self.inner, |e| {
            e.run(x, frames, &keys, column, occlude, rows)
        })
        .map_err(err)?;
        Ok(t.into())
    }
}

// ---------------------------------------------------------------------------------------------
// The geometric targets run from Rust (forebay_augment::geometric_exec).

/// An array argument read through the buffer protocol: a NumPy array's values with no Python
/// object per value, as the per-batch executors take draw keys, labels and crops. A list or tuple
/// also works (read item by item).
/// A mixture's groups as Python gives them: (each unit's group, -1 for none; each unit's expected uses per epoch;
/// later phases as (first step, the groups' shares then); the spread; positions per blend block).
pub(crate) type MixtureT = (Values<i64>, Values<f64>, Vec<(u64, Vec<f64>)>, String, u64);

/// The planner's groups of a mixture ([`MixtureT`]).
pub(crate) fn mixture_spec(m: Option<MixtureT>) -> PyResult<Option<forebay_plan::GroupSpec>> {
    m.map(|(groups, uses, phases, spread, block)| {
        Ok(forebay_plan::GroupSpec {
            group_of: groups
                .0
                .iter()
                .map(|&g| u32::try_from(g).unwrap_or(u32::MAX))
                .collect(),
            uses: uses.0,
            phases,
            spread: parse_spread(&spread)?,
            block,
        })
    })
    .transpose()
}

/// A `forebay.Spread` value.
pub(crate) fn parse_spread(s: &str) -> PyResult<forebay_plan::Spread> {
    match s {
        "even" => Ok(forebay_plan::Spread::Even),
        "random" => Ok(forebay_plan::Spread::Random),
        other => Err(PyValueError::new_err(format!(
            "spread {other:?}: even or random"
        ))),
    }
}

pub(crate) struct Values<T>(pub Vec<T>);

impl<'a, 'py, T> FromPyObject<'a, 'py> for Values<T>
where
    T: pyo3::buffer::Element + Copy,
    Vec<T>: pyo3::conversion::FromPyObjectOwned<'py>,
{
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(buf) = pyo3::buffer::PyBuffer::<T>::get(&obj) {
            return Ok(Values(buf.to_vec(obj.py())?));
        }
        obj.extract::<Vec<T>>().map(Values).map_err(Into::into)
    }
}

/// A decoder's crops as geometric maps (`GeometricExec.run` / `CpuGeometricExec.run` with `crops=`):
/// `crops` a float32 array of `(x, y, w, h)` per sample, `flips` a uint8 array of one value per
/// sample, `out` the output (H, W). None when no crops are given.
pub(crate) fn crop_maps(
    crops: Option<&Bound<'_, PyAny>>,
    flips: Option<&Bound<'_, PyAny>>,
    out: Option<(u32, u32)>,
) -> PyResult<Option<forebay_plan::augment::GeoParams>> {
    let Some(crops) = crops else {
        return match (flips, out) {
            (None, None) => Ok(None),
            _ => Err(PyValueError::new_err(
                "geometric: flips= and out= go with crops=",
            )),
        };
    };
    let out = out.ok_or_else(|| PyValueError::new_err("geometric: crops= needs out="))?;
    let Values(v) = crops.extract::<Values<f32>>()?;
    if v.len() % 4 != 0 {
        return Err(PyValueError::new_err(
            "geometric: crops= holds (x, y, w, h) per sample",
        ));
    }
    let boxes: Vec<[f64; 4]> = v
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| c.map(|x| x as f64))
        .collect();
    let fl: Vec<bool> = match flips {
        Some(f) => f
            .extract::<Values<u8>>()?
            .0
            .into_iter()
            .map(|b| b != 0)
            .collect(),
        None => vec![false; boxes.len()],
    };
    forebay_plan::augment::crop_params(&boxes, &fl, out)
        .map(Some)
        .map_err(PyValueError::new_err)
}

/// forebay.geometric.apply's work in one call per batch: the draws, one parameter upload and one
/// Triton kernel per target on the executor's stream, the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct GeometricExec {
    pub(crate) inner: Arc<Mutex<forebay_augment::geometric_exec::GeometricExec>>,
}

#[pymethods]
impl GeometricExec {
    #[new]
    #[pyo3(signature = (geo, *, device=0))]
    fn new(
        py: Python<'_>,
        geo: Vec<forebay_plan::augment::GeoOp>,
        device: usize,
    ) -> PyResult<Self> {
        crate::cuda::require_driver()?;
        let ex = py
            .detach(|| {
                let ctx = cudarc::driver::CudaContext::new(device)
                    .map_err(forebay_augment::Error::from)?;
                forebay_augment::geometric_exec::GeometricExec::new(ctx, geo)
            })
            .map_err(err)?;
        Ok(GeometricExec {
            inner: Arc::new(Mutex::new(ex)),
        })
    }

    /// Transform `targets` ([(Role, array)]: any DLPack arrays on this executor's GPU) of a batch
    /// with draw keys `draws` (an int64 array); `size`: the input (H, W) when no image-like target gives
    /// it. Returns one forebay tensor per target, in order.
    ///
    /// `crops` (float32 `(x, y, w, h)` per sample), `flips` (uint8, one per sample) and
    /// `out` (H, W): apply a decoder's crops instead of the executor's draws
    /// ([`crop_maps`]).
    #[pyo3(signature = (targets, draws, size=None, *, crops=None, flips=None, out=None))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        targets: Vec<(forebay_plan::augment::Role, Bound<'_, PyAny>)>,
        draws: Values<i64>,
        size: Option<(u32, u32)>,
        crops: Option<Bound<'_, PyAny>>,
        flips: Option<Bound<'_, PyAny>>,
        out: Option<(u32, u32)>,
    ) -> PyResult<Vec<GpuTensor>> {
        let Values(draws) = draws;
        let params = crop_maps(crops.as_ref(), flips.as_ref(), out)?;
        let stream = locked(py, &self.inner, |e| e.stream().clone());
        let tg = targets
            .iter()
            .map(|(r, a)| Ok((*r, import_array(a, Some(&stream))?)))
            .collect::<PyResult<Vec<_>>>()?;
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        let outs = py
            .detach(|| self.inner.lock().unwrap().run(tg, &keys, size, params))
            .map_err(err)?;
        Ok(outs.into_iter().map(GpuTensor::from).collect())
    }
}

// ---------------------------------------------------------------------------------------------
// Declarative Triton launches run from Rust (forebay_augment::kernel_exec; forebay.kernel.Kernel).

/// A KernelSpec's launches in one call per batch, the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct KernelExec {
    pub(crate) inner: Arc<Mutex<forebay_augment::kernel_exec::KernelExec>>,
    pub(crate) spec: forebay_plan::kernel::KernelSpec,
}

#[pymethods]
impl KernelExec {
    #[new]
    #[pyo3(signature = (spec, seed=0, *, device=0))]
    fn new(
        py: Python<'_>,
        spec: forebay_plan::kernel::KernelSpec,
        seed: u64,
        device: usize,
    ) -> PyResult<Self> {
        crate::cuda::require_driver()?;
        let ex = py
            .detach(|| {
                let ctx = cudarc::driver::CudaContext::new(device)
                    .map_err(forebay_augment::Error::from)?;
                forebay_augment::kernel_exec::KernelExec::new(ctx, seed)
            })
            .map_err(err)?;
        Ok(KernelExec {
            inner: Arc::new(Mutex::new(ex)),
            spec,
        })
    }

    /// The executor's CUDA stream.
    fn stream(&self, py: Python<'_>) -> u64 {
        locked(py, &self.inner, |e| e.stream().cu_stream() as u64)
    }

    /// Run the launches on `inputs` (DLPack arrays: on this executor's GPU, or host arrays) for the
    /// batch's `draws`: the returned outputs as forebay tensors.
    fn run(
        &self,
        py: Python<'_>,
        inputs: Vec<Bound<'_, PyAny>>,
        draws: Values<i64>,
    ) -> PyResult<Vec<GpuTensor>> {
        let Values(draws) = draws;
        let stream = locked(py, &self.inner, |e| e.stream().clone());
        let imports = inputs
            .iter()
            .map(|x| import_array(x, Some(&stream)))
            .collect::<PyResult<Vec<_>>>()?;
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        let out =
            locked(py, &self.inner, |e| e.run(&self.spec, imports, &[], &keys)).map_err(err)?;
        Ok(out.into_iter().map(GpuTensor::from).collect())
    }
}

/// Release every import the executors still hold for in-flight work and leak any later ones, then stop the image
/// lanes' GPU library decodes and wait for those in flight: forebay registers it with atexit (a deleter taking the
/// GIL while Python finalises would abort the process). The GIL is released while it waits.
#[pyfunction]
fn quiesce(py: Python<'_>) {
    py.detach(|| {
        forebay_augment::quiesce();
        forebay_image::image::quiesce_gpu_decodes();
    });
}

/// What an image stores, from its header: (width, height, channels, alpha, depth "u8" / "u16" / "f32").
#[pyfunction]
#[pyo3(signature = (data, values=false))]
fn image_info(
    py: Python<'_>,
    data: &[u8],
    values: bool,
) -> PyResult<(u32, u32, u32, bool, &'static str)> {
    use forebay_codec::image::native::{Depth, info, info_values};
    let i = py
        .detach(|| {
            if values {
                info_values(data)
            } else {
                info(data)
            }
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let depth = match i.depth {
        Depth::U8 => "u8",
        Depth::U16 => "u16",
        Depth::F32 => "f32",
    };
    Ok((i.width, i.height, i.channels, i.alpha, depth))
}

/// The columns among `columns` that hold blob column `column`'s `(width, height)`: `forebay_runtime::size_columns`.
#[pyfunction]
fn size_columns(column: &str, columns: Vec<String>) -> Option<(String, String)> {
    forebay_runtime::size_columns(column, |c| columns.iter().any(|x| x == c))
}

/// (width, height) of a JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000 or FBZC image, from its header.
#[pyfunction]
fn image_size(py: Python<'_>, data: &[u8]) -> PyResult<(u32, u32)> {
    py.detach(|| {
        if forebay_codec::image::avif::is_avif(data) {
            forebay_codec::image::avif::size(data)
        } else {
            forebay_codec::image::transcode::size(data)
        }
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Decode an image for comparison: (samples, width, height, components, bytes per sample); images as 8-bit
/// RGB, masks as stored (16-bit big endian).
#[pyfunction]
fn decode_image<'py>(
    py: Python<'py>,
    data: &[u8],
    mask: bool,
) -> PyResult<(Bound<'py, pyo3::types::PyBytes>, u32, u32, usize, usize)> {
    let (b, w, h, c, s) = py
        .detach(|| forebay_codec::image::transcode::decode(data, mask))
        .map_err(|e| PyValueError::new_err(format!("image decode: {e}")))?;
    Ok((pyo3::types::PyBytes::new(py, &b), w, h, c, s))
}

/// Transcode one image for priming (forebay_codec::image::transcode): decode, resize to (width, height) (None: keep),
/// encode as `codec` ("jpeg" at `quality`, "png", "fbzc" in `chunk`-byte frames at zstd `level`, or "raw": the
/// lane's planar output of (out_h, out_w)). A `mask` keeps its stored samples (nearest-neighbour resize, PNG).
/// Returns (bytes, width, height). Releases the GIL.
/// Encode interleaved pixels (height x width x channels; 8-bit, or 16-bit native-endian) as PNG, or 8-bit RGB as
/// JPEG: the bytes of a `forebay.writer.Image` value.
#[pyfunction]
#[pyo3(signature = (pixels, height, width, channels, bits, jpeg=false, quality=95))]
#[allow(clippy::too_many_arguments)]
fn encode_image<'py>(
    py: Python<'py>,
    pixels: &[u8],
    height: u32,
    width: u32,
    channels: u32,
    bits: u32,
    jpeg: bool,
    quality: i32,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let out = py
        .detach(|| {
            forebay_codec::image::transcode::encode_pixels(
                pixels, width, height, channels, bits, jpeg, quality,
            )
        })
        .map_err(err)?;
    Ok(pyo3::types::PyBytes::new(py, &out))
}

/// A row of `Codec.IMAGES` with its images stored at the size they are used, as "jpeg" (4:4:4) or "png".
#[pyfunction]
fn prime_chat_images<'py>(
    py: Python<'py>,
    data: &[u8],
    codec: &str,
    quality: i32,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    use forebay_image::decode::{Store, prime};
    let store = match codec {
        "jpeg" => Store::Jpeg { quality },
        "png" => Store::Png,
        c => return Err(PyValueError::new_err(format!("codec {c}: jpeg or png"))),
    };
    let out = py
        .detach(|| prime(data, store))
        .map_err(|e| PyValueError::new_err(format!("images of a conversation: {e}")))?;
    Ok(pyo3::types::PyBytes::new(py, &out))
}

/// The mean squared difference of each image's pixels between two rows of `Codec.IMAGES` with the same images.
#[pyfunction]
fn chat_image_differences(py: Python<'_>, a: &[u8], b: &[u8]) -> PyResult<Vec<f64>> {
    py.detach(|| forebay_image::decode::differences(a, b))
        .map_err(|e| PyValueError::new_err(format!("images of a conversation: {e}")))
}

#[pyfunction]
#[pyo3(signature = (data, mask, size=None, codec="jpeg", quality=95, chunk=32768, level=3, out=None))]
#[allow(clippy::too_many_arguments)]
fn transcode_image<'py>(
    py: Python<'py>,
    data: &[u8],
    mask: bool,
    size: Option<(u32, u32)>,
    codec: &str,
    quality: i32,
    chunk: usize,
    level: i32,
    out: Option<(u32, u32)>,
) -> PyResult<(Bound<'py, pyo3::types::PyBytes>, u32, u32)> {
    use forebay_codec::image::transcode::{Codec, transcode};
    let codec = match (codec, out) {
        ("jpeg", _) => Codec::Jpeg { quality },
        ("png", _) => Codec::Png,
        ("fbzc", _) => Codec::Fbzc { chunk, level },
        ("raw", Some((out_h, out_w))) => Codec::Raw { out_h, out_w },
        ("raw", None) => {
            return Err(PyValueError::new_err(
                "raw transcode: out=(height, width) is required",
            ));
        }
        (c, _) => {
            return Err(PyValueError::new_err(format!(
                "codec {c}: jpeg, png, fbzc or raw"
            )));
        }
    };
    let t = py
        .detach(|| transcode(data, mask, size, codec))
        .map_err(|e| PyValueError::new_err(format!("image transcode: {e}")))?;
    Ok((pyo3::types::PyBytes::new(py, &t.data), t.width, t.height))
}
