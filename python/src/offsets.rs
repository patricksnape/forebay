//! `Pipeline.offsets` (forebay._offsets.Offsets): the gather of the rows around each anchor in Rust, on the
//! values array in place, and for GPU batches one pinned upload on the stage's own stream.

use std::collections::HashMap;
use std::sync::Mutex;

use forebay_augment::offsets::{HostUploads, Rows};
use forebay_runtime::device::DType;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyByteArray;

use crate::borrowed::Borrowed;
use crate::engine::{GpuTensor, Values};

/// The values `[N, ...]` (read in place), the deltas and each row's group bounds; one uploader per GPU.
#[pyclass(module = "forebay._forebay")]
pub struct OffsetsExec {
    values: Borrowed<u8>,
    row_bytes: usize,
    /// The shape of one row and its dtype (None: a dtype forebay's tensors do not carry; host batches only).
    row: Vec<i64>,
    dtype: Option<DType>,
    deltas: Vec<i64>,
    start: Vec<i64>,
    end: Vec<i64>,
    uploads: Mutex<HashMap<usize, HostUploads>>,
}

impl OffsetsExec {
    fn gather(&self, anchors: &[i64]) -> PyResult<(Vec<u8>, Vec<u8>)> {
        Rows {
            values: self.values.slice(),
            row_bytes: self.row_bytes,
            start: &self.start,
            end: &self.end,
        }
        .gather(anchors, &self.deltas)
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymethods]
impl OffsetsExec {
    /// `values`: the values array's bytes (uint8, C-contiguous), `row` the shape of one of its rows, `row_bytes`
    /// its size and `dtype` its dtype name (None: not one of forebay's); `start` / `end` (int64) each row's group
    /// bounds.
    #[new]
    #[pyo3(signature = (values, row, row_bytes, dtype, deltas, start, end))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        values: &Bound<'_, PyAny>,
        row: Vec<i64>,
        row_bytes: usize,
        dtype: Option<&str>,
        deltas: Vec<i64>,
        start: Values<i64>,
        end: Values<i64>,
    ) -> PyResult<Self> {
        let values = Borrowed::<u8>::get(values, "OffsetsExec(values)")?;
        let n = start.0.len();
        if end.0.len() != n || row_bytes * n != values.slice().len() {
            return Err(PyValueError::new_err(format!(
                "OffsetsExec: {} bytes of values, {n} rows of {row_bytes} bytes, {} group ends",
                values.slice().len(),
                end.0.len()
            )));
        }
        let dtype = dtype
            .map(DType::parse)
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(OffsetsExec {
            values,
            row_bytes,
            row,
            dtype,
            deltas,
            start: start.0,
            end: end.0,
            uploads: Mutex::new(HashMap::new()),
        })
    }

    /// The gathered values and the padding mask of `anchors` (int64) as host bytearrays (writable arrays): `[B, K, *row]` values and
    /// `[B, K]` bools (0 / 1).
    fn host<'py>(
        &self,
        py: Python<'py>,
        anchors: Values<i64>,
    ) -> PyResult<(Bound<'py, PyByteArray>, Bound<'py, PyByteArray>)> {
        let (v, pad) = py.detach(|| self.gather(&anchors.0))?;
        Ok((PyByteArray::new(py, &v), PyByteArray::new(py, &pad)))
    }

    /// As `host`, on GPU `device`: two forebay tensors, ready on the stage's stream.
    fn device(
        &self,
        py: Python<'_>,
        anchors: Values<i64>,
        device: usize,
    ) -> PyResult<(GpuTensor, GpuTensor)> {
        let dtype = self.dtype.ok_or_else(|| {
            PyValueError::new_err("offsets: values of this dtype go to the host only (to_numpy)")
        })?;
        crate::cuda::require_driver()?;
        py.detach(|| {
            let (v, pad) = self.gather(&anchors.0)?;
            let (b, k) = (anchors.0.len() as i64, self.deltas.len() as i64);
            let rt = |e: forebay_augment::Error| PyRuntimeError::new_err(e.to_string());
            let mut ups = self.uploads.lock().unwrap();
            let up = match ups.entry(device) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let ctx = cudarc::driver::CudaContext::new(device)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                    e.insert(HostUploads::new(ctx).map_err(rt)?)
                }
            };
            let shape = [b, k].into_iter().chain(self.row.iter().copied()).collect();
            let vt = up.upload(&v, shape, dtype).map_err(rt)?;
            let pt = up.upload(&pad, vec![b, k], DType::Bool).map_err(rt)?;
            Ok((GpuTensor::from(vt), GpuTensor::from(pt)))
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OffsetsExec>()
}
