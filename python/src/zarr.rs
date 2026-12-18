//! Windows over a chunked array (`Pipeline.windows`): the lane that reads and cuts them.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use forebay_runtime::device::BatchTensor;
use forebay_source::decoder::Values;
use forebay_zarr::zarr::{ArraySpec, Codec, KeyEncoding, WindowSpec, ZarrConfig};

use crate::decode::{Column, lane_gpu};
use crate::engine::{LaneTensor, err, kwarg, row_config};

/// A window lane over the array an index of `forebay.index.zarr` describes. On a GPU it cuts the windows into pinned
/// staging and uploads each step's.
#[pyclass(module = "forebay._forebay")]
pub struct WindowLane {
    /// None once closed: `close` frees the lane at once, not when the object is collected.
    lane: crate::engine::Shared<forebay_zarr::zarr::ZarrLane>,
}

#[pymethods]
impl WindowLane {
    /// `device` (kw): the CUDA ordinal the windows are uploaded to (None: host windows); `pinned_bytes` (kw): the
    /// pinned staging the windows are cut into on a GPU (None: sized from the steps the lane holds).
    /// `array`: (shape, chunks, item bytes, big endian, codecs ("zstd" / "blosc", as written), fill value (one
    /// element, little-endian), array directory, key encoding ("default" / "v2"), key separator, each chunk's stored
    /// bytes in C order (int64, -1: not stored)); `window`: (size, start, stride, counts) per dimension.
    #[new]
    #[pyo3(signature = (uri, batch, array, window, **kw))]
    #[allow(clippy::type_complexity)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        array: (
            Vec<u64>,
            Vec<u64>,
            usize,
            bool,
            Vec<String>,
            Vec<u8>,
            String,
            String,
            String,
            Vec<i64>,
        ),
        window: (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>),
        kw: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (shape, chunks, item, big_endian, codecs, fill, root, keys, sep, lens) = array;
        let codecs = codecs
            .iter()
            .map(|c| match c.as_str() {
                "zstd" => Ok(Codec::Zstd),
                "blosc" => Ok(Codec::Blosc),
                c => Err(PyValueError::new_err(format!("zarr: codec {c:?}"))),
            })
            .collect::<PyResult<Vec<_>>>()?;
        let sep = sep
            .chars()
            .next()
            .ok_or_else(|| PyValueError::new_err("zarr: an empty key separator"))?;
        let keys = match keys.as_str() {
            "default" => KeyEncoding::Default(sep),
            "v2" => KeyEncoding::V2(sep),
            k => return Err(PyValueError::new_err(format!("zarr: key encoding {k:?}"))),
        };
        let (size, start, stride, counts) = window;
        let mut rows = row_config(uri, batch, vec![], kw)?;
        rows.read_blobs = true;
        let cfg = ZarrConfig {
            rows,
            array: ArraySpec {
                shape,
                chunks,
                item,
                big_endian,
                codecs,
                fill,
                root,
                keys,
                lens: lens.into_iter().map(|n| u64::try_from(n).ok()).collect(),
            },
            window: WindowSpec {
                size,
                start,
                stride,
                counts,
            },
            start_step: kwarg(kw, "start_step", 0u64)?,
            threads: kwarg(kw, "threads", 8usize)?,
            lookahead: kwarg(kw, "lookahead", 4usize)?,
            steps_in_flight: kwarg(kw, "steps_in_flight", 2usize)?,
            pool_bytes: kwarg(kw, "pool_mb", 0u64)? << 20,
            failures: forebay_source::example::Policy::parse(
                &kwarg(kw, "failed_step", "raise".to_string())?,
                false,
            )
            .map_err(err)?,
            gpu: lane_gpu(kw)?,
        };
        let lane = py
            .detach(|| forebay_zarr::zarr::ZarrLane::new(cfg))
            .map_err(err)?;
        Ok(WindowLane {
            lane: crate::engine::Shared::new(lane, "window"),
        })
    }

    /// The next step: (step, rows, positions, epochs, draws, failures, windows). `windows` holds the step's windows,
    /// C order, little-endian: a Column of bytes on the CPU, a uint8 device tensor on a GPU.
    fn next<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let lane = self.lane.get()?;
        // (a GPU lane's cutting thread uploaded the step ahead: its windows arrive as a device tensor)
        let mut s = py.detach(|| lane.next()).map_err(err)?;
        let windows = match s.device.take() {
            Some(t) => LaneTensor::from(BatchTensor::Cuda(t))
                .into_pyobject(py)?
                .into_any(),
            None => Bound::new(
                py,
                Column::new(std::mem::replace(&mut s.data, Values::U8(vec![]))),
            )?
            .into_any(),
        };
        (
            s.step,
            s.rows,
            s.positions,
            s.epochs,
            s.draws.into_iter().map(|d| d as i64).collect::<Vec<i64>>(),
            s.failures,
            windows,
        )
            .into_pyobject(py)
    }

    /// What was read and decoded against what the windows needed (see the lane's documentation).
    fn counters(&self) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        Ok(self.lane.get()?.counters().into_iter().collect())
    }

    fn io_stats(&self) -> PyResult<String> {
        Ok(self.lane.get()?.source().scheduler().stats().to_string())
    }

    /// Nothing to signal: the lane has no stop handle.
    fn stop(&self) {}

    /// Free the lane (its threads, reads and buffers) with the GIL released; later calls raise. A second call does
    /// nothing.
    fn close(&self, py: Python<'_>) {
        self.lane.close(py);
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<WindowLane>()?;
    Ok(())
}
