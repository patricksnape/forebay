//! Decoders on the CPU (`forebay.Decoder`): the registry of this build and the decode lane.
//!
//! The registry is the explicit list below: the engine's built-in decoders and those of the extension crates this
//! build links. A decoder added to forebay's build is one more entry.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use forebay_source::decoder::{Registration, Shape, Spec, Value, Values};

use crate::engine::{err, kwarg, row_config};

// --8<-- [start:registry]
/// Every decoder of this build, by name.
const REGISTRY: &[Registration] = &[
    forebay_engine::decode::NPY,
    forebay_engine::decode::IMAGE_TILES,
    forebay_pointcloud::REGISTRATION,
];
// --8<-- [end:registry]

/// A decoder spec from its column and Python options (bool, int, float, str, or a list of ints).
fn spec(column: &str, options: Option<&Bound<'_, PyDict>>) -> PyResult<Spec> {
    let mut s = Spec::new(column);
    if let Some(o) = options {
        for (k, v) in o.iter() {
            let key: String = k.extract()?;
            let val = if let Ok(b) = v.cast::<pyo3::types::PyBool>() {
                Value::Bool(b.is_true())
            } else if let Ok(i) = v.extract::<i64>() {
                Value::Int(i)
            } else if let Ok(f) = v.extract::<f64>() {
                Value::Float(f)
            } else if let Ok(t) = v.extract::<String>() {
                Value::Str(t)
            } else if let Ok(l) = v.extract::<Vec<i64>>() {
                Value::Ints(l)
            } else {
                return Err(PyValueError::new_err(format!(
                    "decoder option {key:?}: {} is not a bool, int, float, str or list of ints",
                    v.repr()?
                )));
            };
            s.options.insert(key, val);
        }
    }
    Ok(s)
}

/// The decoders of this build: (name, description) each.
#[pyfunction]
fn decoders() -> Vec<(&'static str, &'static str)> {
    REGISTRY.iter().map(|r| (r.name, r.about)).collect()
}

/// (name, dtype, ragged, dims (fixed) or row shape (ragged), nullable) of each output.
type OutputT = (String, &'static str, bool, Vec<usize>, bool);

/// The outputs decoder `name` declares for `column` and `options`.
#[pyfunction]
#[pyo3(signature = (name, column, options=None))]
fn decoder_outputs(
    name: &str,
    column: &str,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<OutputT>> {
    let dec = forebay_runtime::decode::open(REGISTRY, name, &spec(column, options)?)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(dec
        .outputs()
        .iter()
        .map(|o| {
            let (ragged, dims) = match &o.shape {
                Shape::Fixed(d) => (false, d.clone()),
                Shape::Ragged(r) => (true, r.clone()),
            };
            (o.name.clone(), o.dtype.name(), ragged, dims, o.nullable)
        })
        .collect())
}

/// One output's values for a batch (a buffer: `numpy.frombuffer(column, dtype)` views them without a copy).
#[pyclass(module = "forebay._forebay")]
pub struct Column {
    pub(crate) values: Values,
}

#[pymethods]
impl Column {
    unsafe fn __getbuffer__(
        mut slf: PyRefMut<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        let bytes = slf.values.len() * slf.values.dtype().size();
        let ptr = slf.values.as_mut_ptr();
        let owner = slf.as_ptr();
        // SAFETY: `view` is the caller's Py_buffer; the values never move or reallocate while the Column (whose
        // reference PyBuffer_FillInfo takes) lives, and the Column's own code never touches them after this.
        let r = unsafe {
            pyo3::ffi::PyBuffer_FillInfo(
                view,
                owner,
                ptr as *mut std::ffi::c_void,
                bytes as pyo3::ffi::Py_ssize_t,
                0,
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
        self.values.len()
    }

    /// The values' dtype (a NumPy name).
    #[getter]
    fn dtype(&self) -> &'static str {
        self.values.dtype().name()
    }
}

/// A decode lane: a decoder of this build on forebay's plan, reads and threads.
#[pyclass(module = "forebay._forebay")]
pub struct DecodeLane {
    /// None once closed: `close` frees the lane at once, not when the object is collected.
    lane: crate::engine::Shared<forebay_runtime::decode::DecodeLane>,
    /// Each output: (name, ragged, dims or row shape, nullable).
    outputs: Vec<(String, bool, Vec<usize>, bool)>,
}

#[pymethods]
impl DecodeLane {
    #[new]
    #[pyo3(signature = (name, column, uri, batch, options=None, **kw))]
    fn new(
        py: Python<'_>,
        name: &str,
        column: &str,
        uri: &str,
        batch: usize,
        options: Option<&Bound<'_, PyDict>>,
        kw: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let dec = forebay_runtime::decode::open(REGISTRY, name, &spec(column, options)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let outputs = dec
            .outputs()
            .iter()
            .map(|o| {
                let (ragged, d) = match &o.shape {
                    Shape::Fixed(d) => (false, d.clone()),
                    Shape::Ragged(r) => (true, r.clone()),
                };
                (o.name.clone(), ragged, d, o.nullable)
            })
            .collect();
        let cfg = forebay_runtime::decode::DecodeConfig {
            rows: row_config(uri, batch, vec![column.to_string()], kw)?,
            start_step: kwarg(kw, "start_step", 0u64)?,
            threads: kwarg(kw, "threads", 8usize)?,
            lookahead: kwarg(kw, "lookahead", 4usize)?,
            steps_in_flight: kwarg(kw, "steps_in_flight", 2usize)?,
            failures: forebay_source::example::Policy::parse(
                &kwarg(kw, "failed_step", "raise".to_string())?,
                false,
            )
            .map_err(err)?,
        };
        let lane = py
            .detach(|| forebay_runtime::decode::DecodeLane::new(dec, cfg))
            .map_err(err)?;
        Ok(DecodeLane {
            lane: crate::engine::Shared::new(lane, "decode"),
            outputs,
        })
    }

    /// The next step: (step, rows, positions, epochs, draws, failures, outputs). Each output is (key, Column,
    /// shape); a ragged output adds its offsets (B + 1) and lengths (B) as int64 Columns, and a nullable one its
    /// null mask (bool), under the keys the caller gives them.
    fn next<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let lane = self.lane.get()?;
        let s = py.detach(|| lane.next()).map_err(err)?;
        let n = s.rows.len();
        let outs = PyList::empty(py);
        for ((name, ragged, dims, nullable), c) in self.outputs.iter().zip(s.decoded.columns) {
            let lead = if *ragged {
                c.rows.iter().sum::<usize>()
            } else {
                n
            };
            let shape: Vec<i64> = std::iter::once(lead as i64)
                .chain(dims.iter().map(|&d| d as i64))
                .collect();
            let offsets = ragged.then(|| {
                let lens: Vec<i64> = c.rows.iter().map(|&r| r as i64).collect();
                (
                    Column {
                        values: Values::I64(c.offsets()),
                    },
                    Column {
                        values: Values::I64(lens),
                    },
                )
            });
            let nulls = (*nullable).then(|| Column {
                values: Values::Bool(c.nulls.clone()),
            });
            outs.append((
                name.as_str(),
                Bound::new(py, Column { values: c.values })?,
                shape,
                offsets
                    .map(|(o, l)| -> PyResult<_> { Ok((Bound::new(py, o)?, Bound::new(py, l)?)) })
                    .transpose()?,
                nulls.map(|m| Bound::new(py, m)).transpose()?,
            ))?;
        }
        (
            s.step,
            s.rows,
            s.positions,
            s.epochs,
            s.draws.into_iter().map(|d| d as i64).collect::<Vec<i64>>(),
            s.failures,
            outs,
        )
            .into_pyobject(py)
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
    m.add_function(wrap_pyfunction!(decoders, m)?)?;
    m.add_function(wrap_pyfunction!(decoder_outputs, m)?)?;
    m.add_class::<Column>()?;
    m.add_class::<DecodeLane>()?;
    Ok(())
}
