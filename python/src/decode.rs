//! Decoders on the CPU (`forebay.Decoder`): the registry of this build and the decode lane.
//!
//! The registry is the explicit list below: the engine's built-in decoders and those of the extension crates this
//! build links. A decoder added to forebay's build is one more entry.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use std::sync::{Arc, Mutex};

use forebay_runtime::decode::{DeviceOutput, ItemRunner, Registered, ValuePool};
use forebay_runtime::device::{BatchTensor, LaneGpu};
use forebay_source::Stop;
use forebay_source::decoder::{Codec, Kind, Shape, Spec, Value, Values};

use crate::engine::{LaneTensor, Unattached, err, kwarg, open_lane, row_config};

// --8<-- [start:registry]
/// Every decoder of this build, by name.
const REGISTRY: &[&dyn Registered] = &[
    &forebay_tensor::npy::NPY,
    &forebay_image::decode::CHAT_IMAGES,
    &forebay_pointcloud::REGISTRATION,
];
// --8<-- [end:registry]

/// forebay's own decoders: engines of sources that are not a build's listed decoders (`raw_bytes`).
const BUILTIN: &[&dyn Registered] = &[&forebay_runtime::decode::RAW_BYTES];

/// The registration named `name`, or a ValueError that lists the names there are.
fn registered(name: &str) -> PyResult<&'static dyn Registered> {
    forebay_runtime::decode::find(REGISTRY, name).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The registration a decode lane runs: a build's decoder, or one of forebay's own.
fn lane_registration(name: &str) -> PyResult<&'static dyn Registered> {
    match BUILTIN.iter().find(|r| r.name() == name) {
        Some(r) => Ok(*r),
        None => registered(name),
    }
}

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
    REGISTRY.iter().map(|r| (r.name(), r.about())).collect()
}

/// (name, dtype, ragged, dims (fixed) or row shape (ragged), nullable) of each output.
type OutputT = (String, &'static str, bool, Vec<usize>, bool);

/// (codec, dtype, shape) of a column's kind, as `forebay.kinds.Kind` gives it (a ragged axis: None).
type KindT = (String, Option<String>, Option<Vec<Option<usize>>>);

/// The outputs decoder `name` declares for `column`, `options` and the column's kind (`kind`; the decode lane
/// takes it from the dataset's manifest).
#[pyfunction]
#[pyo3(signature = (name, column, options=None, kind=None))]
fn decoder_outputs(
    name: &str,
    column: &str,
    options: Option<&Bound<'_, PyDict>>,
    kind: Option<KindT>,
) -> PyResult<Vec<OutputT>> {
    let kind = kind
        .map(|(codec, dtype, shape)| {
            let codec = Codec::parse(&codec)
                .ok_or_else(|| PyValueError::new_err(format!("codec {codec:?}: unknown")))?;
            Kind::new(column, codec, dtype, shape).map_err(PyValueError::new_err)
        })
        .transpose()?;
    let outputs = registered(name)?
        .outputs(&spec(column, options)?.with_kind(kind))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(outputs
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
    /// Where the values go back when the column is freed (a decode lane's output buffers).
    pub(crate) pool: Option<Arc<ValuePool>>,
}

impl Column {
    pub(crate) fn new(values: Values) -> Self {
        Column { values, pool: None }
    }
}

impl Drop for Column {
    fn drop(&mut self) {
        if let Some(p) = self.pool.take() {
            p.give(std::mem::replace(&mut self.values, Values::U8(Vec::new())));
        }
    }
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

/// A lane's GPU from its `device` argument (a CUDA ordinal; None: the CPU) and `pinned_bytes` (the pinned staging it
/// decodes into; None: sized from the steps the lane holds).
pub(crate) fn lane_gpu(kw: Option<&Bound<'_, PyDict>>) -> PyResult<Option<LaneGpu>> {
    let Some(d) = kwarg(kw, "device", None::<usize>)? else {
        return Ok(None);
    };
    let cap = kwarg(kw, "pinned_bytes", None::<usize>)?;
    LaneGpu::new(d, cap).map(Some).map_err(err)
}

/// A decode lane's engine.
pub(crate) struct Lane {
    pub(crate) run: Box<dyn ItemRunner>,
}

/// A step's outputs: host values (a CPU lane) or device tensors.
enum Outputs {
    Host(Vec<forebay_source::decoder::Column>, Arc<ValuePool>),
    Device(Vec<DeviceOutput>),
}

/// A decode lane: a decoder of this build on forebay's plan, reads and threads (its engine,
/// [`forebay_runtime::decode::ItemEngine`], compiled for the decoder's type). On a GPU it decodes into pinned staging
/// and uploads each step's outputs.
#[pyclass(module = "forebay._forebay")]
pub struct DecodeLane {
    /// None once closed: `close` frees the engine at once, not when the object is collected.
    pub(crate) lane: Unattached<Arc<Mutex<Option<Lane>>>>,
    /// The engine's stop handle, outside its lock: `close` signals it before it waits for the lock.
    stop: Stop,
    /// Each output: (name, ragged, dims or row shape, nullable).
    outputs: Vec<(String, bool, Vec<usize>, bool)>,
}

impl DecodeLane {
    /// A decoded step as `next` returns it: (step, rows, positions, epochs, draws, failures, outputs, valid).
    pub(crate) fn step_tuple<'py>(
        &self,
        py: Python<'py>,
        mut s: forebay_runtime::decode::DecodedStep,
        pool: Arc<ValuePool>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let outs = if s.device.is_empty() {
            Outputs::Host(std::mem::take(&mut s.decoded.columns), pool)
        } else {
            Outputs::Device(std::mem::take(&mut s.device))
        };
        let n = s.rows.len();
        let list = PyList::empty(py);
        let gpu = |t| LaneTensor::from(BatchTensor::Cuda(t));
        match outs {
            Outputs::Device(outs) => {
                for ((name, ..), o) in self.outputs.iter().zip(outs) {
                    let shape = o.values.shape.clone();
                    list.append((
                        name.as_str(),
                        gpu(o.values),
                        shape,
                        o.ragged.map(|(a, b)| (gpu(a), gpu(b))),
                        o.nulls.map(gpu),
                    ))?;
                }
            }
            Outputs::Host(cols, pool) => {
                for ((name, ragged, dims, nullable), c) in self.outputs.iter().zip(cols) {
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
                            Column::new(Values::I64(c.offsets())),
                            Column::new(Values::I64(lens)),
                        )
                    });
                    let nulls = (*nullable).then(|| Column::new(Values::Bool(c.nulls)));
                    list.append((
                        name.as_str(),
                        Bound::new(
                            py,
                            Column {
                                values: c.values,
                                pool: Some(pool.clone()),
                            },
                        )?,
                        shape,
                        offsets
                            .map(|(o, l)| -> PyResult<_> {
                                Ok((Bound::new(py, o)?, Bound::new(py, l)?))
                            })
                            .transpose()?,
                        nulls.map(|m| Bound::new(py, m)).transpose()?,
                    ))?;
                }
            }
        }
        (
            s.step,
            s.rows,
            s.positions,
            s.epochs,
            s.draws.into_iter().map(|d| d as i64).collect::<Vec<i64>>(),
            s.failures,
            list,
            s.valid,
            s.zeroed,
        )
            .into_pyobject(py)
    }
}

#[pymethods]
impl DecodeLane {
    /// `device` (kw): the CUDA ordinal the outputs are uploaded to (None: host outputs); `pinned_bytes` (kw): the
    /// pinned staging the outputs are decoded into on a GPU (None: sized from the steps the lane holds);
    /// `report_failures` (kw): keep each failed example's slot, zeroed, and report it to a join; `feed` (kw): the
    /// join's `JoinFeed` the lane takes its groups from (a lane that reports its failures).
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
        let reg = lane_registration(name)?;
        let spec = spec(column, options)?;
        let gpu = lane_gpu(kw)?;
        let report = kwarg(kw, "report_failures", false)?;
        let feed = kwarg(kw, "feed", None::<Py<crate::join::JoinFeed>>)?;
        let shared = crate::join::shared(feed.as_ref().map(|f| f.bind(py)), report)?;
        let mut rows = row_config(uri, batch, vec![column.to_string()], kw)?;
        // (a later lane of a join reads the window plan its first lane built)
        if let (Some(j), Some(w)) = (shared, rows.plan_window.as_mut())
            && let Some(p) = j.window()
        {
            w.plan = Some(p);
        }
        let cfg = forebay_runtime::decode::ItemConfig {
            rows,
            start_step: kwarg(kw, "start_step", 0u64)?,
            threads: kwarg(kw, "threads", 8usize)?,
            lookahead: kwarg(kw, "lookahead", 4usize)?,
            steps_in_flight: kwarg(kw, "steps_in_flight", 2usize)?,
            failures: forebay_source::example::Policy::parse(
                &kwarg(kw, "on_failure", "replace".to_string())?,
                report,
            )
            .map_err(err)?,
            failure_log: crate::failures::log_kw(kw)?,
            gpu,
            // (the plan's spans: (seconds, each row's duration))
            spans: kwarg::<Option<(f64, Vec<f64>)>>(kw, "spans", None)?.map(|(seconds, d)| {
                forebay_runtime::decode::Spans {
                    seconds,
                    durations: Arc::new(d),
                }
            }),
        };
        let join = shared.map(|j| j as &dyn forebay_runtime::decode::Joining);
        let run = py.detach(|| reg.start(&spec, cfg, join)).map_err(err)?;
        let outputs = run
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
        Ok(DecodeLane {
            stop: run.stop_handle(),
            lane: Unattached::new(Arc::new(Mutex::new(Some(Lane { run })))),
            outputs,
        })
    }

    /// The next step: (step, rows, positions, epochs, draws, failures, outputs, valid: the real examples, a prefix of
    /// the slots; a lane in a join keeps a partial epoch's padding slots after them; the slots delivered zeroed).
    /// Each output is (key, values, shape); a ragged output adds its offsets (B + 1) and lengths (B) as int64, and a
    /// nullable one its null mask (bool), under the keys the caller gives them. Values are Columns on the CPU and device tensors on a GPU.
    fn next<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        // (a GPU lane's decode thread uploaded the step ahead: it arrives as device tensors with their ready event)
        let (s, pool) = open_lane(py, &self.lane, "decode", |l| {
            Ok::<_, forebay_runtime::Error>((l.run.next_step()?, l.run.buffers()))
        })?
        .map_err(crate::failures::engine_err)?;
        self.step_tuple(py, s, pool)
    }

    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "decode", |l| {
            l.run.source().scheduler().stats().to_string()
        })
    }

    /// Signal the lane to stop, without waiting for it: a pending `next` returns with an error.
    fn stop(&self) {
        self.stop.stop();
    }

    /// Stop the lane, join its threads and free it (reads and buffers), with the GIL released; later calls raise.
    /// Signals the lane before it waits for the lock, so a pending `next` returns. A second call does nothing.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stop.stop();
        py.detach(|| {
            let Some(mut l) = self.lane.lock().unwrap().take() else {
                return Ok(());
            };
            let r = l.run.finish();
            drop(l);
            r
        })
        .map_err(err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decoders, m)?)?;
    m.add_function(wrap_pyfunction!(decoder_outputs, m)?)?;
    m.add_class::<Column>()?;
    m.add_class::<DecodeLane>()?;
    Ok(())
}
