//! The box engine (`Pipeline.patches`, `Pipeline.windows`): boxes and grid windows cut from chunked arrays, and
//! its planner.
use std::sync::{Arc, Mutex};

use forebay_boxes::engine::{BoxBatch, BoxLane as Engine, PreparedBoxes};
use forebay_boxes::model::{BoxConfig, BoxPlanner, StoreSpec, UnitSpec};
use forebay_boxes::store::Intensity;
use forebay_boxes::volumes::{Centres, VolumeOut};
use forebay_boxes::zarr::{ArraySpec, Codec, KeyEncoding, WindowSpec};
use forebay_runtime::Rank;
use forebay_source::example::Policy;
use forebay_source::{Engine as _, Start, Stop};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};

use crate::engine::{
    EpochOrders, FieldArgs, LaneTensor, Unattached, WindowPlan, close_lane, err, field_columns,
    footprint_dicts, i64_buffer, kwarg, manifest_dir, open_lane, parse_draws, parse_last,
    parse_shuffle, tuning_kw, window_spec,
};

/// A box engine's configuration from (uri, batch, store, unit, **kw): the plan, the knobs and the failure policy.
fn box_cfg(
    uri: &str,
    batch: usize,
    store: StoreSpec,
    unit: UnitSpec,
    kw: Option<&Bound<'_, PyDict>>,
    report_failures: bool,
) -> PyResult<BoxConfig> {
    let mut c = BoxConfig::new(uri, batch, store, unit);
    c.tuning = tuning_kw(kw)?;
    c.failures = Policy::parse(
        &kwarg(kw, "on_failure", "replace".to_string())?,
        report_failures,
    )
    .map_err(err)?;
    c.failure_log = crate::failures::log_kw(kw)?;
    c.seed = kwarg(kw, "seed", 0u64)?;
    c.start_step = kwarg(kw, "start_step", 0u64)?;
    c.rank = Rank {
        size: kwarg(kw, "dp_size", 1u64)?.max(1),
        rank: kwarg(kw, "dp_rank", 0u64)?,
    };
    c.shuffle = parse_shuffle(&kwarg(kw, "shuffle", "global".to_string())?, batch)?;
    c.threads = kwarg(kw, "threads", 6usize)?;
    c.lookahead = kwarg(kw, "lookahead", 4usize)?;
    // (device=None: the CPU; missing: CUDA device 0.)
    c.device = match kw.map(|d| d.get_item("device")).transpose()?.flatten() {
        Some(v) if v.is_none() => forebay_runtime::device::Device::Cpu,
        Some(v) => forebay_runtime::device::Device::Cuda(v.extract()?),
        None => forebay_runtime::device::Device::Cuda(0),
    };
    c.max_batches_out = kwarg(kw, "max_batches_out", 4usize)?;
    c.io_limit = kwarg(kw, "io_limit", 32usize)?;
    c.arena_bytes = kwarg(kw, "arena_mb", 512usize)? << 20;
    c.endpoint = kwarg(kw, "endpoint", None::<String>)?;
    c.region = kwarg(kw, "region", "us-east-1".to_string())?;
    c.manifest = kwarg(kw, "manifest", None::<String>)?.map(Into::into);
    c.weights = kwarg(kw, "weights", None::<Vec<f64>>)?;
    c.mixture =
        crate::engine::mixture_spec(kwarg(kw, "mixture", None::<crate::engine::MixtureT>)?)?;
    c.last = parse_last(&kwarg(kw, "last", String::from("wrap"))?)?;
    c.draws = parse_draws(&kwarg(kw, "draws", String::from("per-use"))?)?;
    c.order = kwarg(kw, "order", None::<Py<EpochOrders>>)?.map(|o| o.get().order());
    c.gpu_decompress = kwarg(kw, "gpu_decompress", false)?;
    c.nvcomp_lib = kwarg(kw, "nvcomp_lib", None::<String>)?.map(Into::into);
    c.decoded_pool_bytes = kwarg(kw, "decoded_pool_mb", 0usize)? << 20;
    c.plan_window = window_spec(
        kwarg(kw, "window_reuse", 0u32)?,
        kwarg(kw, "window_pool_mb", 256u64)?,
        kwarg(kw, "window_block_mb", 16u64)?,
        &kwarg(kw, "rule", "none".to_string())?,
        &kwarg(kw, "rule_policy", "carry".to_string())?,
        kwarg(kw, "groups", None::<Vec<u32>>)?,
    )?;
    // (a window plan sized by named columns, or the one a pipeline's lanes share)
    let columns = kwarg(kw, "window_columns", None::<Vec<String>>)?;
    let plan = kwarg(kw, "window_plan", None::<Py<WindowPlan>>)?;
    match c.plan_window.as_mut() {
        Some(w) => {
            if let Some(cols) = columns {
                let dir = manifest_dir(
                    &c.uri,
                    c.endpoint.as_deref(),
                    &c.region,
                    c.manifest.as_ref(),
                )
                .map_err(err)?;
                let bytes = forebay_runtime::window_io::column_bytes(&dir, &cols).map_err(err)?;
                w.unit_bytes = Some(std::sync::Arc::new(bytes));
            }
            if let Some(p) = plan {
                w.plan = Some(p.get().0.clone());
            }
        }
        None if columns.is_some() || plan.is_some() => {
            return Err(PyValueError::new_err(
                "window_columns and window_plan need a window plan (a StorageWindow or a rule)",
            ));
        }
        None => {}
    }
    Ok(c)
}

/// The store and unit of boxes drawn in a dataset's volumes, from `size` and `**kw` (`samples` scales the plan's
/// weights: that many boxes per volume per epoch).
fn volume_boxes(
    size: (u32, u32, u32),
    kw: Option<&Bound<'_, PyDict>>,
) -> PyResult<(StoreSpec, UnitSpec, u32)> {
    let intensity = kwarg(kw, "intensity", None::<(f64, f64, f64, f64, bool)>)?.map(
        |(a_min, a_max, b_min, b_max, clip)| Intensity {
            a_min,
            a_max,
            b_min,
            b_max,
            clip,
        },
    );
    Ok((
        StoreSpec::Volumes(VolumeOut {
            pad_value: kwarg(kw, "pad_value", 0.0)?,
            intensity,
        }),
        UnitSpec::Boxes {
            size: [size.0, size.1, size.2],
            centres: Centres {
                pos: kwarg(kw, "pos", 1.0)?,
                neg: kwarg(kw, "neg", 1.0)?,
                ratios: kwarg(kw, "ratios", None::<Vec<f64>>)?,
                uniform: kwarg(kw, "uniform", false)?,
            },
        },
        kwarg(kw, "samples", 1u32)?,
    ))
}

/// The configuration of boxes in a dataset's volumes: `samples` > 1 makes that many uses of each volume per epoch
/// (scaling the weights).
fn volume_cfg(
    uri: &str,
    batch: usize,
    size: (u32, u32, u32),
    kw: Option<&Bound<'_, PyDict>>,
    report_failures: bool,
) -> PyResult<BoxConfig> {
    let (store, unit, samples) = volume_boxes(size, kw)?;
    let mut c = box_cfg(uri, batch, store, unit, kw, report_failures)?;
    if samples > 1 {
        let s = samples as f64;
        if let Some(m) = c.mixture.as_mut() {
            m.uses.iter_mut().for_each(|u| *u *= s);
        }
        c.weights = Some(match c.weights.take() {
            Some(w) => w.iter().map(|x| x * s).collect(),
            None => {
                let rows = forebay_runtime::rows::open_manifest(
                    &manifest_dir(
                        &c.uri,
                        c.endpoint.as_deref(),
                        &c.region,
                        c.manifest.as_ref(),
                    )
                    .map_err(err)?,
                )
                .map_err(err)?
                .len();
                vec![s; rows as usize]
            }
        });
    }
    Ok(c)
}

/// The Zarr arguments of `BoxLane.grid`: (shape, chunks, item bytes, big endian, codecs (as written), fill value (one
/// element, little-endian), array directory, key encoding, key separator, each chunk's stored bytes in C order (-1:
/// not stored)).
type ArrayArg = (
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
);

/// A Zarr array's store from [`ArrayArg`].
fn zarr_spec(array: ArrayArg) -> PyResult<ArraySpec> {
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
    Ok(ArraySpec {
        shape,
        chunks,
        item,
        big_endian,
        codecs,
        fill,
        root,
        keys,
        lens: lens.into_iter().map(|n| u64::try_from(n).ok()).collect(),
    })
}

/// (step, [each array's tensor], (rows, positions, epochs, draws), (origins (B x axes), classes, centres (B x 3)),
/// failures, real items, (replaced (slot, source slot) pairs, slots delivered padded), [(field, tensor)]): the
/// per-item values as int64 buffers.
pub(crate) type NextBoxes<'py> = (
    u64,
    Vec<LaneTensor>,
    (
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
    ),
    (
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
    ),
    usize,
    u64,
    (Vec<(usize, usize)>, Vec<usize>),
    Vec<(String, LaneTensor)>,
);

/// A box batch as Python receives it ([`NextBoxes`]).
pub(crate) fn box_next(py: Python<'_>, b: BoxBatch) -> NextBoxes<'_> {
    (
        b.step,
        b.arrays.into_iter().map(LaneTensor::from).collect(),
        (
            i64_buffer(py, b.rows.iter().map(|&r| r as i64)),
            i64_buffer(py, b.positions.iter().map(|&p| p as i64)),
            i64_buffer(py, b.epochs.iter().map(|&e| e as i64)),
            i64_buffer(py, b.draws.iter().map(|&d| d as i64)),
        ),
        (
            i64_buffer(py, b.origins.iter().copied()),
            i64_buffer(py, b.classes.iter().map(|&c| c as i64)),
            i64_buffer(py, b.centres.iter().flatten().map(|&c| c as i64)),
        ),
        b.failures,
        b.valid,
        (b.replaced, b.zeroed),
        b.fields
            .into_iter()
            .map(|(n, t)| (n, LaneTensor::from(t)))
            .collect(),
    )
}

/// The box engine: each sample a box cut from a chunked array, boxes drawn in a dataset's volumes
/// (`BoxLane.boxes`) or the windows of a Zarr array's grid (`BoxLane.grid`). It delivers each array of the store
/// (a volume's image and label; a Zarr array's bytes) and the dataset fields of each box's row.
#[pyclass(module = "forebay._forebay")]
pub struct BoxLane {
    /// None once closed: `close` frees the engine at once, not when the object is collected.
    pub(crate) lane: Unattached<Arc<Mutex<Option<Engine>>>>,
    /// The engine's stop handle, outside its lock: `close` signals it before it waits for the lock.
    stop: Stop,
    #[pyo3(get)]
    len: u64,
}

impl BoxLane {
    /// Start the engine of `cfg`, on a join's shared feed when `feed` is given.
    fn start(
        py: Python<'_>,
        mut cfg: BoxConfig,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
    ) -> PyResult<Self> {
        if cfg.device != forebay_runtime::device::Device::Cpu {
            crate::cuda::require_driver()?;
        }
        let report = cfg.failures == Policy::Report;
        let shared = crate::join::shared(feed.as_ref(), report)?;
        // (a later lane of a join reads the window plan its first lane built)
        if let (Some(j), Some(w)) = (shared, cfg.plan_window.as_mut())
            && let Some(p) = j.window()
        {
            w.plan = Some(p);
        }
        let lane = py
            .detach(|| -> Result<Engine, String> {
                let prepared = PreparedBoxes::new(cfg).map_err(|e| e.to_string())?;
                match shared {
                    Some(j) => {
                        let tap = j
                            .tap(prepared.feed(), prepared.feed())
                            .map_err(|e| e.to_string())?;
                        prepared.start(tap).map_err(|e| e.to_string())
                    }
                    None => {
                        let feed = prepared.feed();
                        prepared.start(feed).map_err(|e| e.to_string())
                    }
                }
            })
            .map_err(err)?;
        Ok(BoxLane {
            stop: lane.stop_handle(),
            len: lane.len(),
            lane: Unattached::new(Arc::new(Mutex::new(Some(lane)))),
        })
    }
}

#[pymethods]
impl BoxLane {
    /// Boxes of `size` (D, H, W) drawn in each row's volume (`forebay.tools.ingest_volumes`): `samples`, `pos`,
    /// `neg`, `ratios`, `pad_value` and `intensity` (kw) say where and what; `fields`: the dataset fields to deliver;
    /// `feed`: a join's shared feed (with `report_failures`).
    #[staticmethod]
    #[pyo3(signature = (uri, batch, size, fields=None, report_failures=false, feed=None, **kw))]
    #[allow(clippy::too_many_arguments)]
    fn boxes(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        size: (u32, u32, u32),
        fields: Option<FieldArgs<'_>>,
        report_failures: bool,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
        kw: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut cfg = volume_cfg(uri, batch, size, kw, report_failures)?;
        cfg.fields = field_columns(fields.unwrap_or_default())?;
        Self::start(py, cfg, feed)
    }

    /// The windows of a Zarr array's grid, one per row (`forebay.index.zarr`): `array` as [`ArrayArg`], `window` as
    /// (size, start, stride, counts) per dimension; the other arguments as [`BoxLane::boxes`].
    #[staticmethod]
    #[pyo3(signature = (uri, batch, array, window, fields=None, report_failures=false, feed=None, **kw))]
    #[allow(clippy::too_many_arguments)]
    fn grid(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        array: ArrayArg,
        window: (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>),
        fields: Option<FieldArgs<'_>>,
        report_failures: bool,
        feed: Option<Bound<'_, crate::join::JoinFeed>>,
        kw: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (size, start, stride, counts) = window;
        let mut cfg = box_cfg(
            uri,
            batch,
            StoreSpec::Zarr(zarr_spec(array)?),
            UnitSpec::Grid(WindowSpec {
                size,
                start,
                stride,
                counts,
            }),
            kw,
            report_failures,
        )?;
        cfg.fields = field_columns(fields.unwrap_or_default())?;
        Self::start(py, cfg, feed)
    }

    /// Signal the engine to stop, without waiting for it: a pending `next` returns with an error.
    fn stop(&self) {
        self.stop.stop();
    }

    /// Stop the engine and join it; raise an error that arrived after the last batch. A second call does nothing.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stop.stop();
        close_lane(py, &self.lane)
    }

    fn io_stats(&self, py: Python<'_>) -> PyResult<String> {
        open_lane(py, &self.lane, "box", |l| {
            let s = l.scheduler().stats().to_string();
            match l.window_scheduler() {
                Some(w) => format!("{s}; window reads: {}", w.stats()),
                None => s,
            }
        })
    }

    fn step(&self, py: Python<'_>) -> PyResult<u64> {
        open_lane(py, &self.lane, "box", |l| l.step())
    }

    /// What was read, decoded and cut so far (named for the engine's samples: `patches` or `windows`).
    fn counters(&self, py: Python<'_>) -> PyResult<std::collections::HashMap<String, u64>> {
        Ok(open_lane(py, &self.lane, "box", |l| l.counters())?
            .into_iter()
            .collect())
    }

    /// The next step ([`NextBoxes`]).
    fn next<'py>(&self, py: Python<'py>) -> PyResult<NextBoxes<'py>> {
        let b = open_lane(py, &self.lane, "box", |l| l.next_batch())?
            .map_err(crate::failures::engine_err)?;
        Ok(box_next(py, b))
    }
}

/// (dtype, channels, (D, H, W), chunk, voxels per label value 1..K) of one volume.
type VolumeInfo = (String, u32, (u32, u32, u32), (u32, u32, u32), Vec<u64>);

/// What a box engine of volumes will read, without reading a chunk or a GPU (the arguments of `BoxLane.boxes`).
#[pyclass(module = "forebay._forebay")]
pub struct PatchPlanner {
    planner: BoxPlanner,
    #[pyo3(get)]
    len: u64,
    #[pyo3(get)]
    epoch_patches: u64,
}

#[pymethods]
impl PatchPlanner {
    /// The plan positions of dataset row `row` in `epochs`, as (epoch, position); None when the engine makes its
    /// batches its own way (the caller walks the plan instead).
    fn row_positions(&self, row: u64, epochs: Vec<u32>) -> Option<Vec<(u32, u64)>> {
        self.planner.row_positions(row, &epochs)
    }

    /// What the engine holds while it runs: one dict per allocation (`what`, `place`, `bytes`, `up_front`, `knob`),
    /// computed as the engine sizes them.
    fn footprint<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        footprint_dicts(py, self.planner.footprint())
    }

    /// First global step of epoch `e` (a step belongs to the epoch of its first item).
    fn epoch_first_step(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_first_step(e))
    }

    /// The samples epoch `e` delivers over every rank (its real items: a partial end's padding left out).
    fn epoch_samples(&self, py: Python<'_>, e: u32) -> u64 {
        py.detach(|| self.planner.epoch_samples(e))
    }

    /// This rank's real items in step `step` (its local batch, but in a `last='partial'` epoch's padded last step).
    fn valid(&self, py: Python<'_>, step: u64) -> u64 {
        py.detach(|| self.planner.valid(step))
    }

    /// The epoch of each stream position (a batch's `position` values).
    fn epochs_of(&self, py: Python<'_>, positions: Vec<u64>) -> Vec<u32> {
        py.detach(|| self.planner.epochs_of(&positions))
    }

    #[new]
    #[pyo3(signature = (uri, batch, size, **kw))]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        size: (u32, u32, u32),
        kw: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let cfg = volume_cfg(uri, batch, size, kw, false)?;
        let planner = py.detach(|| BoxPlanner::new(cfg)).map_err(err)?;
        Ok(PatchPlanner {
            len: planner.len(),
            epoch_patches: planner.epoch_boxes(),
            planner,
        })
    }

    /// The window plan the engine reads (None: a plan over the rows), for the lanes of a pipeline to share.
    #[getter]
    fn window_plan(&self) -> Option<WindowPlan> {
        self.planner.window_plan().cloned().map(WindowPlan)
    }

    /// (dtype, channels, (D, H, W), chunk, voxels per label value 1..K) of volume `row`.
    fn volume(&self, row: usize) -> PyResult<VolumeInfo> {
        let v = self
            .planner
            .volume(row)
            .ok_or_else(|| PyValueError::new_err("no such volume"))?;
        Ok((
            v.dtype.name().to_string(),
            v.channels,
            (v.dims[0], v.dims[1], v.dims[2]),
            (v.chunk[0], v.chunk[1], v.chunk[2]),
            v.classes.iter().map(|c| c.len() as u64).collect(),
        ))
    }

    /// (samples, steps) of steps [start, start + steps) as dicts of column lists.
    #[pyo3(signature = (steps, start=0))]
    fn tables<'py>(
        &self,
        py: Python<'py>,
        steps: u64,
        start: u64,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let (st, tt) = py.detach(|| self.planner.tables(start, steps));
        let a = PyDict::new(py);
        a.set_item("step", st.step)?;
        a.set_item("slot", st.slot)?;
        a.set_item("position", st.position)?;
        a.set_item("epoch", st.epoch)?;
        a.set_item("row", st.row)?;
        a.set_item("copy", st.copy)?;
        a.set_item("class", st.class)?;
        a.set_item("centre", st.centre)?;
        a.set_item("start", st.start)?;
        a.set_item("chunks", st.chunks)?;
        a.set_item("bytes", st.bytes)?;
        let b = PyDict::new(py);
        b.set_item("step", tt.step)?;
        b.set_item("samples", tt.samples)?;
        b.set_item("bytes", tt.bytes)?;
        b.set_item("gets", tt.gets)?;
        b.set_item("fetched", tt.fetched)?;
        b.set_item("chunks", tt.chunks)?;
        b.set_item("pool_hits", tt.pool_hits)?;
        Ok((a, b))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BoxLane>()?;
    m.add_class::<PatchPlanner>()?;
    Ok(())
}
