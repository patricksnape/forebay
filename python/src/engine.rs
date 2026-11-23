//! Lanes: device batches for training loops (images, video, tensors), exported via DLPack.
use forebay_engine::{
    AudioOut, DType, DeviceTensor, ImageConfig, ImageLane as Lane, Rank, Resize, Source, Spacing,
    TensorConfig, TensorLane as TLane, TensorSpec, VideoConfig, VideoLane as VLane,
};
use forebay_plan::Shuffle;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use std::sync::Mutex;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// A GPU tensor owned by forebay until exported (once) through DLPack. Exporting makes the
/// consumer's stream wait on the tensor's ready event: no host synchronisation.
#[pyclass(module = "forebay._forebay")]
pub struct GpuTensor {
    inner: Mutex<Option<DeviceTensor>>,
    #[pyo3(get)]
    shape: Vec<i64>,
    device: i32,
}

#[pymethods]
impl GpuTensor {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (2, self.device)
    }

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
                "forebay tensors are exported without copying",
            ));
        }
        let t = self
            .inner
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("tensor already exported"))?;
        // 1 = legacy default stream, 2 = per-thread default stream (CUDA array interface rules).
        let consumer = stream.filter(|&s| s != -1).map(|s| match s {
            1 => std::ptr::null_mut(),
            2 => 0x2 as cudarc::driver::sys::CUstream,
            p => p as cudarc::driver::sys::CUstream,
        });
        let mt = t.into_dlpack(consumer).map_err(err)?;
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
                .cast::<forebay_cuda::dlpack::DLManagedTensor>();
            if let Some(d) = (*mt).deleter {
                d(mt);
            }
        }
    }
}

fn parse_shuffle(s: &str, batch: usize) -> PyResult<Shuffle> {
    match s.split_once(':') {
        None if s == "global" => Ok(Shuffle::GLOBAL),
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
            "shuffle: 'global', 'runs:K' or 'block:B[,W]'",
        )),
    }
}

/// (step, images, labels, positions, failures).
type NextBatch = (u64, GpuTensor, Vec<i64>, Vec<u64>, usize);

/// Image training lane (RandomResizedCrop + flip -> uint8 [B, 3, H, W] on the GPU).
#[pyclass(module = "forebay._forebay")]
pub struct ImageLane {
    lane: Mutex<Lane>,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl ImageLane {
    #[new]
    #[pyo3(signature = (source, batch, size=(224, 224), seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global",
        scale=(0.08, 1.0), ratio=(0.75, 4.0 / 3.0), flip=true, dct_scaling=true, threads=6,
        lookahead=4, device=0, max_batches_out=4, io_limit=16, endpoint=None, region="us-east-1",
        kind="lance", resize="gpu"))]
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
        device: usize,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        kind: &str,
        resize: &str,
    ) -> PyResult<Self> {
        let src = match (kind, source.strip_prefix("s3://")) {
            ("lance", _) => Source::Lance {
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
            _ => return Err(PyValueError::new_err("kind: 'lance' or 'pack'")),
        };
        let shuffle = parse_shuffle(shuffle, batch)?;
        let mut cfg = ImageConfig::new(src, batch);
        cfg.size = size;
        cfg.seed = seed;
        cfg.start_step = start_step;
        cfg.rank = Rank {
            size: dp_size.max(1),
            rank: dp_rank,
        };
        cfg.coalesce_gap = if shuffle.block > 1 { 4096 } else { 0 };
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
        cfg.device = device;
        cfg.max_batches_out = max_batches_out;
        cfg.io_limit = io_limit;
        let lane = py.detach(|| Lane::new(cfg)).map_err(err)?;
        let len = lane.len();
        Ok(ImageLane {
            lane: Mutex::new(lane),
            len,
        })
    }

    /// The step the next batch will be.
    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self) -> String {
        self.lane.lock().unwrap().scheduler().stats().to_string()
    }

    fn step(&self) -> u64 {
        self.lane.lock().unwrap().step()
    }

    /// Next batch: (step, images GpuTensor, labels list, positions list, failures). The GIL is
    /// released while waiting.
    fn next(&self, py: Python<'_>) -> PyResult<NextBatch> {
        let b = py
            .detach(|| self.lane.lock().unwrap().next_batch())
            .map_err(err)?;
        let shape = b.images.shape.clone();
        let device = b.images.device;
        Ok((
            b.step,
            GpuTensor {
                inner: Mutex::new(Some(b.images)),
                shape,
                device,
            },
            b.labels,
            b.positions,
            b.failures,
        ))
    }
}

/// (step, frames, audio, labels, rows, positions, starts, meta).
type NextClips = (
    u64,
    GpuTensor,
    Option<GpuTensor>,
    Vec<i64>,
    Vec<u64>,
    Vec<u64>,
    Vec<f64>,
    ClipMeta,
);

/// (decode failures, items skipped, (slot, source slot) replacements, end position).
type ClipMeta = (usize, usize, Vec<(usize, usize)>, u64);

/// Video training lane (T-frame clips -> uint8 [B, T, 3, H, W] on the GPU, NVDEC).
#[pyclass(module = "forebay._forebay")]
pub struct VideoLane {
    lane: Mutex<VLane>,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl VideoLane {
    #[new]
    #[pyo3(signature = (uri, batch, frames, stride=None, fps=None, size=(224, 224), seed=0, start_step=0, dp_size=1, dp_rank=0,
        shuffle="global", sessions=1, lookahead=32, device=0, max_batches_out=3, io_limit=16,
        arena_mb=256, endpoint=None, region="us-east-1", manifest=None, audio_rate=None, audio_channels=1, audio_seconds=None, start_position=None))]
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
        device: usize,
        max_batches_out: usize,
        io_limit: usize,
        arena_mb: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
        audio_rate: Option<u32>,
        audio_channels: u32,
        audio_seconds: Option<f64>,
        start_position: Option<u64>,
    ) -> PyResult<Self> {
        let mut cfg = VideoConfig::new(uri, batch, frames);
        cfg.start_position = start_position;
        cfg.audio = audio_rate.map(|rate| AudioOut {
            rate,
            channels: audio_channels,
            seconds: audio_seconds,
        });
        cfg.spacing = match (stride, fps) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("give stride or fps, not both"));
            }
            (_, Some(f)) => Spacing::Fps(f),
            (s, None) => Spacing::Stride(s.unwrap_or(1)),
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
        cfg.device = device;
        cfg.max_batches_out = max_batches_out;
        cfg.io_limit = io_limit;
        cfg.arena_bytes = arena_mb << 20;
        cfg.endpoint = endpoint;
        cfg.region = region.into();
        cfg.manifest = manifest.map(Into::into);
        let lane = py.detach(|| VLane::new(cfg)).map_err(err)?;
        let len = lane.len();
        Ok(VideoLane {
            lane: Mutex::new(lane),
            len,
        })
    }

    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self) -> String {
        self.lane.lock().unwrap().scheduler().stats().to_string()
    }

    fn step(&self) -> u64 {
        self.lane.lock().unwrap().step()
    }

    /// Next batch: (step, frames GpuTensor, labels, rows, positions, clip starts, failures).
    fn next(&self, py: Python<'_>) -> PyResult<NextClips> {
        let b = py
            .detach(|| self.lane.lock().unwrap().next_batch())
            .map_err(err)?;
        let shape = b.frames.shape.clone();
        let device = b.frames.device;
        let audio = b.audio.map(|a| {
            let shape = a.shape.clone();
            GpuTensor {
                inner: Mutex::new(Some(a)),
                shape,
                device,
            }
        });
        Ok((
            b.step,
            GpuTensor {
                inner: Mutex::new(Some(b.frames)),
                shape,
                device,
            },
            audio,
            b.labels,
            b.rows,
            b.positions,
            b.starts,
            (b.failures, b.skipped, b.replaced, b.end_position),
        ))
    }
}

fn parse_dtype(s: &str) -> PyResult<DType> {
    Ok(match s {
        "uint8" => DType::U8,
        "int64" => DType::I64,
        "float32" => DType::F32,
        "bfloat16" => DType::BF16,
        _ => {
            return Err(PyValueError::new_err(format!(
                "dtype {s}: uint8, int64, float32 or bfloat16"
            )));
        }
    })
}

/// (step, [(name, tensor)], rows, positions, failures).
type NextTensors = (u64, Vec<(String, GpuTensor)>, Vec<u64>, Vec<u64>, usize);

/// Precomputed-tensor lane: Lance blob columns of raw tensors -> device batches, streamed in chunks.
#[pyclass(module = "forebay._forebay")]
pub struct TensorLane {
    lane: Mutex<TLane>,
    #[pyo3(get)]
    len: u64,
}

#[pymethods]
impl TensorLane {
    #[new]
    #[pyo3(signature = (uri, batch, tensors, seed=0, start_step=0, dp_size=1, dp_rank=0, shuffle="global", items_in_flight=4,
        chunk_mb=1, window=4, arena_mb=256, device=0, max_batches_out=3, io_limit=32, endpoint=None,
        region="us-east-1", manifest=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        uri: &str,
        batch: usize,
        tensors: Vec<(String, String, Vec<i64>)>,
        seed: u64,
        start_step: u64,
        dp_size: u64,
        dp_rank: u64,
        shuffle: &str,
        items_in_flight: usize,
        chunk_mb: usize,
        window: usize,
        arena_mb: usize,
        device: usize,
        max_batches_out: usize,
        io_limit: usize,
        endpoint: Option<String>,
        region: &str,
        manifest: Option<String>,
    ) -> PyResult<Self> {
        let specs = tensors
            .into_iter()
            .map(|(name, dt, shape)| {
                Ok(TensorSpec {
                    name,
                    dtype: parse_dtype(&dt)?,
                    shape,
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
        cfg.device = device;
        cfg.max_batches_out = max_batches_out;
        cfg.io_limit = io_limit;
        cfg.endpoint = endpoint;
        cfg.region = region.into();
        cfg.manifest = manifest.map(Into::into);
        let lane = py.detach(|| TLane::new(cfg)).map_err(err)?;
        let len = lane.len();
        Ok(TensorLane {
            lane: Mutex::new(lane),
            len,
        })
    }

    /// IO scheduler summary (requests, bytes, latency, limit, retries, hedges, coalescing).
    fn io_stats(&self) -> String {
        self.lane.lock().unwrap().scheduler().stats().to_string()
    }

    fn step(&self) -> u64 {
        self.lane.lock().unwrap().step()
    }

    fn next(&self, py: Python<'_>) -> PyResult<NextTensors> {
        let b = py
            .detach(|| self.lane.lock().unwrap().next_batch())
            .map_err(err)?;
        let ts = b
            .tensors
            .into_iter()
            .map(|(n, t)| {
                let (shape, device) = (t.shape.clone(), t.device);
                (
                    n,
                    GpuTensor {
                        inner: Mutex::new(Some(t)),
                        shape,
                        device,
                    },
                )
            })
            .collect();
        Ok((b.step, ts, b.rows, b.positions, b.failures))
    }
}

/// Pack an ImageFolder tree into `out` (images.pack + images.idx); returns the image count.
#[pyfunction]
#[pyo3(signature = (root, out, shuffle_seed=Some(0)))]
fn build_pack(py: Python<'_>, root: &str, out: &str, shuffle_seed: Option<u64>) -> PyResult<usize> {
    py.detach(|| forebay_engine::pack::build(root.as_ref(), out.as_ref(), shuffle_seed))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GpuTensor>()?;
    m.add_class::<ImageLane>()?;
    m.add_class::<VideoLane>()?;
    m.add_class::<TensorLane>()?;
    m.add_function(wrap_pyfunction!(build_pack, m)?)?;
    Ok(())
}
