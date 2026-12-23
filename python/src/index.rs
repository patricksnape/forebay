//! Media indexing (no CUDA needed).
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// Index a local media file. Returns `(index_bytes, summary)` where `index_bytes` is forebay's compact
/// binary index (store it next to the media) and `summary` holds planner metadata.
#[pyfunction]
fn ingest<'py>(
    py: Python<'py>,
    path: std::path::PathBuf,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let ix = py
        .detach(|| {
            let mut ix = forebay_index::ingest(&path)?;
            // (sample-accurate audio placement; a track that fails to decode keeps its timestamps)
            let _ = forebay_index::audio::refine_file(&mut ix, &path);
            Ok::<_, forebay_index::IngestError>(ix)
        })
        .map_err(|e| PyRuntimeError::new_err(format!("{}: {e}", path.display())))?;
    summary(py, &ix)
}

/// The seconds of audio in the file at `path`, as forebay's decoder decodes it (what a loader delivers of it),
/// without keeping its samples: a dataset's `duration`.
#[pyfunction]
fn audio_seconds(py: Python<'_>, path: std::path::PathBuf) -> PyResult<f64> {
    py.detach(|| {
        let bytes = std::fs::read(&path)?;
        forebay_codec::audio::seconds(&bytes)
            .map_err(|e| std::io::Error::other(format!("{}: {e}", path.display())))
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Index a whole media file held in memory, as `ingest` indexes a file: the index's positions are offsets into
/// `data`. Returns `(index_bytes, summary)`.
#[pyfunction]
fn ingest_bytes<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let ix = py
        .detach(|| {
            let mut ix = forebay_index::ingest_bytes(data)?;
            // (sample-accurate audio placement; a track that fails to decode keeps its timestamps)
            let _ = forebay_index::audio::refine_timeline(&mut ix, &mut |pos, len| {
                usize::try_from(pos)
                    .ok()
                    .and_then(|p| data.get(p..p.checked_add(len)?))
                    .map(<[u8]>::to_vec)
                    .ok_or_else(|| std::io::ErrorKind::UnexpectedEof.into())
            });
            Ok::<_, forebay_index::IngestError>(ix)
        })
        .map_err(|e| PyRuntimeError::new_err(format!("media in memory: {e}")))?;
    summary(py, &ix)
}

/// An index's bytes and its summary (the planner's metadata).
fn summary<'py>(
    py: Python<'py>,
    ix: &forebay_index::MediaIndex,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let d = PyDict::new(py);
    d.set_item("format", &ix.format)?;
    d.set_item("size", ix.size)?;
    d.set_item("duration_s", ix.duration_s)?;
    if let Some(v) = &ix.video {
        let p = &v.packets;
        // (a trimmed video's hidden frames are not counted)
        let shown = forebay_index::display_order(v);
        let n = shown.len();
        let fps = if n > 1 {
            let (lo, hi) = (p.pts[shown[0]], p.pts[shown[n - 1]]);
            (n - 1) as f64 / v.time_base.seconds(hi - lo).max(1e-9)
        } else {
            0.0
        };
        let keys: Vec<f64> = shown
            .iter()
            .filter(|&&i| p.key[i])
            .map(|&i| v.time_base.seconds(p.pts[i]))
            .collect();
        d.set_item("video_codec", format!("{:?}", v.codec).to_lowercase())?;
        d.set_item("width", v.width)?;
        d.set_item("height", v.height)?;
        d.set_item("fps", fps)?;
        d.set_item("frames", n)?;
        d.set_item("undecodable", v.undecodable())?;
        d.set_item("keyframe_times", keys)?;
    }
    if let Some(a) = ix.audio.first() {
        d.set_item("audio_codec", &a.codec)?;
        d.set_item("audio_rate", a.sample_rate)?;
        d.set_item("audio_channels", a.channels)?;
        d.set_item("audio_decodable", forebay_codec::audio::supported(&a.codec))?;
    }
    d.set_item("audio_tracks", ix.audio.len())?;
    Ok((PyBytes::new(py, &ix.to_bytes()), d))
}

/// The bytes a `.npy` header takes, its data offset, from the file's first 12 bytes (forebay_codec::npy).
#[pyfunction]
fn npy_header_len(head: &[u8]) -> PyResult<usize> {
    forebay_codec::npy::Header::len(head).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// (descr, dtype or None, big-endian, shape, Fortran order, data offset, data bytes) of a `.npy` header.
type NpyHeaderT = (
    String,
    Option<&'static str>,
    bool,
    Vec<usize>,
    bool,
    usize,
    usize,
);

/// The header at the start of `head`: at least its first `npy_header_len` bytes (forebay_codec::npy).
#[pyfunction]
fn npy_header(head: &[u8]) -> PyResult<NpyHeaderT> {
    let h = forebay_codec::npy::Header::parse(head)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (dtype, big, n) = (h.dtype(), h.big_endian(), h.data_len().unwrap_or(0));
    Ok((
        h.descr,
        dtype,
        big,
        h.shape,
        h.fortran_order,
        h.data_offset,
        n,
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ingest, m)?)?;
    m.add_function(wrap_pyfunction!(audio_seconds, m)?)?;
    m.add_function(wrap_pyfunction!(npy_header_len, m)?)?;
    m.add_function(wrap_pyfunction!(npy_header, m)?)?;
    m.add_function(wrap_pyfunction!(ingest_bytes, m)?)
}
