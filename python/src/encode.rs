//! Video encoding (forebay-encode) for the Python layer: `forebay.tools.ingest_video.encode_video` and prime.
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// Re-encode the first video stream of `src` into the MP4 `dst` (audio copied): keyframes every `gop` seconds,
/// short side `short_side`, quality `crf`; `encoder` "x264" (libx264 at `preset`, in the program `ffmpeg`) or
/// "nvenc" (in-process; an NVIDIA GPU).
#[pyfunction]
#[pyo3(signature = (src, dst, gop, short_side, crf, encoder, preset, ffmpeg))]
#[allow(clippy::too_many_arguments)]
fn encode_video(
    py: Python<'_>,
    src: std::path::PathBuf,
    dst: std::path::PathBuf,
    gop: Option<f64>,
    short_side: Option<u32>,
    crf: u32,
    encoder: &str,
    preset: String,
    ffmpeg: std::path::PathBuf,
) -> PyResult<()> {
    let spec = forebay_encode::VideoEncode {
        gop,
        short_side,
        crf,
        encoder: encoder_of(encoder, preset)?,
    };
    py.detach(|| forebay_encode::encode_video(&src, &dst, &spec, ffmpeg.as_os_str()))
        .map_err(PyRuntimeError::new_err)
}

/// The encoder named `encoder` ("x264" at `preset`, or "nvenc").
fn encoder_of(encoder: &str, preset: String) -> PyResult<forebay_encode::Encoder> {
    match encoder {
        "x264" => Ok(forebay_encode::Encoder::X264 { preset }),
        "nvenc" => Ok(forebay_encode::Encoder::Nvenc),
        e => Err(PyValueError::new_err(format!("encoder {e:?}"))),
    }
}

/// Encode `rgb`, whole `(height, width, 3)` frames one after another shown at `fps`, into the MP4 `dst` with the
/// settings of `encode_video`: libx264 in the program `ffmpeg` (read from its standard input), or NVENC in-process.
#[pyfunction]
#[pyo3(signature = (rgb, width, height, fps, dst, gop, short_side, crf, encoder, preset, ffmpeg))]
#[allow(clippy::too_many_arguments)]
fn encode_frames(
    py: Python<'_>,
    rgb: &[u8],
    width: u32,
    height: u32,
    fps: f64,
    dst: std::path::PathBuf,
    gop: Option<f64>,
    short_side: Option<u32>,
    crf: u32,
    encoder: &str,
    preset: String,
    ffmpeg: std::path::PathBuf,
) -> PyResult<()> {
    let spec = forebay_encode::VideoEncode {
        gop,
        short_side,
        crf,
        encoder: encoder_of(encoder, preset)?,
    };
    py.detach(|| {
        forebay_encode::encode_frames(rgb, width, height, fps, &dst, &spec, ffmpeg.as_os_str())
    })
    .map_err(PyRuntimeError::new_err)
}

/// Encode 16-bit little-endian interleaved PCM `pcm` into `dst` as `codec` ("flac" or "aac") in the program
/// `ffmpeg` (read from its standard input).
#[pyfunction]
fn encode_pcm(
    py: Python<'_>,
    pcm: &[u8],
    rate: u32,
    channels: u32,
    codec: &str,
    dst: std::path::PathBuf,
    ffmpeg: std::path::PathBuf,
) -> PyResult<()> {
    let codec = match codec {
        "flac" => forebay_encode::AudioCodec::Flac,
        "aac" => forebay_encode::AudioCodec::Aac,
        c => return Err(PyValueError::new_err(format!("audio codec {c:?}"))),
    };
    py.detach(|| forebay_encode::encode_pcm(pcm, rate, channels, codec, &dst, ffmpeg.as_os_str()))
        .map_err(PyRuntimeError::new_err)
}

/// Remux `src` into `dst` with the video copied and the audio re-encoded to `codec` ("flac" or "aac"), in the
/// program `ffmpeg`.
#[pyfunction]
fn transcode_audio(
    py: Python<'_>,
    src: std::path::PathBuf,
    dst: std::path::PathBuf,
    codec: &str,
    ffmpeg: std::path::PathBuf,
) -> PyResult<()> {
    let codec = match codec {
        "flac" => forebay_encode::AudioCodec::Flac,
        "aac" => forebay_encode::AudioCodec::Aac,
        c => return Err(PyValueError::new_err(format!("audio codec {c:?}"))),
    };
    py.detach(|| forebay_encode::transcode_audio(&src, &dst, codec, ffmpeg.as_os_str()))
        .map_err(PyRuntimeError::new_err)
}

/// The first `k` frames of the video in `data`, as RGB `(height, width, 3)` byte strings with their sizes:
/// `[(bytes, width, height)]`; `size`: resized to `(width, height)` with area averaging.
#[pyfunction]
#[pyo3(signature = (data, k, size=None))]
fn decode_video_frames(
    py: Python<'_>,
    data: &[u8],
    k: usize,
    size: Option<(u32, u32)>,
) -> PyResult<Vec<(Py<pyo3::types::PyBytes>, u32, u32)>> {
    let frames = py
        .detach(|| forebay_encode::decode_frames(data, k, size))
        .map_err(PyRuntimeError::new_err)?;
    Ok(frames
        .into_iter()
        .map(|f| {
            (
                pyo3::types::PyBytes::new(py, &f.rgb).unbind(),
                f.width,
                f.height,
            )
        })
        .collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_video, m)?)?;
    m.add_function(wrap_pyfunction!(encode_frames, m)?)?;
    m.add_function(wrap_pyfunction!(encode_pcm, m)?)?;
    m.add_function(wrap_pyfunction!(transcode_audio, m)?)?;
    m.add_function(wrap_pyfunction!(decode_video_frames, m)?)?;
    Ok(())
}
