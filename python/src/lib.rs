//! Python bindings for forebay. The Python package lives in `python/forebay`.
use pyo3::prelude::*;

mod augment;
mod borrowed;
mod boxes;
mod cpu_stages;
mod cuda;
mod decode;
mod delivery;
mod encode;
mod engine;
mod failures;
mod host;
mod index;
mod join;
mod logging;
mod media;
mod offsets;
mod prime;
mod sets;
mod sql;
mod table;
mod telemetry;
mod text;
mod token_writer;
mod tokens;

/// Native extension module, imported as `forebay._forebay`.
#[pymodule(gil_used = false)]
fn _forebay(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // Whether this platform can drive NVIDIA GPUs (the driver is loaded at run time, when a pipeline first uses
    // a GPU): every build has the engine and its CPU paths; macOS has no NVIDIA driver.
    m.add("HAS_CUDA", cfg!(not(target_os = "macos")))?;
    logging::register(m)?;
    index::register(m)?;
    augment::register(m)?;
    text::register(m)?;
    offsets::register(m)?;
    table::register(m)?;
    sql::register(m)?;
    encode::register(m)?;
    host::register(m)?;
    cuda::register(m)?;
    engine::register(m)?;
    failures::register(m)?;
    join::register(m)?;
    media::register(m)?;
    sets::register(m)?;
    decode::register(m)?;
    boxes::register(m)?;
    tokens::register(m)?;
    token_writer::register(m)?;
    cpu_stages::register(m)?;
    prime::register(m)?;
    telemetry::register(m)?;
    Ok(())
}
