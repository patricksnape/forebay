//! Python bindings for forebay. The Python package lives in `python/forebay`.
use pyo3::prelude::*;

mod augment;
mod cpu_stages;
mod cuda;
mod encode;
mod engine;
mod host;
mod index;
mod sql;
mod table;
mod text;

/// Native extension module, imported as `forebay._forebay`.
#[pymodule(gil_used = false)]
fn _forebay(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // Whether this platform can drive NVIDIA GPUs (the driver is loaded at run time, when a pipeline first uses
    // a GPU): every build has the engine and its CPU paths; macOS has no NVIDIA driver.
    m.add("HAS_CUDA", cfg!(not(target_os = "macos")))?;
    index::register(m)?;
    augment::register(m)?;
    text::register(m)?;
    table::register(m)?;
    sql::register(m)?;
    encode::register(m)?;
    host::register(m)?;
    let lance = PyModule::new(m.py(), "lance")?;
    forebay_lance::py::register(&lance)?;
    m.add_submodule(&lance)?;
    cuda::register(m)?;
    engine::register(m)?;
    cpu_stages::register(m)?;
    Ok(())
}
