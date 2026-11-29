//! Python bindings for forebay. The Python package lives in `python/forebay`.
use pyo3::prelude::*;

mod augment;
#[cfg(feature = "cuda")]
mod cpu_stages;
#[cfg(feature = "cuda")]
mod cuda;
mod encode;
#[cfg(feature = "cuda")]
mod engine;
mod host;
mod index;
mod table;
mod text;

/// Native extension module, imported as `forebay._forebay`.
#[pymodule(gil_used = false)]
fn _forebay(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("HAS_CUDA", cfg!(feature = "cuda"))?;
    index::register(m)?;
    augment::register(m)?;
    text::register(m)?;
    table::register(m)?;
    encode::register(m)?;
    host::register(m)?;
    let lance = PyModule::new(m.py(), "lance")?;
    forebay_lance::py::register(&lance)?;
    m.add_submodule(&lance)?;
    #[cfg(feature = "cuda")]
    cuda::register(m)?;
    #[cfg(feature = "cuda")]
    engine::register(m)?;
    #[cfg(feature = "cuda")]
    cpu_stages::register(m)?;
    Ok(())
}
