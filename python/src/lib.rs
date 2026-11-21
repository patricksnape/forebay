//! Python bindings for forebay. The Python package lives in `python/forebay`.
use pyo3::prelude::*;

/// Native extension module, imported as `forebay._forebay`.
#[pymodule(gil_used = false)]
fn _forebay(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
