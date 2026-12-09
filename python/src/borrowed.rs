//! NumPy arrays (any buffer-protocol object) read in place by Rust: no copy, however large (a memory-mapped
//! column, a manifest's arrays).

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A C-contiguous array of `T`, read in place (kept alive, and not written, while held).
pub struct Borrowed<T: Element>(PyBuffer<T>);

impl<T: Element> Borrowed<T> {
    /// Borrow `a`; `what` names it in the error for the wrong type or layout.
    pub fn get(a: &Bound<'_, PyAny>, what: &str) -> PyResult<Self> {
        let b = PyBuffer::<T>::get(a).map_err(|e| {
            PyValueError::new_err(format!(
                "{what}: an array of {} ({e})",
                std::any::type_name::<T>()
            ))
        })?;
        if !b.is_c_contiguous() {
            return Err(PyValueError::new_err(format!("{what}: a contiguous array")));
        }
        Ok(Borrowed(b))
    }

    pub fn slice(&self) -> &[T] {
        // SAFETY: a C-contiguous buffer of item_count values of T, alive while `self` holds it; callers do not
        // write the arrays they pass during the call.
        unsafe { std::slice::from_raw_parts(self.0.buf_ptr() as *const T, self.0.item_count()) }
    }
}
