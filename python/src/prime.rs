//! Prime planning (`forebay.priming`): the blob table and the plan order, computed in Rust
//! (`forebay_plan::prime`) on the caller's NumPy arrays in place, the GIL released.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};

/// A C-contiguous int64 NumPy array, read in place (kept alive, and not written, while held).
struct I64s(pyo3::buffer::PyBuffer<i64>);

impl I64s {
    fn get(a: &Bound<'_, PyAny>, what: &str) -> PyResult<Self> {
        let b = pyo3::buffer::PyBuffer::<i64>::get(a)
            .map_err(|e| PyValueError::new_err(format!("{what}: an int64 NumPy array ({e})")))?;
        if !b.is_c_contiguous() {
            return Err(PyValueError::new_err(format!("{what}: a contiguous array")));
        }
        Ok(I64s(b))
    }

    fn slice(&self) -> &[i64] {
        // SAFETY: a C-contiguous buffer of item_count int64 values, alive while `self` holds it; the caller's
        // arrays are not written during the call.
        unsafe { std::slice::from_raw_parts(self.0.buf_ptr() as *const i64, self.0.item_count()) }
    }
}

fn buffer<'py>(py: Python<'py>, v: &[i64]) -> Bound<'py, PyByteArray> {
    // SAFETY: an int64 slice viewed as its bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyByteArray::new(py, bytes)
}

/// The blob table of a prime (`forebay_plan::prime::blob_table`): `perm` the primed rows' source rows (int64), and
/// per column `(object, offset, len, group, derived_from, video)`: the source rows' blob locations (int64 arrays),
/// its key group, the column its media index is rebuilt from (-1: none) and whether it is a video column.
///
/// Returns `{col, obj, off, len, vu, first, srow: int64 buffers per blob, refs: [an int64 buffer per column],
/// src_bytes}`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn prime_blob_table<'py>(
    py: Python<'py>,
    perm: Bound<'py, PyAny>,
    cols: Vec<(
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        u32,
        i64,
        bool,
    )>,
) -> PyResult<Bound<'py, PyDict>> {
    let perm = I64s::get(&perm, "prime_blob_table(perm)")?;
    let n_src = cols
        .iter()
        .map(|c| I64s::get(&c.0, "prime_blob_table(object)").map(|b| b.slice().len()))
        .collect::<PyResult<Vec<_>>>()?;
    let bufs = cols
        .iter()
        .map(|(o, f, l, ..)| {
            Ok((
                I64s::get(o, "prime_blob_table(object)")?,
                I64s::get(f, "prime_blob_table(offset)")?,
                I64s::get(l, "prime_blob_table(len)")?,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    for (i, ((o, f, l), (_, _, _, _, d, _))) in bufs.iter().zip(&cols).enumerate() {
        if f.slice().len() != n_src[i] || l.slice().len() != n_src[i] || o.slice().len() != n_src[0]
        {
            return Err(PyValueError::new_err(
                "prime_blob_table: columns of different lengths",
            ));
        }
        if *d >= cols.len() as i64 || *d == i as i64 || (*d >= 0 && cols[*d as usize].4 >= 0) {
            return Err(PyValueError::new_err(format!(
                "prime_blob_table: column {i} derived from {d} (a plain column)"
            )));
        }
    }
    if perm
        .slice()
        .iter()
        .any(|&r| r < 0 || r as usize >= n_src.first().copied().unwrap_or(0))
    {
        return Err(PyValueError::new_err(
            "prime_blob_table: a row outside the source",
        ));
    }
    let specs: Vec<forebay_plan::prime::BlobColumn> = bufs
        .iter()
        .zip(&cols)
        .map(
            |((o, f, l), (_, _, _, g, d, v))| forebay_plan::prime::BlobColumn {
                obj: o.slice(),
                off: f.slice(),
                len: l.slice(),
                group: *g,
                derived_from: (*d >= 0).then_some(*d as usize),
                video: *v,
            },
        )
        .collect();
    let mut t = py.detach(|| forebay_plan::prime::blob_table(perm.slice(), &specs));
    let out = PyDict::new(py);
    out.set_item("src_bytes", t.src_bytes)?;
    // Each array copied out, then freed: one extra array alive at a time, not a second table.
    for (k, v) in [
        ("col", &mut t.col),
        ("obj", &mut t.obj),
        ("off", &mut t.off),
        ("len", &mut t.len),
        ("vu", &mut t.vu),
        ("first", &mut t.first),
        ("srow", &mut t.srow),
    ] {
        out.set_item(k, buffer(py, &std::mem::take(v)))?;
    }
    let mut refs = Vec::with_capacity(t.refs.len());
    for r in t.refs.iter_mut() {
        refs.push(buffer(py, &std::mem::take(r)));
    }
    out.set_item("refs", refs)?;
    Ok(out)
}

/// The rows in the order a planner's steps `[start, end)` first plan them, then the rest of `0..n`, as an int64
/// buffer: the planner's samples `chunk` steps at a time (`rows_of(start, steps)`), the GIL released.
pub(crate) fn first_use_buffer<'py>(
    py: Python<'py>,
    n: u64,
    start: u64,
    end: u64,
    chunk: u64,
    rows_of: impl Fn(u64, u64) -> Result<Vec<u64>, String> + Send + Sync,
) -> PyResult<Bound<'py, PyByteArray>> {
    let chunk = chunk.max(1);
    // Chunks are independent: planned a wave at a time on scoped threads, taken in order, and only one wave's rows
    // held at a time.
    let wave = std::thread::available_parallelism().map_or(4, |p| p.get());
    let order = py
        .detach(|| {
            let starts: Vec<u64> = (start..end).step_by(chunk as usize).collect();
            let mut failed: Option<String> = None;
            let chunks = starts.chunks(wave).flat_map(|w| {
                let got: Vec<Result<Vec<u64>, String>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = w
                        .iter()
                        .map(|&s| {
                            let rows_of = &rows_of;
                            sc.spawn(move || rows_of(s, chunk.min(end - s)))
                        })
                        .collect();
                    hs.into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err("a planner thread panicked".into()))
                        })
                        .collect()
                });
                let mut rows = Vec::with_capacity(got.len());
                for g in got {
                    match g {
                        Ok(r) => rows.push(r),
                        Err(e) => {
                            failed.get_or_insert(e);
                        }
                    }
                }
                rows
            });
            let order = forebay_plan::prime::first_use_order(n, chunks)?;
            failed.map_or(Ok(order), Err)
        })
        .map_err(PyValueError::new_err)?;
    let v: Vec<i64> = order.into_iter().map(|r| r as i64).collect();
    Ok(buffer(py, &v))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prime_blob_table, m)?)?;
    Ok(())
}
