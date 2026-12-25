//! forebay_plan::augment for Python: the augment stages' per-sample draws in one call per batch
//! (GIL released), arrays returned as (bytes, dtype, shape) for numpy.frombuffer.
use forebay_plan::augment::{
    self as plan, AugFlag, AugSpec, Blur, Erase, EraseMode, Gamma, GeoOp, Gray, Jitter, LutOp,
    Normalize, Occlude, RaKind, RaOp, RaSpec, augment_params, geometric_params,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::engine::Values;
use pyo3::types::{PyBytes, PyDict};

type Arr<'py> = (Bound<'py, PyBytes>, &'static str, Vec<usize>);

fn f64s<'py>(py: Python<'py>, v: impl IntoIterator<Item = f64>, shape: Vec<usize>) -> Arr<'py> {
    let b: Vec<u8> = v.into_iter().flat_map(f64::to_le_bytes).collect();
    (PyBytes::new(py, &b), "<f8", shape)
}

fn i64s<'py>(py: Python<'py>, v: impl IntoIterator<Item = i64>, shape: Vec<usize>) -> Arr<'py> {
    let b: Vec<u8> = v.into_iter().flat_map(i64::to_le_bytes).collect();
    (PyBytes::new(py, &b), "<i8", shape)
}

fn i32s<'py>(py: Python<'py>, v: impl IntoIterator<Item = i32>, shape: Vec<usize>) -> Arr<'py> {
    let b: Vec<u8> = v.into_iter().flat_map(i32::to_le_bytes).collect();
    (PyBytes::new(py, &b), "<i4", shape)
}

fn bools<'py>(py: Python<'py>, v: &[bool]) -> Arr<'py> {
    let b: Vec<u8> = v.iter().map(|&x| x as u8).collect();
    (PyBytes::new(py, &b), "|b1", vec![v.len()])
}

/// The geometric draws of `geo` and, with `aug`, the photometric draws of column `column`:
/// {name: (bytes, dtype, shape)} plus ch, cw, fill, affine.
#[pyfunction]
#[pyo3(signature = (geo, aug, draws, h, w, column=0, rows=1))]
#[allow(clippy::too_many_arguments)]
fn augment_draws<'py>(
    py: Python<'py>,
    geo: Vec<GeoOp>,
    aug: Option<AugSpec>,
    draws: Values<i64>,
    h: u32,
    w: u32,
    column: u32,
    rows: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let Values(draws) = draws;
    let (ops, spec) = (geo, aug);
    let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
    let (g, a) = py
        .detach(|| {
            let g = if ops.is_empty() {
                None
            } else {
                Some(geometric_params(&ops, &keys, h, w)?)
            };
            let (ch, cw) = g.as_ref().map_or((h, w), |g| (g.ch, g.cw));
            let a = spec
                .as_ref()
                .map(|s| augment_params(s, &keys, ch, cw, column, rows));
            Ok::<_, String>((g, a))
        })
        .map_err(PyValueError::new_err)?;
    let n = keys.len();
    let out = PyDict::new(py);
    let m3 = |v: &[[[f64; 3]; 3]]| {
        f64s(
            py,
            v.iter().flatten().flatten().copied(),
            vec![v.len(), 3, 3],
        )
    };
    if let Some(g) = &g {
        out.set_item("sx", f64s(py, g.sx.iter().copied(), vec![n]))?;
        out.set_item("sy", f64s(py, g.sy.iter().copied(), vec![n]))?;
        out.set_item("fx", f64s(py, g.fx.iter().copied(), vec![n]))?;
        out.set_item("fy", f64s(py, g.fy.iter().copied(), vec![n]))?;
        out.set_item("sh", f64s(py, g.sh.iter().copied(), vec![n]))?;
        out.set_item("sw", f64s(py, g.sw.iter().copied(), vec![n]))?;
        out.set_item("y0", i64s(py, g.y0.iter().copied(), vec![n]))?;
        out.set_item("x0", i64s(py, g.x0.iter().copied(), vec![n]))?;
        out.set_item("crop", m3(&g.crop))?;
        out.set_item("affine_inv", m3(&g.affine_inv))?;
        out.set_item("inv", m3(&g.inv))?;
        out.set_item("fwd", m3(&g.fwd))?;
        out.set_item(
            "between",
            f64s(
                py,
                g.between.iter().flatten().flatten().copied(),
                vec![n, g.n_between, 3, 3],
            ),
        )?;
        out.set_item("ch", g.ch)?;
        out.set_item("cw", g.cw)?;
        out.set_item("fill", (g.fill[0], g.fill[1], g.fill[2]))?;
        out.set_item("affine", g.affine)?;
    }
    if let Some(a) = &a {
        out.set_item(
            "cj_factors",
            f64s(py, a.cj_factors.iter().flatten().copied(), vec![n, 4]),
        )?;
        out.set_item(
            "cj_order",
            i32s(py, a.cj_order.iter().flatten().copied(), vec![n, 4]),
        )?;
        out.set_item("gray", bools(py, &a.gray))?;
        out.set_item("gamma", f64s(py, a.gamma.iter().copied(), vec![n]))?;
        out.set_item("blur_on", bools(py, &a.blur_on))?;
        out.set_item("sigma", f64s(py, a.sigma.iter().copied(), vec![n]))?;
        out.set_item("ksize", i32s(py, a.ksize.iter().copied(), vec![n]))?;
        out.set_item("solarize", f64s(py, a.solarize.iter().copied(), vec![n]))?;
        out.set_item(
            "noise_alpha",
            f64s(py, a.noise_alpha.iter().copied(), vec![n]),
        )?;
        out.set_item("noise_key", i64s(py, a.noise_key.iter().copied(), vec![n]))?;
        out.set_item(
            "erase",
            i64s(py, a.erase.iter().flatten().copied(), vec![n, 4]),
        )?;
        out.set_item(
            "erase_value",
            f64s(py, a.erase_value.iter().flatten().copied(), vec![n, 3]),
        )?;
        out.set_item("erase_key", i64s(py, a.erase_key.iter().copied(), vec![n]))?;
        let m = a.occlude.first().map_or(0, |v| v.len());
        out.set_item(
            "occlude",
            i64s(
                py,
                a.occlude.iter().flatten().flatten().copied(),
                vec![n, m, 4],
            ),
        )?;
    }
    Ok(out)
}

/// forebay.randaugment.draws in Rust: (op index into `ops` per sample and layer, -1 when not
/// applied; argument), as int64 / float64 [n, layers] bytes.
#[pyfunction]
fn randaugment_draws<'py>(
    py: Python<'py>,
    spec: RaSpec,
    draws: Values<i64>,
) -> (Arr<'py>, Arr<'py>) {
    let Values(draws) = draws;
    let (ops, n) = (&spec.ops, spec.n);
    let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
    let d = plan::randaugment_draws(&spec, &keys);
    let idx = d
        .iter()
        .flatten()
        .map(|(o, _)| o.map_or(-1, |o| ops.iter().position(|&x| x == o).unwrap() as i64));
    let args = d.iter().flatten().map(|(_, a)| *a);
    (
        i64s(py, idx, vec![keys.len(), n as usize]),
        f64s(py, args, vec![keys.len(), n as usize]),
    )
}

/// The Mixup draws (forebay.mixup.params in Rust): lam float64 [B], cutmix bool [B], box int64
/// [B, 4], as (bytes, dtype, shape).
#[pyfunction]
fn mixup_draws<'py>(
    py: Python<'py>,
    spec: plan::MixupSpec,
    draws: Values<i64>,
    h: u32,
    w: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let Values(draws) = draws;
    let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
    let p = plan::mixup_params(&spec, &keys, h, w).map_err(PyValueError::new_err)?;
    let n = keys.len();
    let out = PyDict::new(py);
    out.set_item("lam", f64s(py, p.lam.iter().copied(), vec![n]))?;
    out.set_item("cutmix", bools(py, &p.cutmix))?;
    out.set_item(
        "box",
        i64s(py, p.boxes.iter().flatten().copied(), vec![n, 4]),
    )?;
    Ok(out)
}

/// The block masks (forebay.masks): bool [B, rows * columns], and how many patches each masks, int64 [B].
#[pyfunction]
fn block_masks<'py>(
    py: Python<'py>,
    spec: plan::BlockMaskSpec,
    draws: Values<i64>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let keys: Vec<u64> = draws.0.iter().map(|&d| d as u64).collect();
    let (masks, counts) = py.detach(|| plan::block_masks(&spec, &keys));
    let masks = pyo3::types::PyByteArray::new(py, &masks).into_any();
    let counts: Vec<u8> = counts.iter().flat_map(|c| c.to_le_bytes()).collect();
    Ok((masks, pyo3::types::PyByteArray::new(py, &counts).into_any()))
}

/// A batch's output boxes and classes, packed: (boxes float32 [m, 4] bytes, classes int64 [m] bytes, the
/// boxes per image), writable.
pub(crate) type PackedBoxes<'py> = (
    Bound<'py, pyo3::types::PyByteArray>,
    Bound<'py, pyo3::types::PyByteArray>,
    Vec<usize>,
);

/// Pack per-image boxes and classes (one Python object each instead of two per image).
pub(crate) fn packed_boxes<'py>(
    py: Python<'py>,
    boxes: &[Vec<f32>],
    cls: &[Vec<i64>],
) -> PackedBoxes<'py> {
    let b: Vec<u8> = boxes
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let c: Vec<u8> = cls.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
    let counts = cls.iter().map(Vec::len).collect();
    (
        pyo3::types::PyByteArray::new(py, &b),
        pyo3::types::PyByteArray::new(py, &c),
        counts,
    )
}

/// (tables, the packed output boxes and classes).
type MosaicTables<'py> = (Bound<'py, PyDict>, PackedBoxes<'py>);

/// One batch's Mosaic kernel tables and output boxes (forebay_plan::augment::mosaic_tables):
/// {prm f64 [B, 6], rect i32 [B, 28], lut u8 [B, 768], flip i32 [B], tabs i32 [512]} as (bytes,
/// dtype, shape), plus the output boxes and classes packed ([`packed_boxes`]).
#[pyfunction]
fn mosaic_tables<'py>(
    py: Python<'py>,
    spec: plan::MosaicSpec,
    draws: Values<i64>,
    sizes: Values<i64>,
    boxes: Vec<Values<f64>>,
    cls: Vec<Values<i64>>,
) -> PyResult<MosaicTables<'py>> {
    let Values(draws) = draws;
    let sizes: Vec<(i64, i64)> = sizes
        .0
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[h, w]| (h, w))
        .collect();
    let boxes: Vec<Vec<f64>> = boxes.into_iter().map(|b| b.0).collect();
    let cls: Vec<Vec<i64>> = cls.into_iter().map(|c| c.0).collect();
    let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
    let t = py
        .detach(|| plan::mosaic_tables(&spec, &keys, &sizes, &boxes, &cls))
        .map_err(PyValueError::new_err)?;
    let n = keys.len();
    let out = PyDict::new(py);
    out.set_item("prm", f64s(py, t.prm.iter().copied(), vec![n, 6]))?;
    out.set_item("rect", i32s(py, t.rect.iter().copied(), vec![n, 28]))?;
    out.set_item("lut", (PyBytes::new(py, &t.lut), "|u1", vec![n, 768]))?;
    out.set_item("flip", i32s(py, t.flip.iter().copied(), vec![n]))?;
    out.set_item("tabs", i32s(py, plan::mosaic_hsv_tables(), vec![512]))?;
    Ok((out, packed_boxes(py, &t.boxes, &t.cls)))
}

/// The Mosaic draws (forebay.mosaic.params in Rust): on, partners [B, 3], yc, xc, M [B, 3, 3],
/// scale, gains [B, 3], flip, as (bytes, dtype, shape).
#[pyfunction]
fn mosaic_draws<'py>(
    py: Python<'py>,
    spec: plan::MosaicSpec,
    draws: Values<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let Values(draws) = draws;
    let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
    let p = plan::mosaic_params(&spec, &keys);
    let n = keys.len();
    let out = PyDict::new(py);
    out.set_item("on", bools(py, &p.on))?;
    out.set_item(
        "partners",
        i64s(
            py,
            p.partners.iter().flatten().map(|&v| v as i64),
            vec![n, 3],
        ),
    )?;
    out.set_item("yc", i64s(py, p.yc.iter().copied(), vec![n]))?;
    out.set_item("xc", i64s(py, p.xc.iter().copied(), vec![n]))?;
    out.set_item(
        "M",
        f64s(py, p.m.iter().flatten().flatten().copied(), vec![n, 3, 3]),
    )?;
    out.set_item("scale", f64s(py, p.scale.iter().copied(), vec![n]))?;
    out.set_item(
        "gains",
        f64s(py, p.gains.iter().flatten().copied(), vec![n, 3]),
    )?;
    out.set_item("flip", bools(py, &p.flip))?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mosaic_draws, m)?)?;
    m.add_function(wrap_pyfunction!(mosaic_tables, m)?)?;
    m.add_class::<plan::DrawOp>()?;
    m.add_class::<plan::MixupMode>()?;
    m.add_class::<plan::MixupSpec>()?;
    m.add_class::<plan::BlockMaskSpec>()?;
    m.add_function(wrap_pyfunction!(block_masks, m)?)?;
    {
        use forebay_plan::kernel as k;
        m.add_class::<k::ExprKind>()?;
        m.add_class::<k::ExprOp>()?;
        m.add_class::<k::ShapeItem>()?;
        m.add_class::<k::BindKind>()?;
        m.add_class::<k::Binding>()?;
        m.add_class::<k::OutputSpec>()?;
        m.add_class::<k::Launch>()?;
        m.add_class::<k::KernelSpec>()?;
    }
    m.add_class::<plan::BoxBlur>()?;
    m.add_class::<plan::Noise>()?;
    m.add_class::<plan::Solarize>()?;
    m.add_class::<plan::NoiseDist>()?;
    m.add_class::<plan::MosaicSpec>()?;
    m.add_function(wrap_pyfunction!(mixup_draws, m)?)?;
    m.add_class::<GeoOp>()?;
    m.add_class::<plan::WarpFlag>()?;
    m.add_class::<plan::Role>()?;
    m.add_class::<Gray>()?;
    m.add_class::<Jitter>()?;
    m.add_class::<Gamma>()?;
    m.add_class::<Blur>()?;
    m.add_class::<Erase>()?;
    m.add_class::<Occlude>()?;
    m.add_class::<Normalize>()?;
    m.add_class::<AugSpec>()?;
    m.add_class::<RaSpec>()?;
    m.add_class::<EraseMode>()?;
    m.add_class::<AugFlag>()?;
    m.add_class::<RaKind>()?;
    m.add_class::<LutOp>()?;
    m.add_class::<RaOp>()?;
    m.add_function(wrap_pyfunction!(randaugment_draws, m)?)?;
    m.add_function(wrap_pyfunction!(augment_draws, m)?)
}
