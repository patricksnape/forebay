//! forebay_plan::augment for Python: the augment stages' per-sample draws in one call per batch
//! (GIL released), arrays returned as (bytes, dtype, shape) for numpy.frombuffer.
use forebay_plan::augment::{
    AugFlag, AugSpec, EraseMode, GeoKind, GeoOp, LutOp, RaKind, RaOp, RaSpec, augment_params,
    geometric_params, randaugment_draws,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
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

fn geo_op(kind: GeoKind, a: &[f64]) -> PyResult<GeoOp> {
    let need = |k: usize| {
        if a.len() == k {
            Ok(())
        } else {
            Err(PyValueError::new_err(format!(
                "augment_draws: {kind:?} takes {k} numbers, got {}",
                a.len()
            )))
        }
    };
    Ok(match kind {
        GeoKind::ScaleCrop => {
            need(8)?;
            GeoOp::ScaleCrop {
                size: (a[0] as u32, a[1] as u32),
                scale: (a[2], a[3]),
                stretch: a[4],
                stretch_p: a[5],
                p: a[6],
                margin: a[7],
            }
        }
        GeoKind::HFlip => {
            need(1)?;
            GeoOp::HFlip { p: a[0] }
        }
        GeoKind::VFlip => {
            need(1)?;
            GeoOp::VFlip { p: a[0] }
        }
        GeoKind::Affine => {
            need(15)?;
            GeoOp::Affine {
                normal: a[0] != 0.0,
                degrees: (a[1], a[2]),
                translate: (a[3], a[4]),
                scale: (a[5], a[6]),
                shear_x: (a[7], a[8]),
                shear_y: (a[9], a[10]),
                fill: [a[11], a[12], a[13]],
                p: a[14],
            }
        }
    })
}

fn tup<const N: usize>(d: &Bound<'_, PyDict>, k: &str) -> PyResult<Option<[f64; N]>> {
    match d.get_item(k)? {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => {
            let x: Vec<f64> = v.extract()?;
            x.try_into()
                .map(Some)
                .map_err(|_| PyValueError::new_err(format!("augment_draws: {k} takes {N} numbers")))
        }
    }
}

/// The photometric ops' spec from forebay.augment._native_aug's dict.
pub(crate) fn aug_spec(d: &Bound<'_, PyDict>) -> PyResult<AugSpec> {
    Ok(AugSpec {
        jitter: tup::<7>(d, "jitter")?.map(|v| (v[0], v[1], v[2], v[3], v[4], v[5] != 0.0, v[6])),
        gray_p: tup::<1>(d, "gray")?.map(|v| v[0]),
        gamma: tup::<3>(d, "gamma")?.map(|v| (v[0], v[1], v[2])),
        blur: tup::<3>(d, "blur")?.map(|v| (v[0], v[1], v[2])),
        erase: match tup::<8>(d, "erase")? {
            None => None,
            Some(v) => {
                let mode: EraseMode = d
                    .get_item("erase_mode")?
                    .ok_or_else(|| PyValueError::new_err("augment_draws: erase needs erase_mode"))?
                    .extract()?;
                Some((v[0], v[1], v[2], v[3], v[4], mode, [v[5], v[6], v[7]]))
            }
        },
        occlude: tup::<5>(d, "occlude")?
            .map(|v| (v[0], v[1] as i64, v[2] as i64, v[3] as i64, v[4] as i64)),
    })
}

/// The geometric ops' spec from forebay.geometric._native_geo's list.
pub(crate) fn geo_spec(geo: &[(GeoKind, Vec<f64>)]) -> PyResult<Vec<GeoOp>> {
    geo.iter().map(|(k, a)| geo_op(*k, a)).collect()
}

/// The geometric draws (geo: [(kind, numbers)]) and, with `aug` (a dict of the photometric ops'
/// numbers), the photometric draws of column `column`: {name: (bytes, dtype, shape)} plus ch, cw,
/// fill, affine.
#[pyfunction]
#[pyo3(signature = (geo, aug, seed, positions, h, w, column=0))]
#[allow(clippy::too_many_arguments)]
fn augment_draws<'py>(
    py: Python<'py>,
    geo: Vec<(GeoKind, Vec<f64>)>,
    aug: Option<Bound<'py, PyDict>>,
    seed: u64,
    positions: Vec<i64>,
    h: u32,
    w: u32,
    column: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let ops = geo_spec(&geo)?;
    let spec = match &aug {
        None => None,
        Some(d) => Some(aug_spec(d)?),
    };
    let pos: Vec<u64> = positions.iter().map(|&p| p as u64).collect();
    let (g, a) = py
        .detach(|| {
            let g = if ops.is_empty() {
                None
            } else {
                Some(geometric_params(&ops, seed, &pos, h, w)?)
            };
            let (ch, cw) = g.as_ref().map_or((h, w), |g| (g.ch, g.cw));
            let a = spec
                .as_ref()
                .map(|s| augment_params(s, seed, &pos, ch, cw, column));
            Ok::<_, String>((g, a))
        })
        .map_err(PyValueError::new_err)?;
    let n = pos.len();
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

/// RandAugment's spec from forebay.randaugment.RandAugment's fields.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ra_spec(
    ops: Vec<RaOp>,
    n: u32,
    m: f64,
    mstd: f64,
    p: f64,
    mmax: f64,
    fill: [i32; 3],
    translate_pct: f64,
) -> RaSpec {
    RaSpec {
        ops,
        n,
        m,
        mstd,
        p,
        mmax,
        fill,
        translate_pct,
    }
}

/// forebay.randaugment.draws in Rust: (op index into `ops` per sample and layer, -1 when not
/// applied; argument), as int64 / float64 [n, layers] bytes.
#[pyfunction]
#[pyo3(signature = (ops, n, m, mstd, p, mmax, translate_pct, seed, positions))]
#[allow(clippy::too_many_arguments)]
fn randaugment_draws_native<'py>(
    py: Python<'py>,
    ops: Vec<RaOp>,
    n: u32,
    m: f64,
    mstd: f64,
    p: f64,
    mmax: f64,
    translate_pct: f64,
    seed: u64,
    positions: Vec<i64>,
) -> (Arr<'py>, Arr<'py>) {
    let spec = ra_spec(ops.clone(), n, m, mstd, p, mmax, [0; 3], translate_pct);
    let pos: Vec<u64> = positions.iter().map(|&q| q as u64).collect();
    let d = randaugment_draws(&spec, seed, &pos);
    let idx = d
        .iter()
        .flatten()
        .map(|(o, _)| o.map_or(-1, |o| ops.iter().position(|&x| x == o).unwrap() as i64));
    let args = d.iter().flatten().map(|(_, a)| *a);
    (
        i64s(py, idx, vec![pos.len(), n as usize]),
        f64s(py, args, vec![pos.len(), n as usize]),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GeoKind>()?;
    m.add_class::<EraseMode>()?;
    m.add_class::<AugFlag>()?;
    m.add_class::<RaKind>()?;
    m.add_class::<LutOp>()?;
    m.add_class::<RaOp>()?;
    m.add_function(wrap_pyfunction!(randaugment_draws_native, m)?)?;
    m.add_function(wrap_pyfunction!(augment_draws, m)?)
}
