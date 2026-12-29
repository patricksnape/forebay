//! The built-in augment stages on the CPU (forebay_augment), for batches in host memory: the same
//! Python interface as the GPU executors (AugmentExec, GeometricExec in engine.rs) and the
//! declared GPU stages (Mixup, Mosaic, heatmaps), taking host arrays (NumPy, CPU PyTorch, forebay
//! HostTensors: DLPack kDLCPU) and returning HostTensors. One call per batch, the GIL released;
//! the work runs on the caller's [`CpuPool`] (a pipeline's: `fb.Tuning(stage_threads=)`).
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};

use forebay_augment::half::{bf16, f16};
use forebay_augment::{Planes, Pool};
use forebay_core::Region;
use forebay_gpu::pinned::PinnedRegion;
use forebay_plan::augment::{
    GeoOp, Role, dense, intrinsics_maps, point_maps, point_perm, warp_flags, warp_params,
};
use forebay_runtime::device::{DType, Imported, Memory};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::engine::Values;

use crate::engine::{HostTensor, import_array};

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn value_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A host array imported through DLPack (kept alive while its slices are read).
struct HostArray {
    imp: Imported,
}

// SAFETY: shared references only read the view (plain data) and the host memory it describes; the
// managed tensor itself is released once, by the owner's drop.
unsafe impl Sync for HostArray {}

impl HostArray {
    /// Import `obj` (a host DLPack array: NumPy, CPU PyTorch, HostTensor).
    fn import(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Self> {
        let imp = import_array(obj, None)?;
        let v = &imp.view;
        if v.memory != Memory::Host {
            return Err(value_err(format!(
                "{what}: a host array expected (NumPy, CPU PyTorch), got one on {:?}",
                v.memory
            )));
        }
        if v.strides.iter().any(|&s| s < 0) {
            return Err(value_err(format!(
                "{what}: negative strides {:?}: pass a contiguous copy",
                v.strides
            )));
        }
        Ok(HostArray { imp })
    }

    fn dtype(&self) -> DType {
        self.imp.view.dtype
    }

    fn shape(&self) -> Vec<usize> {
        self.imp.view.shape.iter().map(|&d| d as usize).collect()
    }

    fn strides(&self) -> Vec<usize> {
        self.imp.view.strides.iter().map(|&d| d as usize).collect()
    }

    /// The elements the strides reach, as `T` (the array's dtype must have T's size).
    fn slice<T: Copy>(&self) -> &[T] {
        let v = &self.imp.view;
        assert_eq!(v.dtype.size(), std::mem::size_of::<T>(), "element size");
        if v.shape.contains(&0) {
            return &[];
        }
        let span = 1 + v
            .shape
            .iter()
            .zip(&v.strides)
            .map(|(&d, &s)| (d - 1) as usize * s as usize)
            .sum::<usize>();
        // SAFETY: the producer keeps `span` elements from `ptr` (its shape and strides) alive
        // while `imp` owns the managed tensor (until drop); they are host memory (checked in
        // import) and only read here. (The caller must not write the array during the call.)
        unsafe { std::slice::from_raw_parts(v.ptr as *const T, span) }
    }

    /// The array read as [N, C, H, W] from `dims` (its own dims merged / split by the caller)
    /// with the matching element `strides`.
    fn planes<T: Copy>(&self, dims: [usize; 4], strides: [usize; 4]) -> PyResult<Planes<'_, T>> {
        Planes::new(self.slice::<T>(), dims, strides).map_err(value_err)
    }

    /// The elements in row-major order (a copy when strided).
    fn contiguous<T: Copy + Default>(&self) -> Vec<T> {
        let (shape, strides) = (self.shape(), self.strides());
        let src = self.slice::<T>();
        let n: usize = shape.iter().product();
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        let mut idx = vec![0usize; shape.len()];
        for _ in 0..n {
            out.push(
                src[idx
                    .iter()
                    .zip(&strides)
                    .map(|(&i, &s)| i * s)
                    .sum::<usize>()],
            );
            for d in (0..shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }
}

/// Recycled output regions: a HostTensor's region comes back here when the tensor (and every
/// array viewing it) is gone, so steady-state batches reuse memory instead of faulting in fresh
/// pages.
struct Regions {
    tx: SyncSender<Arc<PinnedRegion>>,
    rx: Mutex<Receiver<Arc<PinnedRegion>>>,
}

impl Regions {
    fn new() -> Self {
        let (tx, rx) = sync_channel(8);
        Regions {
            tx,
            rx: Mutex::new(rx),
        }
    }

    /// A HostTensor of `shape` / `dtype` and its memory, to write (uninitialised contents: the
    /// stage writes every element).
    fn alloc(&self, shape: Vec<i64>, dtype: DType) -> PyResult<(HostTensor, OutBuf)> {
        let n = shape.iter().product::<i64>().max(0) as usize;
        let bytes = n * dtype.size();
        let region = {
            // The free regions, the best fit taken and the others put back: a stage with outputs of
            // several sizes (mixup's images and targets) keeps a region for each.
            let rx = self.rx.lock().unwrap();
            let mut free: Vec<Arc<PinnedRegion>> =
                std::iter::from_fn(|| rx.try_recv().ok()).collect();
            let fit = free
                .iter()
                .enumerate()
                .filter(|(_, r)| r.len() >= bytes && r.len() <= 2 * bytes.max(1))
                .min_by_key(|(_, r)| r.len())
                .map(|(i, _)| i);
            let pick = fit.map(|i| free.swap_remove(i));
            for r in free {
                let _ = self.tx.try_send(r); // (drained just now: room for each)
            }
            pick
        }
        .unwrap_or_else(|| Arc::new(PinnedRegion::host(bytes)));
        let ptr = region.as_ptr();
        let t = forebay_runtime::device::HostTensor::new(
            region,
            0,
            Some(self.tx.clone()),
            shape,
            dtype,
        )
        .map_err(err)?;
        Ok((HostTensor::from(t), OutBuf { ptr, len: bytes }))
    }
}

/// A new HostTensor's memory while the stage writes it (Regions::alloc): nothing else references
/// it until the tensor is handed to Python, after the stage returned.
struct OutBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is written by one stage call at a time (its owner's); the tensor holding the
// memory is not handed out before then.
unsafe impl Send for OutBuf {}

impl OutBuf {
    /// The memory as `T` elements (alignment asserted: regions are GRANULE-aligned).
    fn elems<T: Copy>(&mut self) -> &mut [T] {
        assert_eq!(
            self.ptr as usize % std::mem::align_of::<T>(),
            0,
            "region alignment"
        );
        // SAFETY: the region holds `len` bytes from `ptr` (Regions::alloc), aligned for T
        // (checked), uniquely borrowed through `&mut self`; every T here (integers, floats, half
        // floats) is valid for any bit pattern.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.cast::<T>(),
                self.len / std::mem::size_of::<T>(),
            )
        }
    }
}

/// A [B, T, C, H, W] or [N, C, H, W] host array as [images, C, H, W] (clips merge B and T);
/// (planes dims, strides, frames, video).
fn images_of(a: &HostArray, what: &str) -> PyResult<([usize; 4], [usize; 4], usize, bool)> {
    let (sh, st) = (a.shape(), a.strides());
    match sh.len() {
        4 => Ok((
            [sh[0], sh[1], sh[2], sh[3]],
            [st[0], st[1], st[2], st[3]],
            1,
            false,
        )),
        5 if st[0] == sh[1] * st[1] || sh[1] == 1 => Ok((
            [sh[0] * sh[1], sh[2], sh[3], sh[4]],
            [st[1], st[2], st[3], st[4]],
            sh[1],
            true,
        )),
        _ => Err(value_err(format!(
            "{what}: [N, C, H, W] or clips [B, T, C, H, W] (B, T merging) expected, got {sh:?} (strides {st:?})"
        ))),
    }
}

fn parse_dtype(s: &str) -> PyResult<DType> {
    DType::parse(s).map_err(value_err)
}

// ---------------------------------------------------------------------------------------------
// The worker pool.

/// Worker threads the CPU stages run on (a rayon pool of its own: a pipeline's, sized by
/// `fb.Tuning(stage_threads=)`); the executors' `run` takes one per call.
#[pyclass(module = "forebay._forebay", frozen)]
pub struct CpuPool(Pool);

#[pymethods]
impl CpuPool {
    #[new]
    fn new(threads: usize) -> PyResult<Self> {
        Pool::new(threads).map(CpuPool).map_err(err)
    }

    /// The pool's worker threads.
    #[getter]
    fn threads(&self) -> usize {
        self.0.threads()
    }

    fn __repr__(&self) -> String {
        format!("CpuPool(threads={})", self.0.threads())
    }
}

// ---------------------------------------------------------------------------------------------
// Augment (forebay.augment.fused on host batches).

/// forebay.augment.fused's work on the CPU: one call per batch and column, the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct CpuAugmentExec {
    spec: forebay_augment::augment::AugmentSpec,
    out: DType,
    regions: Regions,
}

#[pymethods]
impl CpuAugmentExec {
    #[new]
    #[pyo3(signature = (geo, aug, *, out_dtype="float32", ra=None))]
    fn new(
        geo: Vec<GeoOp>,
        aug: forebay_plan::augment::AugSpec,
        out_dtype: &str,
        ra: Option<forebay_plan::augment::RaSpec>,
    ) -> PyResult<Self> {
        let out = parse_dtype(out_dtype)?;
        if !matches!(out, DType::U8 | DType::F32 | DType::BF16 | DType::F16) {
            return Err(value_err(format!(
                "augment output dtype: uint8, float32, bfloat16 or float16, got {out_dtype}"
            )));
        }
        if out == DType::U8 && aug.normalize.is_some() {
            return Err(value_err(
                "augment: Normalize produces signed floats and cannot output uint8",
            ));
        }
        Ok(CpuAugmentExec {
            spec: forebay_augment::augment::AugmentSpec { geo, aug, ra },
            out,
            regions: Regions::new(),
        })
    }

    /// (ch, cw) of the output for an (h, w) input.
    fn out_size(&self, h: u32, w: u32) -> (u32, u32) {
        self.spec.out_size(h, w)
    }

    /// Augment `x` (a host array: uint8 [draws x frames, 3, H, W] or clips [draws, T, 3,
    /// H, W], any non-negative strides) for column `column`; `occlude`: fill Occlude's boxes (when
    /// the stage has one) last. Returns the output HostTensor ([images, 3, ch, cw], clips [B, T,
    /// 3, ch, cw]; one channel with Grayscale) of the executor's dtype. The work runs on `pool`.
    #[pyo3(signature = (x, frames, draws, column, occlude, rows=1, *, pool))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        frames: u32,
        draws: Values<i64>,
        column: u32,
        occlude: bool,
        rows: usize,
        pool: &Bound<'_, CpuPool>,
    ) -> PyResult<HostTensor> {
        let Values(draws) = draws;
        let pool = pool.get();
        let a = HostArray::import(x, "augment")?;
        if !matches!(a.dtype(), DType::U8 | DType::F32) {
            return Err(value_err(format!(
                "augment: uint8 images, or float32 images in [0, 1], expected, got {}",
                a.dtype().name()
            )));
        }
        let (dims, strides, t, video) = images_of(&a, "augment")?;
        let frames = if video { t } else { frames.max(1) as usize };
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        let (ch, cw) = self.spec.out_size(dims[2] as u32, dims[3] as u32);
        let channels = self.spec.aug.channels() as i64;
        let sh = a.shape();
        let shape: Vec<i64> = if video {
            vec![sh[0] as i64, sh[1] as i64, channels, ch as i64, cw as i64]
        } else {
            vec![dims[0] as i64, channels, ch as i64, cw as i64]
        };
        macro_rules! go {
            ($i:ty, $t:ty) => {{
                let x = a.planes::<$i>(dims, strides)?;
                let (tensor, mut ob) = self.regions.alloc(shape, self.out)?;
                let out = ob.elems::<$t>();
                py.detach(|| {
                    pool.0
                        .install(|| self.spec.run(x, frames, &keys, column, occlude, rows, out))
                })
                .map_err(value_err)?;
                Ok(tensor)
            }};
        }
        match (a.dtype(), self.out) {
            (DType::U8, DType::U8) => go!(u8, u8),
            (DType::U8, DType::BF16) => go!(u8, bf16),
            (DType::U8, DType::F16) => go!(u8, f16),
            (DType::U8, _) => go!(u8, f32),
            (_, DType::U8) => go!(f32, u8),
            (_, DType::BF16) => go!(f32, bf16),
            (_, DType::F16) => go!(f32, f16),
            _ => go!(f32, f32),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Geometric targets (forebay.geometric.apply on host batches).

/// forebay.geometric.apply's work on the CPU: the draws and every target, one call per batch, the
/// GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct CpuGeometricExec {
    geo: forebay_augment::geometric::Geometric,
    regions: Regions,
}

impl CpuGeometricExec {
    /// GeometricExec::batch_spec's work, run: each target through its kernel's CPU port.
    fn run_targets(
        &self,
        targets: &[(Role, HostArray)],
        draws: &[u64],
        size: Option<(u32, u32)>,
        params: Option<forebay_plan::augment::GeoParams>,
    ) -> Result<Vec<HostTensor>, String> {
        use forebay_augment::geometric as cg;
        let n = draws.len() as i64;
        let dense_role = |r: Role| {
            matches!(
                r,
                Role::Image | Role::Mask | Role::Depth | Role::VectorField
            )
        };
        let mut layouts = Vec::with_capacity(targets.len());
        let mut hw: Option<(i64, i64)> = size.map(|(h, w)| (h as i64, w as i64));
        for (role, a) in targets {
            if dense_role(*role) {
                let v = &a.imp.view;
                let d = dense(&v.shape, &v.strides, *role, n)?;
                let (h, w) = (d.dims[2], d.dims[3]);
                match hw {
                    Some(s) if s != (h, w) => {
                        return Err(format!(
                            "geometric: {role:?} is {h} x {w}, other targets {} x {}",
                            s.0, s.1
                        ));
                    }
                    _ => hw = Some((h, w)),
                }
                layouts.push(Some(d));
            } else {
                layouts.push(None);
            }
        }
        let g = match params {
            Some(g) if g.inv.len() == n as usize => g,
            Some(g) => return Err(format!("geometric: {} maps for {n} samples", g.inv.len())),
            None => {
                let (h, w) = hw.ok_or(
                    "geometric: no image / mask / depth / vector_field target and no size",
                )?;
                self.geo.params(draws, h as u32, w as u32)?
            }
        };
        let (ch, cw) = (g.ch as i64, g.cw as i64);
        let alloc =
            |shape: Vec<i64>, dt: DType| self.regions.alloc(shape, dt).map_err(|e| e.to_string());
        let mut outs = Vec::with_capacity(targets.len());
        for ((role, a), lay) in targets.iter().zip(&layouts) {
            let dt = a.dtype();
            match (role, lay) {
                (_, Some(d)) => {
                    let (shape, ost) = d.output(ch, cw);
                    let prm = warp_params(&g, *role, d.dims[1], d.frames as usize, dt == DType::U8);
                    let flags = warp_flags(&g, *role);
                    let dims = d.dims.map(|v| v as usize);
                    let st = d.strides.map(|v| v as usize);
                    let ost = ost.map(|v| v as usize);
                    let size = (ch as usize, cw as usize);
                    let (t, mut bytes) = alloc(shape, dt)?;
                    macro_rules! go {
                        ($t:ty) => {{
                            let x = Planes::new(a.slice::<$t>(), dims, st)?;
                            cg::warp::<$t>(x, &prm, flags, size, bytes.elems(), ost)?
                        }};
                    }
                    match dt {
                        DType::U8 | DType::Bool => go!(u8),
                        DType::U16 => go!(u16),
                        DType::I16 => go!(i16),
                        DType::I32 => go!(i32),
                        DType::I64 => go!(i64),
                        DType::F16 => go!(f16),
                        DType::BF16 => go!(bf16),
                        DType::F32 => go!(f32),
                        other => {
                            return Err(format!(
                                "geometric: dense targets of {} are not supported",
                                other.name()
                            ));
                        }
                    }
                    outs.push(t);
                }
                (Role::Points | Role::PointsIndex | Role::Boxes, None) => {
                    let sh = &a.imp.view.shape;
                    let dd = *sh.last().unwrap_or(&0);
                    let rows: i64 = sh.iter().product::<i64>() / dd.max(1);
                    if !(dt == DType::F32
                        && sh.first() == Some(&n)
                        && sh.len() >= 2
                        && dd >= if *role == Role::Boxes { 4 } else { 2 })
                    {
                        return Err(format!(
                            "geometric: {role:?}: float32 [samples, ..., D] views, got {} {sh:?}",
                            dt.name()
                        ));
                    }
                    let src = a.contiguous::<f32>();
                    let maps = point_maps(&g, *role);
                    let (t, mut bytes) = alloc(sh.clone(), DType::F32)?;
                    let out = bytes.elems::<f32>();
                    let (per, d) = ((rows / n.max(1)) as usize, dd as usize);
                    if *role == Role::Boxes {
                        cg::boxes(&src, &maps, per, d, out);
                    } else {
                        let k = sh[sh.len() - 2];
                        let (perm, flip) = point_perm(&self.geo.pairs, k, &g)?;
                        cg::points(&src, &maps, &flip, &perm, per, k as usize, d, out);
                    }
                    outs.push(t);
                }
                (Role::Intrinsics, None) => {
                    let sh = &a.imp.view.shape;
                    if !(matches!(dt, DType::F32 | DType::F64) && *sh == [n, 3, 3]) {
                        return Err(format!(
                            "geometric: Intrinsics: float32 / float64 [samples, 3, 3], got {} {sh:?}",
                            dt.name()
                        ));
                    }
                    let maps = intrinsics_maps(&g);
                    let (t, mut bytes) = alloc(sh.clone(), dt)?;
                    if dt == DType::F64 {
                        cg::intrinsics(&a.contiguous::<f64>(), &maps, bytes.elems());
                    } else {
                        cg::intrinsics(&a.contiguous::<f32>(), &maps, bytes.elems());
                    }
                    outs.push(t);
                }
                (r, None) => return Err(format!("geometric: role {r:?} is not a target role")),
            }
        }
        Ok(outs)
    }
}

#[pymethods]
impl CpuGeometricExec {
    #[new]
    fn new(geo: Vec<GeoOp>) -> PyResult<Self> {
        Ok(CpuGeometricExec {
            geo: forebay_augment::geometric::Geometric::new(geo),
            regions: Regions::new(),
        })
    }

    /// The output size (ch, cw) for an h x w input.
    fn out_size(&self, h: u32, w: u32) -> PyResult<(u32, u32)> {
        self.geo.out_size(h, w).map_err(value_err)
    }

    /// Transform `targets` ([(Role, array)]: host arrays) of a batch with draw keys `draws` (an int64
    /// array); `size`: the input (H, W) when no image-like target gives it. Returns one
    /// HostTensor per target, in order: dense targets in their input's layout with H, W replaced (clips [B, T, ...] share
    /// their sample's draw), points / boxes float32, intrinsics in their dtype. The work runs on
    /// `pool`. `crops`, `flips` and `out` apply a decoder's crops instead of the executor's draws,
    /// as `GeometricExec.run` takes them.
    #[pyo3(signature = (targets, draws, size=None, *, pool, crops=None, flips=None, out=None))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        targets: Vec<(Role, Bound<'_, PyAny>)>,
        draws: Values<i64>,
        size: Option<(u32, u32)>,
        pool: &Bound<'_, CpuPool>,
        crops: Option<Bound<'_, PyAny>>,
        flips: Option<Bound<'_, PyAny>>,
        out: Option<(u32, u32)>,
    ) -> PyResult<Vec<HostTensor>> {
        let Values(draws) = draws;
        let params = crate::engine::crop_maps(crops.as_ref(), flips.as_ref(), out)?;
        let pool = pool.get();
        let arrays = targets
            .iter()
            .map(|(r, a)| Ok((*r, HostArray::import(a, "geometric")?)))
            .collect::<PyResult<Vec<_>>>()?;
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        py.detach(|| {
            pool.0
                .install(|| self.run_targets(&arrays, &keys, size, params))
        })
        .map_err(value_err)
    }
}

/// The elements of `a` in row-major order: borrowed when contiguous, else copied.
fn row_major<T: Copy + Default>(a: &HostArray) -> std::borrow::Cow<'_, [T]> {
    let v = &a.imp.view;
    if v.is_contiguous() {
        std::borrow::Cow::Borrowed(a.slice::<T>())
    } else {
        std::borrow::Cow::Owned(a.contiguous::<T>())
    }
}

// ---------------------------------------------------------------------------------------------
// Mixup / CutMix (forebay.mixup.apply on host batches).

/// forebay.mixup.apply's work on the CPU: the draws, the mix and the soft targets, one call per
/// batch, the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct CpuMixupExec {
    spec: forebay_plan::augment::MixupSpec,
    regions: Regions,
}

#[pymethods]
impl CpuMixupExec {
    #[new]
    fn new(spec: forebay_plan::augment::MixupSpec) -> PyResult<Self> {
        Ok(CpuMixupExec {
            spec,
            regions: Regions::new(),
        })
    }

    /// Mix `x` (a host array: float32 / bfloat16 / float16 [B, (T,) C, H, W]) with partner
    /// B - 1 - i and make the soft targets of `labels` ([B] class ids): (mixed images, targets
    /// float32 [B, num_classes]) as HostTensors. The work runs on `pool`.
    #[pyo3(signature = (x, labels, draws, *, pool))]
    fn run(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        labels: Values<i64>,
        draws: Values<i64>,
        pool: &Bound<'_, CpuPool>,
    ) -> PyResult<(HostTensor, HostTensor)> {
        let Values(labels) = labels;
        let Values(draws) = draws;
        let pool = pool.get();
        let a = HostArray::import(x, "mixup")?;
        let sh = a.shape();
        let dt = a.dtype();
        if !matches!(dt, DType::F32 | DType::BF16 | DType::F16) || !(4..=5).contains(&sh.len()) {
            return Err(value_err(format!(
                "mixup: float32 / bfloat16 / float16 images [B, (T,) C, H, W], got {} {sh:?}",
                dt.name()
            )));
        }
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        if keys.len() != sh[0] {
            return Err(value_err(format!(
                "mixup: {} images for {} draw keys",
                sh[0],
                keys.len()
            )));
        }
        let hw = (sh[sh.len() - 2], sh[sh.len() - 1]);
        let c = self.spec.num_classes as i64;
        let (tt, mut tb) = self.regions.alloc(vec![sh[0] as i64, c], DType::F32)?;
        let targets = tb.elems::<f32>();
        let shape: Vec<i64> = sh.iter().map(|&d| d as i64).collect();
        macro_rules! go {
            ($t:ty) => {{
                let (tx, mut ob) = self.regions.alloc(shape, dt)?;
                let out = ob.elems::<$t>();
                let xs = row_major::<$t>(&a);
                py.detach(|| {
                    pool.0.install(|| {
                        forebay_augment::mixup::run(
                            &self.spec, &keys, &xs, hw, &labels, out, targets,
                        )
                    })
                })
                .map_err(value_err)?;
                Ok((tx, tt))
            }};
        }
        match dt {
            DType::BF16 => go!(bf16),
            DType::F16 => go!(f16),
            _ => go!(f32),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Normalize for forebay.Pixels other than 8-bit RGB (forebay.pixels.PixelNormalize on host batches).

/// forebay.pixels' normalisation on the CPU: out = (x * scale - mean[c]) * istd[c], float32, for a host
/// [B, C, H, W] uint8 / uint16 / float32 array (the pixel_normalize kernel's arithmetic).
#[pyclass(module = "forebay._forebay")]
pub struct CpuPixelNormalize {
    mean: Vec<f32>,
    istd: Vec<f32>,
    scale: f32,
    regions: Regions,
}

#[pymethods]
impl CpuPixelNormalize {
    #[new]
    fn new(mean: Vec<f32>, istd: Vec<f32>, scale: f32) -> PyResult<Self> {
        if mean.len() != istd.len() || mean.is_empty() {
            return Err(value_err(
                "pixel normalize: one mean and one 1 / std per channel",
            ));
        }
        Ok(CpuPixelNormalize {
            mean,
            istd,
            scale,
            regions: Regions::new(),
        })
    }

    /// Normalise `x` (a host array [B, C, H, W]) into a new float32 HostTensor; the work runs on `pool`.
    #[pyo3(signature = (x, *, pool))]
    fn run(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        pool: &Bound<'_, CpuPool>,
    ) -> PyResult<HostTensor> {
        use rayon::prelude::*;
        let pool = pool.get();
        let a = HostArray::import(x, "pixel normalize")?;
        let sh = a.shape();
        let dt = a.dtype();
        if sh.len() != 4
            || sh[1] != self.mean.len()
            || !matches!(dt, DType::U8 | DType::U16 | DType::F32)
        {
            return Err(value_err(format!(
                "pixel normalize: uint8 / uint16 / float32 [B, {}, H, W], got {} {sh:?}",
                self.mean.len(),
                dt.name()
            )));
        }
        let (c, hw) = (sh[1], sh[2] * sh[3]);
        let shape: Vec<i64> = sh.iter().map(|&d| d as i64).collect();
        let (t, mut ob) = self.regions.alloc(shape, DType::F32)?;
        let out = ob.elems::<f32>();
        let (mean, istd, scale) = (&self.mean, &self.istd, self.scale);
        macro_rules! go {
            ($t:ty) => {{
                let xs = row_major::<$t>(&a);
                py.detach(|| {
                    pool.0.install(|| {
                        out.par_chunks_mut(hw)
                            .zip(xs.par_chunks(hw))
                            .enumerate()
                            .for_each(|(bc, (o, x))| {
                                let (m, s) = (mean[bc % c], istd[bc % c]);
                                for (o, &v) in o.iter_mut().zip(x) {
                                    *o = (v as f32 * scale - m) * s;
                                }
                            })
                    })
                });
            }};
        }
        match dt {
            DType::U8 => go!(u8),
            DType::U16 => go!(u16),
            _ => go!(f32),
        }
        Ok(t)
    }
}

// ---------------------------------------------------------------------------------------------
// Mosaic (forebay.mosaic.apply on host batches).

/// (images, the packed output boxes and classes: crate::augment::packed_boxes).
type MosaicOut<'py> = (HostTensor, crate::augment::PackedBoxes<'py>);

/// forebay.mosaic.apply's work on the CPU: the tables (forebay_plan::augment::mosaic_tables) and
/// the composition, one call per batch, the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct CpuMosaicExec {
    spec: forebay_plan::augment::MosaicSpec,
    regions: Regions,
}

#[pymethods]
impl CpuMosaicExec {
    #[new]
    fn new(spec: forebay_plan::augment::MosaicSpec) -> PyResult<Self> {
        Ok(CpuMosaicExec {
            spec,
            regions: Regions::new(),
        })
    }

    /// The mosaics of `images` (a host array: uint8 [B, 3, s, s]), with per image content
    /// `sizes` (h, w), xyxy `boxes` (flat) and `cls`: the images HostTensor and the output boxes and classes
    /// packed (crate::augment::packed_boxes). The work runs on `pool`.
    #[pyo3(signature = (images, draws, sizes, boxes, cls, *, pool))]
    #[allow(clippy::too_many_arguments)]
    fn run<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        draws: Values<i64>,
        sizes: Values<i64>,
        boxes: Vec<Values<f64>>,
        cls: Vec<Values<i64>>,
        pool: &Bound<'py, CpuPool>,
    ) -> PyResult<MosaicOut<'py>> {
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
        let pool = pool.get();
        let a = HostArray::import(images, "mosaic")?;
        let s = self.spec.imgsz as usize;
        let sh = a.shape();
        if a.dtype() != DType::U8 || sh.len() != 4 || sh[1..] != [3, s, s] {
            return Err(value_err(format!(
                "mosaic: uint8 images [B, 3, {s}, {s}] expected, got {} {sh:?}",
                a.dtype().name()
            )));
        }
        let keys: Vec<u64> = draws.iter().map(|&d| d as u64).collect();
        let (t, mut ob) = self
            .regions
            .alloc(sh.iter().map(|&d| d as i64).collect(), DType::U8)?;
        let out = ob.elems::<u8>();
        let img = row_major::<u8>(&a);
        let tables = py
            .detach(|| {
                let tb =
                    forebay_plan::augment::mosaic_tables(&self.spec, &keys, &sizes, &boxes, &cls)?;
                let fill = self.spec.fill as f32;
                pool.0.install(|| {
                    forebay_augment::mosaic::compose(
                        &img,
                        &tb,
                        s,
                        fill,
                        self.spec.hsv.is_some(),
                        out,
                    )
                })?;
                Ok::<_, String>(tb)
            })
            .map_err(value_err)?;
        Ok((
            t,
            crate::augment::packed_boxes(py, &tables.boxes, &tables.cls),
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Landmark heatmaps (forebay.heatmap.apply on host batches).

/// forebay.heatmap.apply's work on the CPU, one call per batch, the GIL released.
#[pyclass(module = "forebay._forebay")]
pub struct CpuHeatmapExec {
    spec: forebay_augment::heatmap::HeatmapSpec,
    regions: Regions,
}

#[pymethods]
impl CpuHeatmapExec {
    /// `nbr`: per point (previous, next) contour neighbour (-1 none); `size` the image (H, W),
    /// `out` the maps' (OH, OW); `shift` subtracted from the points.
    #[new]
    #[pyo3(signature = (nbr, size, out, sigma, radius, along, snap, shift))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        nbr: Vec<(i32, i32)>,
        size: (usize, usize),
        out: (usize, usize),
        sigma: f64,
        radius: f64,
        along: f64,
        snap: bool,
        shift: f64,
    ) -> PyResult<Self> {
        Ok(CpuHeatmapExec {
            spec: forebay_augment::heatmap::HeatmapSpec {
                nbr: nbr.into_iter().map(|(a, b)| [a, b]).collect(),
                size,
                out,
                sigma: sigma as f32,
                radius: radius as f32,
                along: along as f32,
                snap,
                shift: shift as f32,
            },
            regions: Regions::new(),
        })
    }

    /// The heatmaps of `points` (a host array: float32 [..., K, 2]): float32 [..., K, OH, OW].
    /// The work runs on `pool`.
    #[pyo3(signature = (points, *, pool))]
    fn run(
        &self,
        py: Python<'_>,
        points: &Bound<'_, PyAny>,
        pool: &Bound<'_, CpuPool>,
    ) -> PyResult<HostTensor> {
        let pool = pool.get();
        let a = HostArray::import(points, "heatmaps")?;
        let sh = a.shape();
        let k = self.spec.nbr.len();
        if a.dtype() != DType::F32 || sh.len() < 2 || sh[sh.len() - 1] != 2 || sh[sh.len() - 2] != k
        {
            return Err(value_err(format!(
                "Heatmaps: points float32 [..., {k}, 2], got {} {sh:?}",
                a.dtype().name()
            )));
        }
        let (oh, ow) = self.spec.out;
        let mut shape: Vec<i64> = sh[..sh.len() - 1].iter().map(|&d| d as i64).collect();
        shape.extend([oh as i64, ow as i64]);
        let (t, mut ob) = self.regions.alloc(shape, DType::F32)?;
        let out = ob.elems::<f32>();
        let pts = row_major::<f32>(&a);
        py.detach(|| {
            pool.0
                .install(|| forebay_augment::heatmap::run(&self.spec, &pts, out))
        })
        .map_err(value_err)?;
        Ok(t)
    }
}

/// Register the CPU stage classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CpuPool>()?;
    m.add_class::<CpuAugmentExec>()?;
    m.add_class::<CpuGeometricExec>()?;
    m.add_class::<CpuMixupExec>()?;
    m.add_class::<CpuPixelNormalize>()?;
    m.add_class::<CpuMosaicExec>()?;
    m.add_class::<CpuHeatmapExec>()?;
    Ok(())
}
