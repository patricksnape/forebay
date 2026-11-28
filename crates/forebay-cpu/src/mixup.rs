//! Mixup / CutMix on the CPU (forebay.kernels.mixup: mixup_mix, mixup_targets) on the draws of
//! forebay_plan::augment::mixup_params: sample b mixes with its partner B - 1 - b.
use forebay_plan::augment::{MixupSpec, mixup_params};
use rayon::prelude::*;

use crate::simd::multiversion;
use crate::{FloatElem, Result};

/// One batch's mix: the images ([B, CT, H, W] contiguous) and the draws as the kernel's tables.
struct Mix<'a, T> {
    x: &'a [T],
    b: usize,
    /// H x W.
    plane: usize,
    w: usize,
    lam: Vec<f32>,
    cut: Vec<bool>,
    boxes: Vec<[i64; 4]>,
}

/// Mix `x` (float [B, CT, H, W], contiguous; CT channels x frames) into `out` (same shape) and
/// write the soft targets of `labels` ([B] class ids) into `targets` ([B, num_classes] float32).
/// Runs on the calling thread's rayon pool.
#[allow(clippy::too_many_arguments)]
pub fn run<T: FloatElem>(
    spec: &MixupSpec,
    seed: u64,
    positions: &[u64],
    x: &[T],
    (h, w): (usize, usize),
    labels: &[i64],
    out: &mut [T],
    targets: &mut [f32],
) -> Result<()> {
    let b = positions.len();
    let c = spec.num_classes as usize;
    if labels.len() != b || targets.len() != b * c || out.len() != x.len() || b == 0 {
        return Err(format!(
            "mixup: {b} samples, {} labels, {} target and {} / {} image elements",
            labels.len(),
            targets.len(),
            x.len(),
            out.len()
        ));
    }
    let p = mixup_params(spec, seed, positions, h as u32, w as u32)?;
    let lam: Vec<f32> = p.lam.iter().map(|&v| v as f32).collect();
    // Soft targets, in torch's float32 operation order (no fused multiply-add).
    let s = spec.label_smoothing;
    let (off, on) = ((s / c as f64) as f32, (1.0 - s + s / c as f64) as f32);
    for (i, row) in targets.chunks_exact_mut(c).enumerate() {
        let (lb, ya, yb) = (lam[i], labels[i], labels[b - 1 - i]);
        for (k, t) in row.iter_mut().enumerate() {
            let y1 = if k as i64 == ya { on } else { off };
            let y2 = if k as i64 == yb { on } else { off };
            *t = y1 * lb + y2 * (1.0 - lb);
        }
    }
    let m = Mix {
        x,
        b,
        plane: h * w,
        w,
        lam,
        cut: p.cutmix,
        boxes: p.boxes,
    };
    let per = x.len() / b;
    if per == 0 {
        return Ok(());
    }
    out.par_chunks_mut(per)
        .enumerate()
        .for_each(|(i, o)| mix_sample(&m, i, o));
    Ok(())
}

multiversion!(fn mix_sample[T: FloatElem](m: &Mix<'_, T>, i: usize, out: &mut [T]) => mix_body[T]);

/// Sample i: its partner inside a CutMix box, unchanged elsewhere for CutMix, else
/// x lam + partner (1 - lam) (the kernel's fused multiply-add).
#[inline(always)]
fn mix_body<T: FloatElem>(m: &Mix<'_, T>, i: usize, out: &mut [T]) {
    let per = out.len();
    let (a, p) = (
        &m.x[i * per..(i + 1) * per],
        &m.x[(m.b - 1 - i) * per..(m.b - i) * per],
    );
    let lb = m.lam[i];
    let ml = 1.0 - lb;
    if !m.cut[i] {
        for ((o, &v), &sv) in out.iter_mut().zip(a).zip(p) {
            *o = T::from_f32(lb.mul_add(v.to_f32(), sv.to_f32() * ml));
        }
        return;
    }
    out.copy_from_slice(a);
    let [yl, yh, xl, xh] = m.boxes[i];
    let rows = yl.max(0) as usize..(yh.max(0) as usize).min(m.plane / m.w.max(1));
    let cols = xl.max(0) as usize..(xh.max(0) as usize).min(m.w);
    if cols.is_empty() {
        return;
    }
    for c in 0..per / m.plane {
        for y in rows.clone() {
            let o = c * m.plane + y * m.w;
            out[o + cols.start..o + cols.end].copy_from_slice(&p[o + cols.start..o + cols.end]);
        }
    }
}
