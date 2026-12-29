//! The fused augment stage run from Rust: per batch, the draws (forebay_plan::augment), one packed
//! parameter upload and the Triton kernels (forebay.kernels.augment through forebay_gpu::triton),
//! all on the caller's stream (PyTorch's current stream) with no Python in between. The Python
//! stage makes one call per batch and column (forebay.augment.fused uses it on CUDA; the
//! Triton-from-Python path stays as the reference).
//!
//! Parameter layout and kernel sequence are forebay.augment.fused's: the contrast means (MODE 0
//! partial sums + augment_mean) when a ColorJitter contrast is drawn, MODE 1 into the output (or a
//! float32 buffer when blurring, then two blur passes and augment_post).
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use forebay_gpu::triton;
use forebay_plan::augment::{
    AugFlag, AugSpec, GeoOp, RaKind, RaSpec, augment_params, geometric_params, ra_geo_matrix,
    randaugment_draws,
};
use forebay_plan::kernel::{Binding, KernelSpec, Launch, OutputSpec, Tables};

use crate::kernel_exec::KernelExec;
use crate::{Error, ExecResult as Result};
use forebay_runtime::device::{DType, DeviceTensor, Imported, Memory};

/// RandAugment's kernels (forebay.kernels.randaugment): histograms, LUTs, means, apply.
const RA: [&str; 4] = [
    "randaugment_hist",
    "randaugment_lut",
    "randaugment_mean",
    "randaugment_apply",
];

const BLOCK: u32 = 1024;

/// The augment kernels' variant suffix for an output dtype (uint8 / float32 / bfloat16 / float16).
fn dtype_suffix(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::U8 => "u8",
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        other => {
            return Err(Error::Other(format!(
                "augment output dtype: uint8, float32, bfloat16 or float16, got {other:?}"
            )));
        }
    })
}

/// The augment ops of a stage (normalised by the Python side).
#[derive(Clone, Debug)]
pub struct AugmentSpec {
    pub geo: Vec<GeoOp>,
    pub aug: AugSpec,
    /// Output element type: uint8, float32, bfloat16 or float16.
    pub out: DType,
    /// RandAugment, run first on the uint8 input (forebay.randaugment.apply_fused).
    pub ra: Option<RaSpec>,
}

pub struct AugmentExec {
    /// The shared executor: each batch's launches are a KernelSpec built from its draws.
    kx: KernelExec,
    ctx: Arc<CudaContext>,
    spec: AugmentSpec,
    /// The output dtype's kernel variant suffix.
    out: &'static str,
}

impl AugmentExec {
    /// The executor's CUDA stream (imports are ordered before it: DLPack's stream argument).
    pub fn stream(&self) -> &Arc<CudaStream> {
        self.kx.stream()
    }

    pub fn new(ctx: Arc<CudaContext>, spec: AugmentSpec) -> Result<Self> {
        ctx.bind_to_thread()?;
        let out = dtype_suffix(spec.out)?;
        if spec.out == DType::U8 && spec.aug.normalize.is_some() {
            return Err(Error::Other(
                "augment: Normalize produces signed floats and cannot output uint8".into(),
            ));
        }
        // (load every kernel the stage may launch on uint8 images now: a missing one fails here, not mid-epoch;
        // the few stages that read float32 images load theirs on the first batch)
        let mut names: Vec<String> = [
            "augment_main_part",
            "augment_main_f32",
            "augment_mean",
            "augment_blur",
        ]
        .map(String::from)
        .into();
        for k in [
            "augment_main",
            "augment_post",
            "augment_channel_mean",
            "augment_occlude",
        ] {
            names.push(format!("{k}_{out}"));
        }
        if spec.ra.is_some() {
            names.extend(RA.map(String::from));
        }
        for n in &names {
            triton::load(&ctx, n)?;
        }
        Ok(AugmentExec {
            kx: // (built-in kernels draw from the draw keys alone and bind no seed)
            KernelExec::new(ctx.clone(), 0)?,
            ctx,
            spec,
            out,
        })
    }

    /// Output (height, width) for an (h, w) input: the crop size, else the input's.
    pub fn out_size(&self, h: u32, w: u32) -> (u32, u32) {
        self.spec
            .geo
            .iter()
            .rev()
            .find_map(|o| match o {
                GeoOp::ScaleCrop { size, .. } => Some(*size),
                _ => None,
            })
            .unwrap_or((h, w))
    }

    /// Augment `x` (uint8, or float32 in [0, 1], [draws x `frames`, 3, h, w] or clips [draws, T, 3, h, w], any
    /// strides, on this executor's GPU), column `column`; with `occlude`, Occlude's boxes are filled
    /// last (a clip's frames share its boxes). Every `rows` draws in turn are one sample's. Returns the output [images, 3, ch, cw] (clips: [B, T,
    /// 3, ch, cw]; one channel with Grayscale) of the stage's dtype, ready on this executor's stream (consumers wait at export);
    /// `x` is released once the work read it.
    pub fn run(
        &mut self,
        x: Imported,
        frames: u32,
        draws: &[u64],
        column: u32,
        occlude: bool,
        rows: usize,
    ) -> Result<DeviceTensor> {
        let _span = forebay_core::trace::span(c"augment.run");
        self.ctx.bind_to_thread()?;
        let xv = &x.view;
        // Clips [B, T, 3, H, W]: one draw per clip, the images read as [B x T, 3, H, W].
        let video = xv.shape.len() == 5;
        let frames = if video {
            xv.shape[1] as u32
        } else {
            frames.max(1)
        };
        let n_img = draws.len() as i64 * frames as i64;
        let ok = xv.memory == Memory::Cuda(self.ctx.ordinal() as i32)
            && matches!(xv.dtype, DType::U8 | DType::F32)
            && if video {
                xv.shape[0] * xv.shape[1] == n_img && xv.shape[2] == 3
            } else {
                xv.shape.len() == 4 && xv.shape[0] == n_img && xv.shape[1] == 3
            };
        if !ok {
            return Err(Error::Other(format!(
                "augment: uint8 images, or float32 images in [0, 1], [{n_img}, 3, H, W] (or clips [B, T, 3, H, W]) on GPU {} expected, got {} {:?} on {:?}",
                self.ctx.ordinal(),
                xv.dtype.name(),
                xv.shape,
                xv.memory
            )));
        }
        let float = xv.dtype == DType::F32;
        if float && self.spec.ra.is_some() {
            return Err(Error::Other(
                "augment: RandAugment works on uint8 images, got float32".into(),
            ));
        }
        let nd = xv.shape.len();
        let (h, w) = (xv.shape[nd - 2] as u32, xv.shape[nd - 1] as u32);
        let (ch, cw) = self.out_size(h, w);
        let channels = self.spec.aug.channels() as i64;
        let shape = if video {
            vec![xv.shape[0], xv.shape[1], channels, ch as i64, cw as i64]
        } else {
            vec![n_img, channels, ch as i64, cw as i64]
        };
        let (spec, tables) =
            self.batch_spec(frames, h, w, draws, column, occlude, rows, &shape, float)?;
        let mut out = self.kx.run(&spec, vec![x], &tables.slices(), draws)?;
        Ok(out.remove(0))
    }

    /// One batch's launches (forebay.augment.fused's sequence): its draws as tables, the output
    /// (index 0) and the scratch buffers as outputs, the kernels in order.
    #[allow(clippy::too_many_arguments)]
    fn batch_spec(
        &self,
        frames: u32,
        h: u32,
        w: u32,
        draws: &[u64],
        column: u32,
        occlude: bool,
        rows: usize,
        shape: &[i64],
        float: bool,
    ) -> Result<(KernelSpec, Tables)> {
        let n = draws.len();
        let n_img = (n as u32) * frames.max(1);
        let sp = &self.spec;
        let g = if sp.geo.is_empty() {
            None
        } else {
            Some(geometric_params(&sp.geo, draws, h, w).map_err(Error::Other)?)
        };
        let (ch, cw) = g.as_ref().map_or((h, w), |g| (g.ch, g.cw));
        let a = augment_params(&sp.aug, draws, ch, cw, column, rows);
        // Flags (forebay.augment.fused's).
        let bit = |f: AugFlag| f as i32;
        let mut flags = 0i32;
        if let Some(g) = &g {
            flags |= bit(AugFlag::Geom);
            if g.affine {
                flags |= bit(AugFlag::Affine);
            }
        }
        if sp.aug.jitter.is_some() {
            flags |= bit(AugFlag::Cj);
        }
        if a.gray.iter().any(|&v| v) {
            flags |= bit(AugFlag::Gray);
        }
        if a.gamma.iter().any(|&v| v != 1.0) {
            flags |= bit(AugFlag::Gamma);
        }
        let blur = a.blur_on.iter().any(|&v| v);
        let solarize = a.solarize.iter().any(|&v| v <= 1.0);
        let noise = a.noise_alpha.iter().any(|&v| v > 0.0);
        let bgr = sp.aug.normalize.as_ref().is_some_and(|n| n.bgr);
        let ndist = sp.aug.noise.as_ref().map_or(0, |n| n.dist as i64);
        // The ops after the blur: in the main pass without one, in augment_post with one.
        let mut late = 0i32;
        if solarize {
            late |= bit(AugFlag::Solarize);
        }
        if noise {
            late |= bit(AugFlag::Noise);
        }
        if sp.aug.mono {
            late |= bit(AugFlag::Mono);
        }
        if sp.aug.normalize.is_some() {
            late |= bit(AugFlag::Norm);
        }
        if bgr {
            late |= bit(AugFlag::Bgr);
        }
        if sp.aug.erase.is_some() {
            late |= bit(AugFlag::Erase);
        }
        if sp
            .aug
            .erase
            .as_ref()
            .is_some_and(|e| e.mode == forebay_plan::augment::EraseMode::Pixel)
        {
            late |= bit(AugFlag::Epix);
        }
        // The draws as tables.
        let mut geo = vec![0f32; n * 15];
        if let Some(g) = &g {
            for i in 0..n {
                let (inv, ai) = (&g.inv[i], &g.affine_inv[i]);
                let row = &mut geo[i * 15..i * 15 + 15];
                let m = [
                    inv[0][0], inv[0][1], inv[0][2], inv[1][0], inv[1][1], inv[1][2],
                ];
                let am = [ai[0][0], ai[0][1], ai[0][2], ai[1][0], ai[1][1], ai[1][2]];
                for k in 0..6 {
                    row[k] = m[k] as f32;
                    row[6 + k] = am[k] as f32;
                }
                for c in 0..3 {
                    row[12 + c] = (g.fill[c] / 255.0) as f32;
                }
            }
        }
        let (mean, std) = sp
            .aug
            .normalize
            .as_ref()
            .map_or(([0.0; 3], [1.0; 3]), |n| (n.mean, n.std));
        let erase_value = sp
            .aug
            .erase
            .as_ref()
            .map_or([0.0; 3], |e| e.value.map(|v| v as f32));
        let mut tb = Tables::default();
        let t_geo = tb.put(&geo);
        let t_fac = tb.put(
            &a.cj_factors
                .iter()
                .flatten()
                .map(|&v| v as f32)
                .collect::<Vec<_>>(),
        );
        let t_ord = tb.put(&a.cj_order.iter().flatten().copied().collect::<Vec<i32>>());
        let t_gray = tb.put(&a.gray.iter().map(|&v| v as i32).collect::<Vec<_>>());
        let t_gam = tb.put(&a.gamma.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let t_box = tb.put(
            &a.erase
                .iter()
                .flatten()
                .map(|&v| v as i32)
                .collect::<Vec<_>>(),
        );
        let t_ev = tb.put(
            &a.erase_value
                .iter()
                .flatten()
                .map(|&v| v as f32)
                .collect::<Vec<_>>(),
        );
        let t_key = tb.put(&a.erase_key);
        let t_norm = tb.put(
            &mean
                .iter()
                .chain(&std)
                .chain(&erase_value)
                .copied()
                .collect::<Vec<f32>>(),
        );
        let t_on = tb.put(&a.blur_on.iter().map(|&v| v as i32).collect::<Vec<_>>());
        let t_sig = tb.put(&a.sigma.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let t_na = tb.put(&a.noise_alpha.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let t_nk = tb.put(&a.noise_key);
        let t_sol = tb.put(&a.solarize.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let t_ks = tb.put(&a.ksize);
        let mut ks = KernelSpec::default();
        let out = ks.output(OutputSpec::new(self.spec.out.name(), shape, false, true));
        let (t_img, nb_out) = (frames.max(1) as i64, (ch * cw).div_ceil(BLOCK));
        let (b_in, b_out) = (Binding::input, Binding::output);
        let (i32c, f32c, tab) = (Binding::int32, Binding::float32, Binding::table);
        // RandAugment, layer by layer (ping-pong in scratch; the input is never written).
        let mut src = b_in(0);
        if let Some(ra) = &sp.ra {
            let d = randaugment_draws(ra, draws);
            let t = frames.max(1) as usize;
            let t_fill = tb.put(&ra.fill);
            let bytes = n_img as i64 * 3 * (h * w) as i64;
            let bufs = [
                ks.output(OutputSpec::new("uint8", &[bytes], false, false)),
                ks.output(OutputSpec::new("uint8", &[bytes], false, false)),
            ];
            let lut = ks.output(OutputSpec::new(
                "uint8",
                &[n_img as i64 * 3 * 256],
                false,
                false,
            ));
            let rmean = ks.output(OutputSpec::new("int32", &[n_img as i64], false, false));
            let nb_in = (h * w).div_ceil(BLOCK);
            let mut li = 0usize;
            #[allow(clippy::needless_range_loop)] // (layer j of every sample's draws)
            for j in 0..ra.n as usize {
                let per = |i: usize| d[i / t][j];
                let imgs = n * t;
                if (0..imgs).all(|i| per(i).0.is_none()) {
                    continue; // (no image applies an op in this layer)
                }
                let ops: Vec<_> = (0..imgs).map(|i| per(i).0).collect();
                let args: Vec<f64> = (0..imgs).map(|i| per(i).1).collect();
                let kind: Vec<i32> = ops
                    .iter()
                    .map(|o| o.map_or(RaKind::Skip, |o| o.kind()) as i32)
                    .collect();
                let mut mats = vec![0f32; imgs * 6];
                for (i, o) in ops.iter().enumerate() {
                    if let Some(o) = o.filter(|o| o.kind() == RaKind::Geo) {
                        mats[i * 6..i * 6 + 6].copy_from_slice(
                            &ra_geo_matrix(o, args[i], w as f64, h as f64).map(|v| v as f32),
                        );
                    }
                }
                let need: Vec<i32> = ops
                    .iter()
                    .map(|o| o.is_some_and(|o| o.needs_hist()) as i32)
                    .collect();
                let codes: Vec<i32> = ops
                    .iter()
                    .map(|o| o.map_or(0, |o| o.lut() as i32))
                    .collect();
                let args32: Vec<f32> = args.iter().map(|&a| a as f32).collect();
                // (a zeroed histogram per layer)
                let hist = ks.output(OutputSpec::new(
                    "int32",
                    &[n_img as i64 * 4 * 256],
                    true,
                    false,
                ));
                if need.iter().any(|&v| v != 0) {
                    ks.launches.push(Launch::new(
                        RA[0],
                        vec![
                            src.clone(),
                            b_out(hist),
                            tab(tb.put(&need)),
                            i32c((h * w) as i64),
                        ],
                        [n_img, nb_in, 1],
                    ));
                }
                if kind.contains(&(RaKind::Lut as i32)) {
                    ks.launches.push(Launch::new(
                        RA[1],
                        vec![
                            b_out(hist),
                            tab(tb.put(&codes)),
                            tab(tb.put(&args)),
                            b_out(lut),
                        ],
                        [n_img, 3, 1],
                    ));
                }
                ks.launches.push(Launch::new(
                    RA[2],
                    vec![b_out(hist), b_out(rmean), i32c((h * w) as i64)],
                    [n_img, 1, 1],
                ));
                let dst = bufs[li % 2];
                ks.launches.push(Launch::new(
                    RA[3],
                    vec![
                        src.clone(),
                        b_out(dst),
                        tab(tb.put(&kind)),
                        tab(tb.put(&args32)),
                        b_out(rmean),
                        b_out(lut),
                        tab(tb.put(&mats)),
                        tab(t_fill),
                        i32c(h as i64),
                        i32c(w as i64),
                    ],
                    [n_img, nb_in, 1],
                ));
                src = b_out(dst);
                li += 1;
            }
        }
        let means = ks.output(OutputSpec::new("float32", &[n_img as i64], true, false));
        // (the variants that read float32 images)
        let kernel = if float {
            "augment_main_float"
        } else {
            "augment_main"
        };
        let main = |src: Binding, dst: Binding, part: Binding, f: i32, (h, w): (u32, u32)| {
            vec![
                src,
                dst,
                part,
                b_out(means),
                tab(t_geo),
                tab(t_fac),
                tab(t_ord),
                tab(t_gray),
                tab(t_gam),
                tab(t_box),
                tab(t_norm),
                tab(t_ev),
                tab(t_key),
                tab(t_na),
                tab(t_nk),
                tab(t_sol),
                i32c(h as i64),
                i32c(w as i64),
                i32c(ch as i64),
                i32c(cw as i64),
                i32c(t_img),
                i32c(nb_out as i64),
                i32c(f as i64),
                i32c(ndist),
            ]
        };
        let contrast = sp.aug.jitter.is_some() && a.cj_order.iter().flatten().any(|&c| c == 1);
        let (mut kernel, mut size) = (kernel, (h, w));
        let geom = bit(AugFlag::Geom) | bit(AugFlag::Affine);
        if contrast && flags & geom != 0 {
            // Two passes read the images: they are resampled once, before both.
            let plane = n_img as i64 * 3 * (ch * cw) as i64;
            let sampled = ks.output(OutputSpec::new("float32", &[plane], false, false));
            ks.launches.push(Launch::new(
                &format!("{kernel}_f32"),
                main(src, b_out(sampled), b_out(means), flags & geom, size),
                [n_img, nb_out, 1],
            ));
            flags &= !geom;
            (src, kernel, size) = (b_out(sampled), "augment_main_float", (ch, cw));
        }
        if contrast {
            // The contrast means: per-block partial sums, then summed in a fixed order.
            let part = ks.output(OutputSpec::new(
                "float32",
                &[n_img as i64 * nb_out as i64],
                false,
                false,
            ));
            ks.launches.push(Launch::new(
                &format!("{kernel}_part"),
                main(src.clone(), src.clone(), b_out(part), flags, size),
                [n_img, nb_out, 1],
            ));
            ks.launches.push(Launch::new(
                "augment_mean",
                vec![
                    b_out(part),
                    b_out(means),
                    i32c(nb_out as i64),
                    f32c(1.0 / (ch * cw) as f64),
                ],
                [n_img, 1, 1],
            ));
        }
        let main_out = format!("{kernel}_{}", self.out);
        if !blur {
            ks.launches.push(Launch::new(
                &main_out,
                main(src, b_out(out), b_out(means), flags | late, size),
                [n_img, nb_out, 1],
            ));
        } else {
            let plane = n_img as i64 * 3 * (ch * cw) as i64;
            let ta = ks.output(OutputSpec::new("float32", &[plane], false, false));
            let tbuf = ks.output(OutputSpec::new("float32", &[plane], false, false));
            let epix = late & bit(AugFlag::Epix);
            ks.launches.push(Launch::new(
                &format!("{kernel}_f32"),
                main(src, b_out(ta), b_out(means), flags | epix, size),
                [n_img, nb_out, 1],
            ));
            let k = a.ksize.iter().copied().max().unwrap_or(1) as i64;
            let boxed = sp.aug.box_blur.is_some() as i64;
            for (s, d, axis) in [(ta, tbuf, 0), (tbuf, ta, 1)] {
                ks.launches.push(Launch::new(
                    "augment_blur",
                    vec![
                        b_out(s),
                        b_out(d),
                        tab(t_on),
                        tab(t_sig),
                        tab(t_ks),
                        i32c(ch as i64),
                        i32c(cw as i64),
                        i32c(t_img),
                        i32c(axis),
                        i32c(k),
                        i32c(boxed),
                    ],
                    [n_img * 3, nb_out, 1],
                ));
            }
            ks.launches.push(Launch::new(
                &format!("augment_post_{}", self.out),
                vec![
                    b_out(ta),
                    b_out(out),
                    tab(t_box),
                    tab(t_norm),
                    tab(t_ev),
                    tab(t_key),
                    tab(t_na),
                    tab(t_nk),
                    tab(t_sol),
                    i32c(ch as i64),
                    i32c(cw as i64),
                    i32c(t_img),
                    i32c(late as i64),
                    i32c(ndist),
                ],
                [n_img, nb_out, 1],
            ));
        }
        // Occlude last: its boxes per image (a clip's frames repeat its sample's), filled with the
        // mean colour (measured on the output) or a constant.
        let m_boxes = a.occlude.first().map_or(0, |v| v.len());
        if occlude && a.occlude.iter().flatten().any(|b| b[2] > 0) {
            let t = frames.max(1) as usize;
            let bx: Vec<i64> = (0..n * t)
                .flat_map(|i| a.occlude[i / t].iter().flatten().copied())
                .collect();
            let plane = (ch * cw) as i64;
            let channels = sp.aug.channels();
            let fill = match sp.aug.occlude_fill() {
                Some(f) => {
                    let scale = if self.spec.out == DType::U8 {
                        255.0
                    } else {
                        1.0
                    };
                    tab(tb.put(
                        &(0..n_img)
                            .flat_map(|_| f.into_iter().take(channels).map(|x| x as f32 * scale))
                            .collect::<Vec<_>>(),
                    ))
                }
                None => {
                    let cm = ks.output(OutputSpec::new(
                        "float32",
                        &[n_img as i64 * channels as i64],
                        false,
                        false,
                    ));
                    ks.launches.push(Launch::new(
                        &format!("augment_channel_mean_{}", self.out),
                        vec![b_out(out), b_out(cm), i32c(plane)],
                        [n_img * channels as u32, 1, 1],
                    ));
                    b_out(cm)
                }
            };
            ks.launches.push(Launch::new(
                &format!("augment_occlude_{}", self.out),
                vec![
                    b_out(out),
                    fill,
                    tab(tb.put(&bx)),
                    i32c(m_boxes as i64),
                    i32c(channels as i64),
                    i32c(ch as i64),
                    i32c(cw as i64),
                    Binding::int64(channels as i64 * plane),
                    Binding::int64(plane),
                    Binding::int64(cw as i64),
                    Binding::int64(1),
                ],
                [n_img, nb_out, 1],
            ));
        }
        Ok((ks, tb))
    }
}
