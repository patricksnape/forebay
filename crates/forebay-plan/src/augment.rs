//! Augmentation draws (forebay.geometric.params / forebay.augment.params) in Rust: every per-sample
//! random parameter of the built-in augment ops, keyed by (draw key, op, k), so the
//! Python stage makes one call per batch instead of ~80 small numpy calls (3.7-10 ms of
//! GIL-holding host time per batch). Same draws as the Python reference: splitmix64 keyed
//! uniforms (bit-identical), numpy's rounding (half to even) and stable argsort; transcendental
//! functions can differ from numpy's by an ulp.
// (Per-sample loops index several parallel per-sample arrays.)
#![allow(clippy::needless_range_loop)]

/// splitmix64's finaliser.
pub fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The keyed draws' op ids: every built-in op draws uniform(draw, op, k) with its own id
/// and k < 256 (the key packs op << 8 | k). One table for Rust and the Python references
/// (forebay._forebay.DrawOp). ColorJitter's own-column draws use ColorJitter + 1000 x column.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum DrawOp {
    ScaleCrop = 1,
    HFlip = 2,
    VFlip = 3,
    Crop = 4,
    Affine = 5,
    ColorJitter = 16,
    Grayscale = 17,
    Gamma = 18,
    Blur = 19,
    Erase = 20,
    Occlude = 21,
    BoxBlur = 22,
    Noise = 23,
    Solarize = 24,
    /// Whether a sample's rows share their colour draws.
    Shared = 25,
    RandAugment = 32,
    /// Block masks of an image's patches ([`block_masks`]).
    BlockMask = 40,
    /// Mixup's decision, switch, box and Beta's X gamma.
    Mixup = 48,
    /// Beta's Y gamma.
    MixupBeta = 49,
    Mosaic = 56,
    /// Where a span of a row's audio starts ([`span_start`]).
    Span = 60,
}

/// U[0, 1) keyed by (draw key, op, k): forebay.random.uniform.
pub fn uniform(draw: u64, op: u32, k: u32) -> f64 {
    let key = (((op as u64) << 8) | k as u64).wrapping_mul(0x632B_E59B_D9B4_E019);
    let x = mix(draw ^ mix(key));
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Where a span `seconds` long starts in a row `duration` seconds long, in seconds from the row's start: a draw of the
/// sample's draw key, so every source of a sample cuts the same span. A row no longer than the span, or of unknown
/// duration (NaN), starts at 0.
pub fn span_start(draw: u64, duration: f64, seconds: f64) -> f64 {
    let room = duration - seconds;
    if room > 0.0 {
        uniform(draw, DrawOp::Span as u32, 0) * room
    } else {
        0.0
    }
}

/// Box-Muller of keyed uniforms (k, k + 1) of `op`.
pub fn normal(draw: u64, op: u32, k: u32) -> f64 {
    let u1 = uniform(draw, op, k).max(1e-300);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform(draw, op, k + 1)).cos()
}

/// A spec struct, defined once here and exposed to Python (forebay._forebay.<Name>, keyword-only
/// constructor) so both sides share one definition.
macro_rules! spec {
    ($(#[$m:meta])* $name:ident { $($(#[$fm:meta])* $f:ident: $t:ty),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Debug, PartialEq)]
        #[cfg_attr(
            feature = "python",
            pyo3::pyclass(frozen, get_all, from_py_object, module = "forebay._forebay")
        )]
        pub struct $name {
            $($(#[$fm])* pub $f: $t),*
        }

        #[cfg(feature = "python")]
        #[pyo3::pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (*, $($f),*))]
            #[allow(clippy::too_many_arguments)]
            fn py_new($($f: $t),*) -> Self {
                $name { $($f),* }
            }
        }
    };
}

pub(crate) use spec;

/// RandomErasing fills (Python: forebay._forebay.EraseMode; RandomErasing.mode names them).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum EraseMode {
    Const = 0,
    Rand = 1,
    Pixel = 2,
}

impl TryFrom<u8> for EraseMode {
    type Error = String;
    fn try_from(v: u8) -> Result<Self, String> {
        Ok(match v {
            0 => EraseMode::Const,
            1 => EraseMode::Rand,
            2 => EraseMode::Pixel,
            _ => return Err(format!("unknown erasing mode {v}")),
        })
    }
}

/// The fused augment kernels' runtime op switches (bits of their FLAGS argument; Python:
/// forebay._forebay.AugFlag, read by forebay.kernels.augment).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum AugFlag {
    Geom = 1,
    Affine = 2,
    Cj = 4,
    Gray = 8,
    Gamma = 16,
    Norm = 32,
    Erase = 64,
    Epix = 128,
    /// RandomNoise (after the blur, before Normalize).
    Noise = 256,
    /// Normalize's RGB -> BGR output order.
    Bgr = 512,
    /// Grayscale: one output channel (after RandomNoise, before Normalize).
    Mono = 1024,
    /// RandomSolarize (after the blur, before RandomNoise).
    Solarize = 2048,
}

/// geometric_warp's switches (Python: forebay._forebay.WarpFlag, read by forebay.kernels.geometric).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum WarpFlag {
    /// Nearest sampling (masks); bilinear otherwise.
    Nearest = 1,
    /// Channels 0-1 are a vector field: through the forward linear map.
    Vector = 2,
    /// Pixels from outside the pre-affine image take the fill.
    Affine = 4,
}

/// How a column follows the geometric ops (forebay.kinds roles; Python names are snake_case:
/// "vector_field" -> Role.VectorField).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum Role {
    Image,
    Mask,
    Depth,
    VectorField,
    /// Points in continuous coordinates (pixel centres at +0.5).
    Points,
    /// Points in pixel-index coordinates (an integer is a pixel centre: 300W, WFLW, STAR).
    PointsIndex,
    Boxes,
    Intrinsics,
}

/// RandAugment's per-image op kind in a layer (forebay.randaugment's apply kernel).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum RaKind {
    Skip = 0,
    Brightness = 1,
    Color = 2,
    Contrast = 3,
    Sharpness = 4,
    Lut = 5,
    Geo = 6,
}

/// RandAugment's LUT ops (forebay.randaugment's LUT kernel).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum LutOp {
    Identity = 0,
    Invert = 1,
    Posterize = 2,
    Solarize = 3,
    SolarizeAdd = 4,
    AutoContrast = 5,
    Equalize = 6,
}

/// RandAugment's ops (timm's names: forebay.randaugment.NAMES maps each to its variant).
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum RaOp {
    AutoContrast,
    Equalize,
    Invert,
    Rotate,
    PosterizeIncreasing,
    SolarizeIncreasing,
    SolarizeAdd,
    ColorIncreasing,
    ContrastIncreasing,
    BrightnessIncreasing,
    SharpnessIncreasing,
    ShearX,
    ShearY,
    TranslateXRel,
    TranslateYRel,
}

impl RaOp {
    /// The kernel kind of a layer that chose this op.
    pub fn kind(self) -> RaKind {
        use RaOp::*;
        match self {
            AutoContrast | Equalize | Invert | PosterizeIncreasing | SolarizeIncreasing
            | SolarizeAdd => RaKind::Lut,
            BrightnessIncreasing => RaKind::Brightness,
            ColorIncreasing => RaKind::Color,
            ContrastIncreasing => RaKind::Contrast,
            SharpnessIncreasing => RaKind::Sharpness,
            Rotate | ShearX | ShearY | TranslateXRel | TranslateYRel => RaKind::Geo,
        }
    }

    /// The LUT op (LUT kinds), else Identity.
    pub fn lut(self) -> LutOp {
        use RaOp::*;
        match self {
            AutoContrast => LutOp::AutoContrast,
            Equalize => LutOp::Equalize,
            Invert => LutOp::Invert,
            PosterizeIncreasing => LutOp::Posterize,
            SolarizeIncreasing => LutOp::Solarize,
            SolarizeAdd => LutOp::SolarizeAdd,
            _ => LutOp::Identity,
        }
    }

    /// Whether the op needs the image's histograms (AutoContrast, Equalize, the contrast mean).
    pub fn needs_hist(self) -> bool {
        matches!(
            self,
            RaOp::AutoContrast | RaOp::Equalize | RaOp::ContrastIncreasing
        )
    }
}

spec! {
    /// timm RandAugment (forebay.randaugment.RandAugment).
    RaSpec {
        ops: Vec<RaOp>,
        n: u32,
        m: f64,
        mstd: f64,
        p: f64,
        mmax: f64,
        fill: [i32; 3],
        translate_pct: f64,
    }
}

const OP_RA: u32 = DrawOp::RandAugment as u32;

/// Per sample and layer: the op (None: not applied) and its argument (timm's level functions;
/// forebay.randaugment.draws).
pub fn randaugment_draws(ra: &RaSpec, draws: &[u64]) -> Vec<Vec<(Option<RaOp>, f64)>> {
    let nops = ra.ops.len() as u64;
    draws
        .iter()
        .map(|&draw| {
            let u = |k: u32| uniform(draw, OP_RA, k);
            (0..ra.n)
                .map(|j| {
                    let k = 8 * j;
                    let chosen = ((u(k) * nops as f64) as u64).min(nops - 1) as usize;
                    let applied = u(k + 1) <= ra.p;
                    let mag = if ra.mstd == f64::INFINITY {
                        u(k + 2) * ra.m
                    } else if ra.mstd > 0.0 {
                        ra.m + ra.mstd * normal(draw, OP_RA, k + 2)
                    } else {
                        ra.m
                    };
                    let mag = mag.clamp(0.0, ra.mmax);
                    let s = if u(k + 4) > 0.5 { -1.0 } else { 1.0 };
                    let op = ra.ops[chosen];
                    let lv = mag / 10.0;
                    use RaOp::*;
                    let a = match op {
                        Rotate => s * lv * 30.0,
                        PosterizeIncreasing => (4 - (lv * 4.0) as i64) as f64,
                        SolarizeIncreasing => (256 - ((lv * 256.0) as i64).min(256)) as f64,
                        SolarizeAdd => ((lv * 110.0) as i64).min(128) as f64,
                        ColorIncreasing | ContrastIncreasing | BrightnessIncreasing
                        | SharpnessIncreasing => (1.0 + s * lv * 0.9).max(0.1),
                        ShearX | ShearY => s * lv * 0.3,
                        TranslateXRel | TranslateYRel => s * lv * ra.translate_pct,
                        AutoContrast | Equalize | Invert => 0.0,
                    };
                    (applied.then_some(op), a)
                })
                .collect()
        })
        .collect()
}

/// Python's round(x, 15) (correctly rounded decimal; Rust's formatting is exact).
fn round15(x: f64) -> f64 {
    format!("{x:.15}").parse().unwrap()
}

/// PIL's affine (a, b, c, d, e, f) of a geometric RandAugment op on a (w, h) image: output (x, y)
/// -> input (a x + b y + c, d x + e y + f) (forebay.randaugment._geo_matrix).
pub fn ra_geo_matrix(op: RaOp, arg: f64, w: f64, h: f64) -> [f64; 6] {
    match op {
        RaOp::ShearX => [1.0, arg, 0.0, 0.0, 1.0, 0.0],
        RaOp::ShearY => [1.0, 0.0, 0.0, arg, 1.0, 0.0],
        RaOp::TranslateXRel => [1.0, 0.0, arg * w, 0.0, 1.0, 0.0],
        RaOp::TranslateYRel => [1.0, 0.0, 0.0, 0.0, 1.0, arg * h],
        _ => {
            // Rotate (PIL Image.rotate, about the centre, counter-clockwise degrees).
            let ang = -arg.to_radians();
            let mut m = [
                round15(ang.cos()),
                round15(ang.sin()),
                0.0,
                round15(-ang.sin()),
                round15(ang.cos()),
                0.0,
            ];
            let (cx, cy) = (w / 2.0, h / 2.0);
            m[2] = m[0] * -cx + m[1] * -cy + cx;
            m[5] = m[3] * -cx + m[4] * -cy + cy;
            m
        }
    }
}

/// The geometric ops (forebay.geometric), with their ranges normalised by the Python side (Python:
/// forebay._forebay.GeoOp.ScaleCrop(size=..., ...) etc.).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, from_py_object, module = "forebay._forebay")
)]
pub enum GeoOp {
    ScaleCrop {
        size: (u32, u32),
        scale: (f64, f64),
        stretch: f64,
        stretch_p: f64,
        p: f64,
        margin: f64,
    },
    /// `pairs`: (i, j) point indices swapped when flipped (left / right landmarks).
    HFlip {
        p: f64,
        pairs: Vec<(u32, u32)>,
    },
    VFlip {
        p: f64,
    },
    /// RandomAffine: uniform (degrees / scale ranges) or normal (degrees / scale sigmas, in .0).
    Affine {
        normal: bool,
        degrees: (f64, f64),
        translate: (f64, f64),
        scale: (f64, f64),
        shear_x: (f64, f64),
        shear_y: (f64, f64),
        fill: [f64; 3],
        p: f64,
    },
    /// The rotations, shears and translations that RandAugment draws, for the targets of the images
    /// it augments. It stands alone: RandAugment runs with no other geometric op.
    RandAugment {
        spec: RaSpec,
    },
}

pub type M3 = [[f64; 3]; 3];

/// Per-sample geometric draws (forebay.geometric.params).
#[derive(Clone, Debug, Default)]
pub struct GeoParams {
    pub sx: Vec<f64>,
    pub sy: Vec<f64>,
    pub fx: Vec<f64>,
    pub fy: Vec<f64>,
    pub sh: Vec<f64>,
    pub sw: Vec<f64>,
    pub y0: Vec<i64>,
    pub x0: Vec<i64>,
    pub ch: u32,
    pub cw: u32,
    pub crop: Vec<M3>,
    pub affine_inv: Vec<M3>,
    pub inv: Vec<M3>,
    pub fwd: Vec<M3>,
    pub fill: [f64; 3],
    pub affine: bool,
    /// `between` maps per sample.
    pub n_between: usize,
    /// [n, n_between]: the maps from the output to the images between RandAugment's layers. A pixel
    /// from outside any of them is filled there (the identity: no such image).
    pub between: Vec<M3>,
}

const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn matmul(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for (i, row) in c.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

pub fn inv3(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let (ca, cb, cc) = (e * i - f * h, f * g - d * i, d * h - e * g);
    let det = a * ca + b * cb + c * cc;
    let r = 1.0 / det;
    [
        [ca * r, (c * h - b * i) * r, (b * f - c * e) * r],
        [cb * r, (a * i - c * g) * r, (c * d - a * f) * r],
        [cc * r, (b * g - a * h) * r, (a * e - b * d) * r],
    ]
}

/// torchvision _get_inverse_affine_matrix (centre 0): output -> input, relative to the centre.
fn affine_inverse(angle: f64, tx: f64, ty: f64, scale: f64, shx: f64, shy: f64) -> M3 {
    let rot = angle * (std::f64::consts::PI / 180.0);
    let (sx, sy) = (
        shx * (std::f64::consts::PI / 180.0),
        shy * (std::f64::consts::PI / 180.0),
    );
    let a = (rot - sy).cos() / sy.cos();
    let b = -(rot - sy).cos() * sx.tan() / sy.cos() - rot.sin();
    let c = (rot - sy).sin() / sy.cos();
    let d = -(rot - sy).sin() * sx.tan() / sy.cos() + rot.cos();
    let (m00, m01, m10, m11) = (d / scale, -b / scale, -c / scale, a / scale);
    [
        [m00, m01, m00 * -tx + m01 * -ty],
        [m10, m11, m10 * -tx + m11 * -ty],
        [0.0, 0.0, 1.0],
    ]
}

const OP_SCALECROP: u32 = DrawOp::ScaleCrop as u32;
const OP_HFLIP: u32 = DrawOp::HFlip as u32;
const OP_VFLIP: u32 = DrawOp::VFlip as u32;
const OP_CROP: u32 = DrawOp::Crop as u32;
const OP_AFFINE: u32 = DrawOp::Affine as u32;

/// The maps of a decoder's crop + resize (+ mirror), as the geometric targets take them.
///
/// `crops`: each sample's source rectangle `(x, y, w, h)` in continuous coordinates that the whole
/// `out` = (oh, ow) output covers (`batch["crop"]`); `flips`: whether each sample was mirrored
/// across the output's width (`batch["flip"]`).
pub fn crop_params(
    crops: &[[f64; 4]],
    flips: &[bool],
    out: (u32, u32),
) -> Result<GeoParams, String> {
    if crops.len() != flips.len() {
        return Err(format!("{} crops and {} flips", crops.len(), flips.len()));
    }
    let (oh, ow) = (out.0 as f64, out.1 as f64);
    let n = crops.len();
    let mut g = GeoParams {
        ch: out.0,
        cw: out.1,
        fy: vec![1.0; n],
        affine_inv: vec![I3; n],
        ..Default::default()
    };
    for (&[x, y, w, h], &f) in crops.iter().zip(flips) {
        if !(x.is_finite() && y.is_finite() && w > 0.0 && h > 0.0) {
            return Err(format!("crop ({x}, {y}, {w}, {h}) is not a box"));
        }
        let (kx, ky) = (w / ow, h / oh);
        let fx = if f { -1.0 } else { 1.0 };
        g.sx.push(ow / w);
        g.sy.push(oh / h);
        g.fx.push(fx);
        // Output (u, v) -> source (x + kx u, y + ky v); mirrored, u -> ow - u.
        g.crop.push([
            [fx * kx, 0.0, if f { x + w } else { x }],
            [0.0, ky, y],
            [0.0, 0.0, 1.0],
        ]);
    }
    g.inv = g.crop.clone();
    g.fwd = g.inv.iter().map(inv3).collect();
    Ok(g)
}

/// Per sample, the map from the output of RandAugment's layers to their input, and the maps to the
/// images between those layers (`ra.n - 1`; the identity where there is none), on (h, w) images.
fn randaugment_maps(ra: &RaSpec, draws: &[u64], h: f64, w: f64) -> (Vec<M3>, Vec<M3>) {
    let between = (ra.n as usize).saturating_sub(1);
    let mut whole = Vec::with_capacity(draws.len());
    let mut parts = Vec::with_capacity(draws.len() * between);
    for layers in randaugment_draws(ra, draws) {
        // Each layer maps its output to its input, so the last one comes first.
        let mut m = I3;
        let mut steps: Vec<M3> = Vec::new();
        for (op, arg) in layers.into_iter().rev() {
            let Some(op) = op.filter(|o| o.kind() == RaKind::Geo) else {
                continue;
            };
            let [a, b, c, d, e, f] = ra_geo_matrix(op, arg, w, h);
            m = matmul(&[[a, b, c], [d, e, f], [0.0, 0.0, 1.0]], &m);
            steps.push(m);
        }
        steps.pop(); // (the whole map)
        steps.resize(between, I3);
        whole.push(m);
        parts.extend(steps);
    }
    (whole, parts)
}

/// The geometric draws of `ops` for samples with draw keys `draws` of an (h, w) input.
pub fn geometric_params(ops: &[GeoOp], draws: &[u64], h: u32, w: u32) -> Result<GeoParams, String> {
    let n = draws.len();
    let u = |i: usize, op: u32, k: u32| uniform(draws[i], op, k);
    let (hf, wf) = (h as f64, w as f64);
    let mut g = GeoParams {
        sx: vec![1.0; n],
        sy: vec![1.0; n],
        fx: vec![1.0; n],
        fy: vec![1.0; n],
        ch: h,
        cw: w,
        ..Default::default()
    };
    let mut aff = None;
    let mut ra = None;
    for o in ops {
        match o {
            GeoOp::ScaleCrop {
                size,
                scale,
                stretch,
                stretch_p,
                p,
                margin,
            } => {
                (g.ch, g.cw) = *size;
                let min_s = ((g.ch as f64 + margin) / hf).max((g.cw as f64 + margin) / wf);
                for i in 0..n {
                    let s = 2f64.powf(scale.0 + (scale.1 - scale.0) * u(i, OP_SCALECROP, 0));
                    let st = u(i, OP_SCALECROP, 1) < *stretch_p;
                    let ax = if st {
                        s * 2f64.powf(-stretch + 2.0 * stretch * u(i, OP_SCALECROP, 2))
                    } else {
                        s
                    };
                    let ay = if st {
                        s * 2f64.powf(-stretch + 2.0 * stretch * u(i, OP_SCALECROP, 3))
                    } else {
                        s
                    };
                    let on = u(i, OP_SCALECROP, 4) < *p;
                    g.sx[i] = if on { ax.max(min_s) } else { 1.0 };
                    g.sy[i] = if on { ay.max(min_s) } else { 1.0 };
                }
            }
            GeoOp::HFlip { p, .. } => {
                for i in 0..n {
                    g.fx[i] = if u(i, OP_HFLIP, 0) < *p { -1.0 } else { 1.0 };
                }
            }
            GeoOp::VFlip { p } => {
                for i in 0..n {
                    g.fy[i] = if u(i, OP_VFLIP, 0) < *p { -1.0 } else { 1.0 };
                }
            }
            a @ GeoOp::Affine { .. } => aff = Some(a.clone()),
            GeoOp::RandAugment { spec } => {
                if ops.len() > 1 {
                    return Err("RandAugment runs with no other geometric op".into());
                }
                ra = Some(spec);
            }
        }
    }
    let (ch, cw) = (g.ch as f64, g.cw as f64);
    for i in 0..n {
        let (sh, sw) = (
            (hf * g.sy[i]).round_ties_even(),
            (wf * g.sx[i]).round_ties_even(),
        );
        if sh < ch || sw < cw {
            return Err(format!(
                "crop ({}, {}) larger than the (scaled) input ({h}, {w})",
                g.ch, g.cw
            ));
        }
        g.sh.push(sh);
        g.sw.push(sw);
        let y0 = (u(i, OP_CROP, 0) * (sh - ch)).floor();
        let x0 = (u(i, OP_CROP, 1) * (sw - cw)).floor();
        g.y0.push(y0 as i64);
        g.x0.push(x0 as i64);
        let (kx, ky) = (wf / sw, hf / sh);
        let (fx, fy) = (g.fx[i], g.fy[i]);
        g.crop.push([
            [fx * kx, 0.0, kx * if fx < 0.0 { sw - x0 } else { x0 }],
            [0.0, fy * ky, ky * if fy < 0.0 { sh - y0 } else { y0 }],
            [0.0, 0.0, 1.0],
        ]);
    }
    g.affine_inv = vec![I3; n];
    if let Some(GeoOp::Affine {
        normal: nrm,
        degrees,
        translate,
        scale,
        shear_x,
        shear_y,
        fill,
        p,
    }) = aff
    {
        g.affine = true;
        g.fill = fill;
        let c: M3 = [[1.0, 0.0, cw / 2.0], [0.0, 1.0, ch / 2.0], [0.0, 0.0, 1.0]];
        let ci: M3 = [
            [1.0, 0.0, -cw / 2.0],
            [0.0, 1.0, -ch / 2.0],
            [0.0, 0.0, 1.0],
        ];
        for i in 0..n {
            let on = u(i, OP_AFFINE, 0) < p;
            let draw = draws[i];
            let (angle, tx, ty, sc) = if nrm {
                (
                    degrees.0 * normal(draw, OP_AFFINE, 10),
                    translate.0 * cw * normal(draw, OP_AFFINE, 12),
                    translate.1 * ch * normal(draw, OP_AFFINE, 14),
                    1.0 + scale.0 * normal(draw, OP_AFFINE, 16),
                )
            } else {
                (
                    degrees.0 + (degrees.1 - degrees.0) * u(i, OP_AFFINE, 1),
                    ((2.0 * u(i, OP_AFFINE, 2) - 1.0) * translate.0 * cw).round_ties_even(),
                    ((2.0 * u(i, OP_AFFINE, 3) - 1.0) * translate.1 * ch).round_ties_even(),
                    scale.0 + (scale.1 - scale.0) * u(i, OP_AFFINE, 4),
                )
            };
            let shx = shear_x.0 + (shear_x.1 - shear_x.0) * u(i, OP_AFFINE, 5);
            let shy = shear_y.0 + (shear_y.1 - shear_y.0) * u(i, OP_AFFINE, 6);
            let m = if on {
                affine_inverse(angle, tx, ty, sc, shx, shy)
            } else {
                affine_inverse(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            };
            g.affine_inv[i] = matmul(&matmul(&c, &m), &ci);
        }
    }
    if let Some(ra) = ra {
        g.affine = true;
        g.fill = ra.fill.map(f64::from);
        g.n_between = (ra.n as usize).saturating_sub(1);
        (g.affine_inv, g.between) = randaugment_maps(ra, draws, hf, wf);
    }
    g.inv = g
        .crop
        .iter()
        .zip(&g.affine_inv)
        .map(|(a, b)| matmul(a, b))
        .collect();
    g.fwd = g.inv.iter().map(inv3).collect();
    Ok(g)
}

spec! {
    /// ColorJitter (forebay.augment.ColorJitter).
    Jitter {
        brightness: f64,
        contrast: f64,
        saturation: f64,
        hue: f64,
        p: f64,
        random_order: bool,
        /// Stereo pairs: the probability that column > 0 draws its own jitter.
        asymmetric: f64,
        /// Samples of several rows: the probability that a sample's rows share one jitter.
        same_in_sample: f64,
    }
}

spec! {
    /// RandomGrayscale: grey with probability p.
    Gray {
        p: f64,
        /// As [`Jitter::same_in_sample`]; the two ops share the decision's draw.
        same_in_sample: f64,
    }
}

spec! {
    /// RandomGamma: with probability p, gamma ~ U(range) of one of `gamma`'s ranges (picked
    /// uniformly: e.g. [(0.25, 1), (1, 4)] darkens or brightens equally often).
    Gamma {
        gamma: Vec<(f64, f64)>,
        p: f64,
    }
}

spec! {
    /// BoxBlur: a k x k mean filter, k = floor(U[size)) pixels (k < 2: none), with probability p
    /// (cv2.blur: reflect-101 borders, even k anchored at k / 2).
    BoxBlur {
        size: (f64, f64),
        p: f64,
    }
}

/// RandomNoise's distributions (Python: forebay._forebay.NoiseDist; RandomNoise.dist names them).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum NoiseDist {
    /// Blend with uniform noise of 256 levels: (1 - alpha) x + alpha n.
    Uniform = 0,
    /// Additive Gaussian: x + alpha N(0, 1).
    Normal = 1,
}

spec! {
    /// RandomNoise: alpha ~ U(alpha) with probability p, per pixel and channel noise keyed by the
    /// sample (deterministic); the result clamped to [0, 1].
    Noise {
        alpha: (f64, f64),
        p: f64,
        dist: NoiseDist,
    }
}

spec! {
    /// RandomSolarize: with probability p, values v of at least `threshold` (in [0, 1]) become 1 - v.
    Solarize {
        threshold: f64,
        p: f64,
    }
}

spec! {
    /// GaussianBlur: sigma ~ U(sigma) with probability p, a kernel_size x kernel_size kernel.
    Blur {
        sigma: (f64, f64),
        p: f64,
        kernel_size: i32,
    }
}

spec! {
    /// RandomErasing (timm): area share ~ U(scale), log aspect ~ U(log ratio).
    Erase {
        p: f64,
        scale: (f64, f64),
        ratio: (f64, f64),
        mode: EraseMode,
        /// The Const fill (normalised units).
        value: [f64; 3],
    }
}

spec! {
    /// Occlude: with probability p, count ~ U{count} boxes. Height ~ U[size) pixels (relative: x
    /// the image's height, as a fraction); width likewise, drawn independently (RAFT's eraser), or
    /// with aspect_jitter j the height's value + U[-j, j] (in the same units). Placed by a uniform
    /// top-left corner, or (centred) a uniform centre; clipped at the edges. Filled with the
    /// image's mean colour, or `fill` (0..255 input units, put through Normalize when there is one).
    Occlude {
        p: f64,
        count: (i64, i64),
        size: (f64, f64),
        relative: bool,
        aspect_jitter: Option<f64>,
        centred: bool,
        fill: Option<[f64; 3]>,
    }
}

spec! {
    /// Normalize: (x - mean) / std per (RGB) channel; bgr: the output in BGR order.
    Normalize {
        mean: [f32; 3],
        std: [f32; 3],
        bgr: bool,
    }
}

impl Normalize {
    /// An input-range value (0..1 RGB) in output units and order.
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let n: [f64; 3] =
            std::array::from_fn(|c| (v[c] - self.mean[c] as f64) / self.std[c] as f64);
        if self.bgr { [n[2], n[1], n[0]] } else { n }
    }
}

/// The photometric / erasing ops of a stage (forebay.augment), normalised by the Python side.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, from_py_object, module = "forebay._forebay")
)]
pub struct AugSpec {
    pub jitter: Option<Jitter>,
    /// RandomGrayscale's probability.
    pub gray: Option<Gray>,
    pub gamma: Option<Gamma>,
    pub blur: Option<Blur>,
    pub box_blur: Option<BoxBlur>,
    pub solarize: Option<Solarize>,
    pub noise: Option<Noise>,
    pub erase: Option<Erase>,
    pub occlude: Option<Occlude>,
    pub normalize: Option<Normalize>,
    /// Grayscale: one output channel, which Normalize and the ops after it take as the first of their three.
    pub mono: bool,
}

impl AugSpec {
    /// The channels of an output image.
    pub fn channels(&self) -> usize {
        if self.mono { 1 } else { 3 }
    }

    /// Occlude's constant fill in output units and order (None: the image's mean colour).
    pub fn occlude_fill(&self) -> Option<[f64; 3]> {
        let f = self.occlude.as_ref()?.fill?;
        let v = f.map(|x| x / 255.0);
        Some(self.normalize.as_ref().map_or(v, |n| n.apply(v)))
    }
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl AugSpec {
    #[new]
    #[pyo3(signature = (*, jitter=None, gray=None, gamma=None, blur=None, box_blur=None, solarize=None, noise=None, erase=None, occlude=None, normalize=None, mono=false))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        jitter: Option<Jitter>,
        gray: Option<Gray>,
        gamma: Option<Gamma>,
        blur: Option<Blur>,
        box_blur: Option<BoxBlur>,
        solarize: Option<Solarize>,
        noise: Option<Noise>,
        erase: Option<Erase>,
        occlude: Option<Occlude>,
        normalize: Option<Normalize>,
        mono: bool,
    ) -> Self {
        AugSpec {
            jitter,
            gray,
            gamma,
            blur,
            box_blur,
            solarize,
            noise,
            erase,
            occlude,
            normalize,
            mono,
        }
    }
}

const OP_CJ: u32 = DrawOp::ColorJitter as u32;
const OP_GRAY: u32 = DrawOp::Grayscale as u32;
const OP_GAMMA: u32 = DrawOp::Gamma as u32;
const OP_BLUR: u32 = DrawOp::Blur as u32;
const OP_ERASE: u32 = DrawOp::Erase as u32;
const OP_OCCLUDE: u32 = DrawOp::Occlude as u32;
const OP_BOX: u32 = DrawOp::BoxBlur as u32;
const OP_NOISE: u32 = DrawOp::Noise as u32;
const OP_SOLARIZE: u32 = DrawOp::Solarize as u32;
/// The threshold of a sample that is not solarized: above every value.
const SOLARIZE_NONE: f64 = 2.0;
const COLUMN_SALT: u32 = 1000;
const CJ_NONE: i32 = 4;

/// Per-sample photometric draws (forebay.augment.params, without the geometric part).
#[derive(Clone, Debug, Default)]
pub struct AugParams {
    pub cj_factors: Vec<[f64; 4]>,
    pub cj_order: Vec<[i32; 4]>,
    pub gray: Vec<bool>,
    pub gamma: Vec<f64>,
    pub blur_on: Vec<bool>,
    pub sigma: Vec<f64>,
    /// The blur's kernel size per sample (GaussianBlur: its kernel_size; BoxBlur: the drawn k).
    pub ksize: Vec<i32>,
    /// RandomSolarize's threshold per sample (2, above every value: none).
    pub solarize: Vec<f64>,
    /// RandomNoise's alpha (0: none) and noise key per sample.
    pub noise_alpha: Vec<f64>,
    pub noise_key: Vec<i64>,
    pub erase: Vec<[i64; 4]>,
    pub erase_value: Vec<[f64; 3]>,
    pub erase_key: Vec<i64>,
    /// [n][count hi][4] (y0, x0, h, w; h 0: none).
    pub occlude: Vec<Vec<[i64; 4]>>,
}

/// The photometric draws of `spec` for column `column` of rows with draw keys `draws`, output (ch, cw). Every `rows`
/// rows in turn are one sample's.
pub fn augment_params(
    spec: &AugSpec,
    draws: &[u64],
    ch: u32,
    cw: u32,
    column: u32,
    rows: usize,
) -> AugParams {
    let n = draws.len();
    let u = |i: usize, op: u32, k: u32| uniform(draws[i], op, k);
    // (a sample's rows that share an op's draws take its first row's)
    let shared = |i: usize, same: f64| {
        let first = i - i % rows.max(1);
        if first != i && same > 0.0 && u(first, DrawOp::Shared as u32, 0) < same {
            first
        } else {
            i
        }
    };
    let mut a = AugParams {
        cj_factors: vec![[1.0; 4]; n],
        cj_order: vec![[CJ_NONE; 4]; n],
        ..Default::default()
    };
    if let Some(Jitter {
        brightness: b,
        contrast: c,
        saturation: s,
        hue,
        p,
        random_order,
        asymmetric: asym,
        same_in_sample,
    }) = spec.jitter
    {
        for i in 0..n {
            let from = shared(i, same_in_sample);
            let own = column > 0 && asym > 0.0 && u(from, OP_CJ, 15) < asym;
            let ucj = |k: u32| {
                if own {
                    uniform(draws[from], OP_CJ + COLUMN_SALT * column, k)
                } else {
                    u(from, OP_CJ, k)
                }
            };
            let on = ucj(0) < p;
            let f = &mut a.cj_factors[i];
            for (k, x) in [b, c, s].into_iter().enumerate() {
                let (lo, hi) = ((1.0 - x).max(0.0), 1.0 + x);
                f[k] = lo + (hi - lo) * ucj(1 + k as u32);
            }
            f[3] = -hue + 2.0 * hue * ucj(4);
            let mut perm = [0usize, 1, 2, 3];
            if random_order {
                let keys = [ucj(5), ucj(6), ucj(7), ucj(8)];
                perm.sort_by(|&x, &y| keys[x].total_cmp(&keys[y])); // (stable, as numpy's kind="stable")
            }
            let active = [b > 0.0, c > 0.0, s > 0.0, hue > 0.0];
            for (j, &q) in perm.iter().enumerate() {
                a.cj_order[i][j] = if active[q] && on { q as i32 } else { CJ_NONE };
            }
        }
    }
    a.gray = (0..n)
        .map(|i| {
            spec.gray
                .as_ref()
                .is_some_and(|g| u(shared(i, g.same_in_sample), OP_GRAY, 0) < g.p)
        })
        .collect();
    a.gamma = (0..n)
        .map(|i| match &spec.gamma {
            Some(Gamma { gamma, p }) if !gamma.is_empty() && u(i, OP_GAMMA, 0) < *p => {
                let r = if gamma.len() > 1 {
                    ((u(i, OP_GAMMA, 2) * gamma.len() as f64) as usize).min(gamma.len() - 1)
                } else {
                    0
                };
                let (lo, hi) = gamma[r];
                lo + (hi - lo) * u(i, OP_GAMMA, 1)
            }
            _ => 1.0,
        })
        .collect();
    a.blur_on = vec![false; n];
    a.sigma = vec![1.0; n];
    a.ksize = vec![1; n];
    for i in 0..n {
        if let Some(b) = &spec.blur {
            a.blur_on[i] = u(i, OP_BLUR, 0) < b.p;
            a.sigma[i] = b.sigma.0 + (b.sigma.1 - b.sigma.0) * u(i, OP_BLUR, 1);
            a.ksize[i] = b.kernel_size;
        } else if let Some(b) = &spec.box_blur {
            let k = (b.size.0 + (b.size.1 - b.size.0) * u(i, OP_BOX, 1)).floor() as i32;
            a.blur_on[i] = u(i, OP_BOX, 0) < b.p && k > 1;
            a.ksize[i] = if a.blur_on[i] { k } else { 1 };
        }
    }
    a.solarize = (0..n)
        .map(|i| match &spec.solarize {
            Some(z) if u(i, OP_SOLARIZE, 0) < z.p => z.threshold,
            _ => SOLARIZE_NONE,
        })
        .collect();
    a.noise_alpha = vec![0.0; n];
    a.noise_key = vec![0; n];
    if let Some(nz) = &spec.noise {
        for i in 0..n {
            if u(i, OP_NOISE, 0) < nz.p {
                a.noise_alpha[i] = nz.alpha.0 + (nz.alpha.1 - nz.alpha.0) * u(i, OP_NOISE, 1);
            }
            a.noise_key[i] = (u(i, OP_NOISE, 2) * 2f64.powi(32)).floor() as i64;
        }
    }
    a.erase = vec![[0; 4]; n];
    a.erase_value = vec![[0.0; 3]; n];
    a.erase_key = vec![0; n];
    if let Some(Erase {
        p,
        scale: (s0, s1),
        ratio: (r0, r1),
        mode,
        value,
    }) = spec.erase
    {
        let area = ch as f64 * cw as f64;
        let (l0, l1) = (r0.ln(), r1.ln());
        for i in 0..n {
            let mut done = u(i, OP_ERASE, 0) >= p;
            for t in 0..10u32 {
                let ea = area * (s0 + (s1 - s0) * u(i, OP_ERASE, 1 + 4 * t));
                let ar = (l0 + (l1 - l0) * u(i, OP_ERASE, 2 + 4 * t)).exp();
                let h = (ea * ar).sqrt().round_ties_even() as i64;
                let w = (ea / ar).sqrt().round_ties_even() as i64;
                let ok = !done && h < ch as i64 && w < cw as i64;
                let y = (u(i, OP_ERASE, 3 + 4 * t) * (ch as i64 - h + 1) as f64).floor() as i64;
                let x = (u(i, OP_ERASE, 4 + 4 * t) * (cw as i64 - w + 1) as f64).floor() as i64;
                if ok {
                    a.erase[i] = [y, x, h, w];
                }
                done |= ok;
            }
            a.erase_value[i] = match mode {
                EraseMode::Const => value,
                EraseMode::Rand => std::array::from_fn(|c| {
                    let u1 = u(i, OP_ERASE, 60 + 2 * c as u32).max(1e-300);
                    let u2 = u(i, OP_ERASE, 61 + 2 * c as u32);
                    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
                }),
                EraseMode::Pixel => [0.0; 3],
            };
            a.erase_key[i] = (u(i, OP_ERASE, 59) * 2f64.powi(32)).floor() as i64;
        }
    }
    let m = spec
        .occlude
        .as_ref()
        .map_or(0, |o| o.count.1.max(0) as usize);
    a.occlude = vec![vec![[0; 4]; m]; n];
    if let Some(oc) = &spec.occlude {
        let (c0, c1) = oc.count;
        let (s0, s1) = oc.size;
        for i in 0..n {
            let on = u(i, OP_OCCLUDE, 0) < oc.p;
            let cnt = c0 + (u(i, OP_OCCLUDE, 1) * (c1 - c0 + 1) as f64).floor() as i64;
            for t in 0..m {
                let tt = t as u32;
                let px = (u(i, OP_OCCLUDE, 2 + 4 * tt) * cw as f64).floor() as i64;
                let py = (u(i, OP_OCCLUDE, 3 + 4 * tt) * ch as f64).floor() as i64;
                let uy = u(i, OP_OCCLUDE, 5 + 4 * tt);
                let ux = u(i, OP_OCCLUDE, 4 + 4 * tt);
                let (dy, dx) = if oc.relative {
                    let fy = s0 + (s1 - s0) * uy;
                    let fx = match oc.aspect_jitter {
                        Some(j) => fy - j + 2.0 * j * ux,
                        None => s0 + (s1 - s0) * ux,
                    };
                    (
                        (fy * ch as f64).floor() as i64,
                        (fx.max(0.0) * cw as f64).floor() as i64,
                    )
                } else {
                    // (pixels: integer sides, RAFT's U{s0..s1 - 1})
                    let dy = s0 as i64 + (uy * (s1 - s0)).floor() as i64;
                    let dx = match oc.aspect_jitter {
                        Some(j) => (dy as f64 - j + 2.0 * j * ux).floor().max(0.0) as i64,
                        None => s0 as i64 + (ux * (s1 - s0)).floor() as i64,
                    };
                    (dy, dx)
                };
                let (y0, x0) = if oc.centred {
                    (py - dy / 2, px - dx / 2)
                } else {
                    (py, px)
                };
                if on && (t as i64) < cnt && dy > 0 && dx > 0 {
                    a.occlude[i][t] = [y0, x0, dy, dx];
                }
            }
        }
    }
    a
}

// ---------------------------------------------------------------------------------------------
// Mixup / CutMix (forebay.mixup): timm's decisions on keyed draws.

spec! {
    /// Block masks of an image's patches (forebay.masks.BlockMasks), as BEiT and iBOT draw them: the grid (rows,
    /// columns); the masked share, uniform in `ratio`; the chance `p` that an image is masked at all; the least area a
    /// block is drawn with; and its least height / width (the greatest: its inverse), drawn log-uniformly.
    BlockMaskSpec {
        grid: (u32, u32),
        ratio: (f64, f64),
        p: f64,
        min_patches: u32,
        aspect: f64,
    }
}

/// Each draw key's mask (one byte per patch, row by row: 1 masked) and how many patches it masks.
pub fn block_masks(spec: &BlockMaskSpec, draws: &[u64]) -> (Vec<u8>, Vec<i64>) {
    let n = (spec.grid.0 * spec.grid.1) as usize;
    let mut masks = vec![0; draws.len() * n];
    let counts = draws
        .iter()
        .enumerate()
        .map(|(i, &d)| block_mask(spec, d, &mut masks[i * n..][..n]))
        .collect();
    (masks, counts)
}

/// Add blocks to the empty `mask` until it holds the drawn share of the patches, or ten blocks in a row fit nowhere.
fn block_mask(spec: &BlockMaskSpec, draw: u64, mask: &mut [u8]) -> i64 {
    const OP: u32 = DrawOp::BlockMask as u32;
    const TRIES: u32 = 10;
    if uniform(draw, OP, 0) >= spec.p {
        return 0;
    }
    let (rows, cols) = (spec.grid.0 as usize, spec.grid.1 as usize);
    let (lo, hi) = spec.ratio;
    let goal = (mask.len() as f64 * (lo + (hi - lo) * uniform(draw, OP, 1))) as i64;
    let (log_lo, log_hi) = (spec.aspect.ln(), -spec.aspect.ln());
    let min = spec.min_patches as f64;
    let (mut held, mut tries, mut failed) = (0, 0u64, 0);
    while held < goal && failed < TRIES {
        // (a key of each try's own)
        let key = mix(draw ^ mix(tries));
        let u = |k: u32| uniform(key, OP, 2 + k);
        tries += 1;
        failed += 1;
        let room = goal - held;
        let area = min + (room as f64 - min) * u(0);
        let aspect = (log_lo + (log_hi - log_lo) * u(1)).exp();
        let h = (area * aspect).sqrt().round_ties_even() as usize;
        let w = (area / aspect).sqrt().round_ties_even() as usize;
        if h >= rows || w >= cols {
            continue;
        }
        let top = ((rows - h + 1) as f64 * u(2)) as usize;
        let left = ((cols - w + 1) as f64 * u(3)) as usize;
        let block = |r: usize| r * cols + left..r * cols + left + w;
        let new: i64 = (top..top + h)
            .map(|r| mask[block(r)].iter().filter(|&&m| m == 0).count() as i64)
            .sum();
        if new > 0 && new <= room {
            (top..top + h).for_each(|r| mask[block(r)].fill(1));
            held += new;
            failed = 0;
        }
    }
    held
}

/// timm Mixup's modes (Python: forebay._forebay.MixupMode; Mixup.mode names them).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(eq, eq_int, frozen, from_py_object, module = "forebay._forebay")
)]
pub enum MixupMode {
    /// One lambda per batch, the batch mixed with its flip.
    Batch,
    /// One draw per pair (i, B - 1 - i).
    Pair,
    /// One draw per element.
    Elem,
}

spec! {
    /// timm Mixup / CutMix (forebay.mixup.Mixup).
    MixupSpec {
        mixup_alpha: f64,
        cutmix_alpha: f64,
        cutmix_minmax: Option<(f64, f64)>,
        prob: f64,
        switch_prob: f64,
        mode: MixupMode,
        correct_lam: bool,
        label_smoothing: f64,
        num_classes: u32,
    }
}

/// Per element: lambda (after CutMix's area correction), CutMix or blend, the box (yl, yh, xl, xh).
#[derive(Clone, Debug, Default)]
pub struct MixupParams {
    pub lam: Vec<f64>,
    pub cutmix: Vec<bool>,
    pub boxes: Vec<[i64; 4]>,
}

const OP_MIXUP: u32 = DrawOp::Mixup as u32;
/// Gamma's rejection attempts (each 3 keyed uniforms; failing all of them has probability < 1e-30).
const GAMMA_TRIES: u32 = 64;

/// Gamma(a, 1) keyed at uniforms 10..203 of `op` (Marsaglia and Tsang; a < 1 through
/// Gamma(a + 1) U^(1 / a)).
fn gamma(draw: u64, a: f64, op: u32) -> f64 {
    const K0: u32 = 10;
    let u = |k: u32| uniform(draw, op, k);
    let boost = a < 1.0;
    let d = if boost { a + 1.0 } else { a } - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    let mut g = d;
    for t in 0..GAMMA_TRIES {
        let k = K0 + 3 * t;
        let x = normal(draw, op, k);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        if u(k + 2).max(1e-300).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            g = d * v;
            break;
        }
    }
    if boost {
        g * u(K0 + 3 * GAMMA_TRIES).max(1e-300).powf(1.0 / a)
    } else {
        g
    }
}

/// Beta(a, a) keyed by `draw`.
fn beta(draw: u64, a: f64) -> f64 {
    let x = gamma(draw, a, OP_MIXUP);
    let y = gamma(draw, a, DrawOp::MixupBeta as u32);
    if x + y > 0.0 { x / (x + y) } else { 0.5 }
}

/// timm's (lambda, use CutMix) for one draw keyed by `draw`.
fn mixup_draw(sp: &MixupSpec, draw: u64) -> (f64, bool) {
    let u = |k: u32| uniform(draw, OP_MIXUP, k);
    if u(0) >= sp.prob {
        return (1.0, false);
    }
    let cut = if sp.mixup_alpha > 0.0 && (sp.cutmix_alpha > 0.0 || sp.cutmix_minmax.is_some()) {
        u(1) < sp.switch_prob
    } else {
        sp.mixup_alpha <= 0.0
    };
    let a = if cut {
        if sp.cutmix_alpha != 0.0 {
            sp.cutmix_alpha
        } else {
            1.0
        }
    } else {
        sp.mixup_alpha
    };
    (beta(draw, a), cut)
}

/// timm's rand_bbox (or the cutmix_minmax box) for lambda `lam`.
fn mixup_box(sp: &MixupSpec, draw: u64, h: i64, w: i64, lam: f64) -> [i64; 4] {
    let u = |k: u32| uniform(draw, OP_MIXUP, k);
    let int_in = |lo: i64, hi: i64, k: u32| lo + (u(k) * (hi - lo) as f64).floor() as i64;
    if let Some((m0, m1)) = sp.cutmix_minmax {
        let ch = int_in((h as f64 * m0) as i64, (h as f64 * m1) as i64, 210);
        let cw = int_in((w as f64 * m0) as i64, (w as f64 * m1) as i64, 211);
        let yl = int_in(0, h - ch + 1, 212);
        let xl = int_in(0, w - cw + 1, 213);
        return [yl, yl + ch, xl, xl + cw];
    }
    let r = (1.0 - lam).sqrt();
    let (ch, cw) = ((h as f64 * r) as i64, (w as f64 * r) as i64);
    let (cy, cx) = (int_in(0, h, 210), int_in(0, w, 211));
    [
        (cy - ch / 2).clamp(0, h),
        (cy + (ch + 1) / 2).clamp(0, h),
        (cx - cw / 2).clamp(0, w),
        (cx + (cw + 1) / 2).clamp(0, w),
    ]
}

/// The Mixup draws of a batch with draw keys `draws` (images h x w): one draw per batch (keyed by its
/// first draw key), pair or element.
pub fn mixup_params(sp: &MixupSpec, draws: &[u64], h: u32, w: u32) -> Result<MixupParams, String> {
    let b = draws.len();
    if !b.is_multiple_of(2) {
        return Err("Mixup: the (local) batch size must be even".into());
    }
    let (h, w) = (h as i64, w as i64);
    let one = |draw: u64| {
        let (mut lam, cut) = mixup_draw(sp, draw);
        let mut bx = [0i64; 4];
        if lam != 1.0 && cut {
            bx = mixup_box(sp, draw, h, w, lam);
            if sp.correct_lam || sp.cutmix_minmax.is_some() {
                lam = 1.0 - ((bx[1] - bx[0]) * (bx[3] - bx[2])) as f64 / (h * w) as f64;
            }
        }
        (lam, cut && lam != 1.0, bx)
    };
    let mut p = MixupParams {
        lam: vec![1.0; b],
        cutmix: vec![false; b],
        boxes: vec![[0; 4]; b],
    };
    let n_draws = match sp.mode {
        MixupMode::Batch => b.min(1),
        MixupMode::Pair => b / 2,
        MixupMode::Elem => b,
    };
    for i in 0..n_draws {
        let (lam, cut, bx) = one(draws[i]);
        let targets: Vec<usize> = match sp.mode {
            MixupMode::Batch => (0..b).collect(),
            MixupMode::Pair => vec![i, b - 1 - i],
            MixupMode::Elem => vec![i],
        };
        for j in targets {
            p.lam[j] = lam;
            p.cutmix[j] = cut;
            p.boxes[j] = bx;
        }
    }
    Ok(p)
}

// ---------------------------------------------------------------------------------------------
// YOLO Mosaic + RandomPerspective + RandomHSV + RandomFlip (forebay.mosaic).

spec! {
    /// ultralytics Mosaic (4 images on a 2s x 2s canvas), RandomPerspective (degrees / translate /
    /// scale / shear), RandomHSV gains (None: off) and horizontal flip (forebay.mosaic.Mosaic).
    MosaicSpec {
        imgsz: u32,
        p: f64,
        degrees: f64,
        translate: f64,
        scale: f64,
        shear: f64,
        fill: i32,
        hsv: Option<(f64, f64, f64)>,
        fliplr: f64,
    }
}

/// Per output image: mosaic on, its 3 partners, centre (yc, xc), the canvas -> output matrix M
/// (cv2 convention), the drawn scale, RandomHSV's r x gains, flip.
#[derive(Clone, Debug, Default)]
pub struct MosaicParams {
    pub on: Vec<bool>,
    pub partners: Vec<[usize; 3]>,
    pub yc: Vec<i64>,
    pub xc: Vec<i64>,
    pub m: Vec<M3>,
    pub scale: Vec<f64>,
    pub gains: Vec<[f64; 3]>,
    pub flip: Vec<bool>,
}

const OP_MOSAIC: u32 = DrawOp::Mosaic as u32;

/// The Mosaic draws of a batch with draw keys `draws` (forebay.mosaic.params).
pub fn mosaic_params(sp: &MosaicSpec, draws: &[u64]) -> MosaicParams {
    let b = draws.len();
    let s = sp.imgsz as f64;
    let mut p = MosaicParams::default();
    for (i, &draw) in draws.iter().enumerate() {
        let u = |k: u32| uniform(draw, OP_MOSAIC, k);
        let on = u(0) <= sp.p;
        let mut partners = [0usize; 3];
        for (j, q) in partners.iter_mut().enumerate() {
            let k = ((u(1 + j as u32) * (b as f64 - 1.0)) as i64)
                .min(b as i64 - 2)
                .max(0) as usize;
            *q = k + (k >= i) as usize; // (skip itself)
        }
        let size = if on { 2.0 * s } else { s };
        let mut c = eye();
        c[0][2] = -size / 2.0;
        c[1][2] = -size / 2.0;
        let a = -sp.degrees + 2.0 * sp.degrees * u(6);
        let sc = (1.0 - sp.scale) + 2.0 * sp.scale * u(7);
        let (ca, sa) = (a.to_radians().cos() * sc, a.to_radians().sin() * sc);
        let mut r = eye();
        r[0][0] = ca;
        r[0][1] = sa;
        r[1][0] = -sa;
        r[1][1] = ca;
        let mut sh = eye();
        sh[0][1] = (-sp.shear + 2.0 * sp.shear * u(8)).to_radians().tan();
        sh[1][0] = (-sp.shear + 2.0 * sp.shear * u(9)).to_radians().tan();
        let mut t = eye();
        t[0][2] = ((0.5 - sp.translate) + 2.0 * sp.translate * u(10)) * s;
        t[1][2] = ((0.5 - sp.translate) + 2.0 * sp.translate * u(11)) * s;
        // (numpy's T @ S @ R @ C: left to right)
        p.m.push(matmul(&matmul(&matmul(&t, &sh), &r), &c));
        p.on.push(on);
        p.partners.push(partners);
        p.yc.push((s / 2.0 + u(4) * s) as i64);
        p.xc.push((s / 2.0 + u(5) * s) as i64);
        p.scale.push(sc);
        let g = sp.hsv.unwrap_or((0.0, 0.0, 0.0));
        p.gains.push([
            (2.0 * u(12) - 1.0) * g.0,
            (2.0 * u(13) - 1.0) * g.1,
            (2.0 * u(14) - 1.0) * g.2,
        ]);
        p.flip.push(u(15) < sp.fliplr);
    }
    p
}

fn eye() -> M3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// ultralytics Mosaic._mosaic4 for patch sizes (h, w) x 4 on a 2s canvas centred at (xc, yc): per
/// patch (x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b, padw, padh) (forebay.mosaic.layout).
pub fn mosaic_layout(s: i64, xc: i64, yc: i64, sizes: [(i64, i64); 4]) -> [[i64; 10]; 4] {
    let mut out = [[0i64; 10]; 4];
    for (i, &(h, w)) in sizes.iter().enumerate() {
        let (x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b);
        match i {
            0 => {
                (x1a, y1a, x2a, y2a) = ((xc - w).max(0), (yc - h).max(0), xc, yc);
                (x1b, y1b, x2b, y2b) = (w - (x2a - x1a), h - (y2a - y1a), w, h);
            }
            1 => {
                (x1a, y1a, x2a, y2a) = (xc, (yc - h).max(0), (xc + w).min(s * 2), yc);
                (x1b, y1b, x2b, y2b) = (0, h - (y2a - y1a), w.min(x2a - x1a), h);
            }
            2 => {
                (x1a, y1a, x2a, y2a) = ((xc - w).max(0), yc, xc, (s * 2).min(yc + h));
                (x1b, y1b, x2b, y2b) = (w - (x2a - x1a), 0, w, (y2a - y1a).min(h));
            }
            _ => {
                (x1a, y1a, x2a, y2a) = (xc, yc, (xc + w).min(s * 2), (s * 2).min(yc + h));
                (x1b, y1b, x2b, y2b) = (0, 0, w.min(x2a - x1a), (y2a - y1a).min(h));
            }
        }
        out[i] = [x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b, x1a - x1b, y1a - y1b];
    }
    out
}

/// One output's boxes (xyxy) and classes (forebay.mosaic.apply's box path): the patches' boxes
/// offset onto the canvas (mosaic: clipped to it, zero-area dropped), the corners through M,
/// clipped to the output, kept by ultralytics' box_candidates against the scaled box. `boxes[j]` /
/// `cls[j]`: image j's (n x 4 values, n).
pub fn mosaic_boxes(
    sp: &MosaicSpec,
    p: &MosaicParams,
    i: usize,
    sizes: &[(i64, i64)],
    boxes: &[Vec<f64>],
    cls: &[Vec<i64>],
) -> (Vec<[f64; 4]>, Vec<i64>) {
    let s = sp.imgsz as i64;
    let (mut bx, mut cl): (Vec<[f64; 4]>, Vec<i64>) = (vec![], vec![]);
    let push = |j: usize, pw: f64, ph: f64, bx: &mut Vec<[f64; 4]>, cl: &mut Vec<i64>| {
        for (q, b) in boxes[j].as_chunks::<4>().0.iter().enumerate() {
            bx.push([b[0] + pw, b[1] + ph, b[2] + pw, b[3] + ph]);
            cl.push(cls[j][q]);
        }
    };
    if !p.on[i] {
        push(i, 0.0, 0.0, &mut bx, &mut cl);
    } else {
        let idx = [i, p.partners[i][0], p.partners[i][1], p.partners[i][2]];
        let lay = mosaic_layout(s, p.xc[i], p.yc[i], idx.map(|j| sizes[j]));
        for (j, l) in idx.iter().zip(lay) {
            push(*j, l[8] as f64, l[9] as f64, &mut bx, &mut cl);
        }
        // ultralytics _cat_labels: clip to the mosaic, drop zero-area boxes.
        let lim = (2 * s) as f64;
        let (mut kb, mut kc) = (vec![], vec![]);
        for (b, c) in bx.iter().zip(&cl) {
            let b = b.map(|v| v.clamp(0.0, lim));
            if b[2] - b[0] > 0.0 && b[3] - b[1] > 0.0 {
                kb.push(b);
                kc.push(*c);
            }
        }
        (bx, cl) = (kb, kc);
    }
    let m = &p.m[i];
    let (mut ob, mut oc) = (vec![], vec![]);
    for (b, c) in bx.iter().zip(&cl) {
        let corners = [(b[0], b[1]), (b[2], b[3]), (b[0], b[3]), (b[2], b[1])];
        let mapped = corners.map(|(x, y)| {
            (
                x * m[0][0] + y * m[0][1] + m[0][2],
                x * m[1][0] + y * m[1][1] + m[1][2],
            )
        });
        let xs = mapped.map(|q| q.0);
        let ys = mapped.map(|q| q.1);
        let f = |v: [f64; 4], min: bool| {
            v.into_iter()
                .reduce(|a, b| if min { a.min(b) } else { a.max(b) })
                .unwrap()
        };
        let sf = s as f64;
        let nb = [
            f(xs, true).clamp(0.0, sf),
            f(ys, true).clamp(0.0, sf),
            f(xs, false).clamp(0.0, sf),
            f(ys, false).clamp(0.0, sf),
        ];
        // box_candidates(b x scale, nb): w, h > 2 px, area > 10%, aspect < 100.
        let sc = p.scale[i];
        let (w1, h1) = ((b[2] - b[0]) * sc, (b[3] - b[1]) * sc);
        let (w2, h2) = (nb[2] - nb[0], nb[3] - nb[1]);
        let eps = 1e-16;
        let ar = (w2 / (h2 + eps)).max(h2 / (w2 + eps));
        if w2 > 2.0 && h2 > 2.0 && w2 * h2 / (w1 * h1 + eps) > 0.1 && ar < 100.0 {
            ob.push(nb);
            oc.push(*c);
        }
    }
    if p.flip[i] {
        let sf = s as f64;
        for b in &mut ob {
            *b = [sf - b[2], b[1], sf - b[0], b[3]];
        }
    }
    (ob, oc)
}

/// OpenCV's 8-bit RGB -> HSV division tables (hsv_shift 12): sdiv[256], hdiv[256].
pub fn mosaic_hsv_tables() -> Vec<i32> {
    let div = |num: f64| -> Vec<i32> {
        std::iter::once(0)
            .chain((1..256).map(|i| (num / i as f64).round_ties_even() as i32))
            .collect()
    };
    let mut t = div((255i64 << 12) as f64);
    t.extend(div((180i64 << 12) as f64 / 6.0));
    t
}

/// One batch's Mosaic kernel tables and output boxes (forebay.kernels.mosaic.mosaic_compose's
/// inputs): per image the inverse matrix rows (prm [6] f64), the 4 tiles (rect [28] i32: x1a, y1a,
/// x2a, y2a, source, x1b - x1a, y1b - y1a), RandomHSV's LUTs (lut [768] u8) and flip; the boxes
/// [m x 4] and classes [m] after the transform.
#[derive(Clone, Debug, Default)]
pub struct MosaicTables {
    pub prm: Vec<f64>,
    pub rect: Vec<i32>,
    pub lut: Vec<u8>,
    pub flip: Vec<i32>,
    pub boxes: Vec<Vec<f32>>,
    pub cls: Vec<Vec<i64>>,
}

/// [`MosaicTables`] of a batch: images of `sizes` (h, w) letterboxed into s x s, per image boxes
/// (flat xyxy) and classes.
pub fn mosaic_tables(
    spec: &MosaicSpec,
    draws: &[u64],
    sizes: &[(i64, i64)],
    boxes: &[Vec<f64>],
    cls: &[Vec<i64>],
) -> Result<MosaicTables, String> {
    let b = draws.len();
    let s = spec.imgsz as i64;
    if sizes.len() != b || boxes.len() != b || cls.len() != b {
        return Err(format!("mosaic: {b} sizes / boxes / classes expected"));
    }
    if b < 4 {
        return Err(format!(
            "mosaic: a batch of at least 4 images (partners from the batch), got {b}"
        ));
    }
    for j in 0..b {
        if boxes[j].len() != 4 * cls[j].len() {
            return Err(format!(
                "mosaic: image {j}: {} box values for {} classes",
                boxes[j].len(),
                cls[j].len()
            ));
        }
    }
    let p = mosaic_params(spec, draws);
    let mut t = MosaicTables {
        prm: Vec::with_capacity(b * 6),
        rect: Vec::with_capacity(b * 28),
        lut: Vec::with_capacity(b * 768),
        ..Default::default()
    };
    for i in 0..b {
        let mi = inv3(&p.m[i]);
        t.prm.extend_from_slice(&mi[0]);
        t.prm.extend_from_slice(&mi[1]);
        if p.on[i] {
            let idx = [i, p.partners[i][0], p.partners[i][1], p.partners[i][2]];
            let lay = mosaic_layout(s, p.xc[i], p.yc[i], idx.map(|j| sizes[j]));
            for (j, l) in idx.iter().zip(lay) {
                t.rect.extend(
                    [l[0], l[1], l[2], l[3], *j as i64, l[4] - l[0], l[5] - l[1]].map(|x| x as i32),
                );
            }
        } else {
            // Without the mosaic: the s x s image itself at the canvas origin.
            t.rect.extend([0, 0, s as i32, s as i32, i as i32, 0, 0]);
            t.rect.extend([0i32; 21]);
        }
        // ultralytics RandomHSV's LUTs (numpy: float64, astype(uint8) truncates).
        let g = p.gains[i];
        for x in 0..256 {
            t.lut
                .push(((x as f64 + g[0] * 180.0).rem_euclid(180.0)) as u8);
        }
        for (c, gain) in g.iter().enumerate().skip(1) {
            for x in 0..256 {
                // (saturation's 0 stays 0)
                t.lut.push(if c == 1 && x == 0 {
                    0
                } else {
                    (x as f64 * (gain + 1.0)).clamp(0.0, 255.0) as u8
                });
            }
        }
        let (ob, oc) = mosaic_boxes(spec, &p, i, sizes, boxes, cls);
        t.boxes
            .push(ob.iter().flatten().map(|&x| x as f32).collect());
        t.cls.push(oc);
    }
    t.flip = p.flip.iter().map(|&f| f as i32).collect();
    Ok(t)
}

// ---------------------------------------------------------------------------------------------
// The geometric targets' layouts and per-image tables (forebay.kernels.geometric's inputs): one
// definition for the GPU executor (forebay_augment::geometric_exec) and the CPU one (forebay_augment::geometric).

/// How a dense target's dims read as [images, C, H, W] (forebay.kinds' layouts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseLayout {
    /// [N, H, W] (one channel).
    Nhw,
    Nchw,
    Nhwc,
}

/// A dense target read as [images, C, H, W]: clips ([B, T, ...]) merge B and T.
#[derive(Clone, Debug)]
pub struct Dense {
    pub layout: DenseLayout,
    /// Frames per sample (1 without a T dim).
    pub frames: i64,
    pub video: bool,
    /// (images, C, H, W) and their element strides.
    pub dims: [i64; 4],
    pub strides: [i64; 4],
}

fn geo_check(cond: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if cond {
        Ok(())
    } else {
        Err(format!("geometric: {}", what()))
    }
}

/// The [images, C, H, W] reading of a `role` target of `shape` / element `strides` for
/// `samples` samples: [B, (T,) C, H, W], [B, (T,) H, W, C] (C of 1, 3 or 4; a vector field's 2
/// or 3) or [B, (T,) H, W].
pub fn dense(shape: &[i64], strides: &[i64], role: Role, samples: i64) -> Result<Dense, String> {
    let (sh, st) = (shape, strides);
    let video = sh.len() == 5;
    let (frames, n, n_stride, rest, rest_st) = if video {
        geo_check(st[0] == sh[1] * st[1] || sh[1] == 1, || {
            format!("{role:?}: clip dims B, T of {sh:?} (strides {st:?}) do not merge")
        })?;
        (sh[1], sh[0] * sh[1], st[1], &sh[2..], &st[2..])
    } else if sh.len() >= 3 {
        (1, sh[0], st[0], &sh[1..], &st[1..])
    } else {
        return Err(format!(
            "geometric: {role:?} targets are [B, (T,) C, H, W], [B, (T,) H, W, C] or [B, (T,) H, W]; got {sh:?}"
        ));
    };
    geo_check(sh.first() == Some(&samples), || {
        format!("{role:?}: {samples} samples expected, got shape {sh:?}")
    })?;
    let chan = |c: i64| matches!(c, 1 | 3 | 4);
    let (layout, dims, strides) = match rest.len() {
        2 => (
            DenseLayout::Nhw,
            [n, 1, rest[0], rest[1]],
            [n_stride, 0, rest_st[0], rest_st[1]],
        ),
        3 => {
            let (a, b, c) = (rest[0], rest[1], rest[2]);
            let nhwc = if role == Role::VectorField {
                matches!(c, 2 | 3)
            } else {
                !(chan(a) && !chan(c)) && chan(c)
            };
            if nhwc {
                (
                    DenseLayout::Nhwc,
                    [n, c, a, b],
                    [n_stride, rest_st[2], rest_st[0], rest_st[1]],
                )
            } else {
                (
                    DenseLayout::Nchw,
                    [n, a, b, c],
                    [n_stride, rest_st[0], rest_st[1], rest_st[2]],
                )
            }
        }
        _ => {
            return Err(format!(
                "geometric: {role:?} targets are [B, (T,) C, H, W], [B, (T,) H, W, C] or [B, (T,) H, W]; got {sh:?}"
            ));
        }
    };
    Ok(Dense {
        layout,
        frames,
        video,
        dims,
        strides,
    })
}

impl Dense {
    /// The output for (ch, cw): contiguous in the input's layout; (stored shape, [N, C, ch, cw]
    /// strides).
    pub fn output(&self, ch: i64, cw: i64) -> (Vec<i64>, [i64; 4]) {
        let [n, c, _, _] = self.dims;
        let (inner, st): (Vec<i64>, [i64; 4]) = match self.layout {
            DenseLayout::Nhw => (vec![ch, cw], [ch * cw, 0, cw, 1]),
            DenseLayout::Nchw => (vec![c, ch, cw], [c * ch * cw, ch * cw, cw, 1]),
            DenseLayout::Nhwc => (vec![ch, cw, c], [ch * cw * c, 1, cw * c, c]),
        };
        let mut shape = if self.video {
            vec![n / self.frames, self.frames]
        } else {
            vec![n]
        };
        shape.extend(inner);
        (shape, st)
    }
}

/// geometric_warp's float32 parameters per image, before its maps to the images between
/// RandAugment's layers (BETWEEN_PARAMS each).
pub const WARP_PARAMS: usize = 19;
/// The first two rows of one such map.
pub const BETWEEN_PARAMS: usize = 6;

/// geometric_warp's parameters of a `role` target with `channels` channels, per image (`frames`
/// per sample): inv (6), affine_inv (6), a vector field's forward linear map (4: the affine's,
/// then the drawn scale and flips), the image fill (3; / 255 unless
/// `u8_values`), then the maps to the images between RandAugment's layers (6 each).
pub fn warp_params(
    g: &GeoParams,
    role: Role,
    channels: i64,
    frames: usize,
    u8_values: bool,
) -> Vec<f32> {
    let n = g.inv.len();
    let len = WARP_PARAMS + g.n_between * BETWEEN_PARAMS;
    let put = |to: &mut [f32], row: &[f64]| {
        for (t, &v) in to.iter_mut().zip(row) {
            *t = v as f32;
        }
    };
    let mut prm = vec![0f32; n * frames * len];
    for i in 0..n * frames {
        let s = i / frames;
        let p = &mut prm[i * len..(i + 1) * len];
        let (inv, ai) = (&g.inv[s], &g.affine_inv[s]);
        put(&mut p[..3], &inv[0]);
        put(&mut p[3..6], &inv[1]);
        put(&mut p[6..9], &ai[0]);
        put(&mut p[9..12], &ai[1]);
        if role == Role::VectorField {
            // (RAFT scales flow by the draw, not the rounded size)
            let a = inv3(ai);
            let (sx, sy) = (g.sx[s] * g.fx[s], g.sy[s] * g.fy[s]);
            let l = [a[0][0] * sx, a[0][1] * sy, a[1][0] * sx, a[1][1] * sy];
            put(&mut p[12..16], &l);
        }
        if role == Role::Image && channels == 3 {
            let scale = if u8_values { 1.0 } else { 255.0 };
            for k in 0..3 {
                p[16 + k] = (g.fill[k] / scale) as f32;
            }
        }
        let maps = &g.between[s * g.n_between..(s + 1) * g.n_between];
        for (q, m) in p[WARP_PARAMS..].chunks_mut(BETWEEN_PARAMS).zip(maps) {
            put(&mut q[..3], &m[0]);
            put(&mut q[3..], &m[1]);
        }
    }
    prm
}

/// geometric_warp's flags (WarpFlag bits) of a `role` target.
pub fn warp_flags(g: &GeoParams, role: Role) -> i64 {
    let mut flags = 0;
    if role == Role::Mask {
        flags |= WarpFlag::Nearest as i64;
    }
    if role == Role::VectorField {
        flags |= WarpFlag::Vector as i64;
    }
    if g.affine {
        flags |= WarpFlag::Affine as i64;
    }
    flags
}

/// The forward maps of point / box targets per sample (float32 [3, 3]): pixel-index points
/// conjugated by the half-pixel shift, T(-1/2) F T(+1/2) (an integer coordinate is a pixel
/// centre).
pub fn point_maps(g: &GeoParams, role: Role) -> Vec<f32> {
    let half = |d: f64| -> M3 { [[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]] };
    g.fwd
        .iter()
        .map(|f| match role {
            Role::PointsIndex => matmul(&matmul(&half(-0.5), f), &half(0.5)),
            _ => *f,
        })
        .flat_map(|f| f.into_iter().flatten())
        .map(|v| v as f32)
        .collect()
}

/// HFlip's point permutation of `k` points (`pairs` swapped) and, per sample, whether it applies
/// (a flipped sample, with pairs).
pub fn point_perm(
    pairs: &[(u32, u32)],
    k: i64,
    g: &GeoParams,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    let mut perm: Vec<i32> = (0..k as i32).collect();
    for &(a, b) in pairs {
        geo_check((a as i64) < k && (b as i64) < k, || {
            format!("HFlip pair ({a}, {b}) out of range for {k} points")
        })?;
        perm.swap(a as usize, b as usize);
    }
    let flip =
        g.fx.iter()
            .map(|&f| (f < 0.0 && !pairs.is_empty()) as i32)
            .collect();
    Ok((perm, flip))
}

/// The camera-matrix maps per sample (float64 [3, 3]): K' = M K, M the forward map between
/// OpenCV's pixel-centre convention (integer coordinates) and forebay's (+ 0.5).
pub fn intrinsics_maps(g: &GeoParams) -> Vec<f64> {
    let shift = |d: f64| -> M3 { [[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]] };
    g.fwd
        .iter()
        .flat_map(|f| matmul(&matmul(&shift(-0.5), f), &shift(0.5)))
        .flatten()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the keyed uniform from the definition `(mix(draw ^ mix(((op << 8) | k) * 0x632BE59BD9B4E019)) >> 11) / 2^53`,
    /// computed with plain Python integers; forebay.random.uniform returns the same values.
    #[test]
    fn uniform_matches_python() {
        assert_eq!(uniform(7, 3, 1), 0.6623042795728038);
        assert_eq!(uniform(0, 1, 0), 0.5676123378002089);
        assert_eq!(uniform(u64::MAX, 48, 2), 0.45747104891009926);
    }

    #[test]
    fn uniform_depends_on_every_input() {
        let base = uniform(7, 3, 1);
        assert_ne!(base, uniform(8, 3, 1));
        assert_ne!(base, uniform(7, 4, 1));
        assert_ne!(base, uniform(7, 3, 2));
        assert_eq!(base, uniform(7, 3, 1));
    }

    fn ra(ops: &[RaOp], n: u32) -> RaSpec {
        RaSpec {
            ops: ops.to_vec(),
            n,
            m: 9.0,
            mstd: 0.5,
            p: 1.0,
            mmax: 10.0,
            fill: [124, 116, 104],
            translate_pct: 0.45,
        }
    }

    /// The composed map takes an output point where the layers' maps take it one after the other.
    #[test]
    fn randaugment_layers_compose() {
        let ops = [
            RaOp::Rotate,
            RaOp::Invert,
            RaOp::ShearX,
            RaOp::TranslateYRel,
        ];
        let (spec, keys, w, h) = (ra(&ops, 3), [1u64, 2, 3, 4, 5, 6, 7, 8], 40.0, 30.0);
        let g = geometric_params(&[GeoOp::RandAugment { spec: spec.clone() }], &keys, 30, 40);
        let g = g.unwrap();
        assert_eq!((g.n_between, g.between.len()), (2, 16));
        for (s, layers) in randaugment_draws(&spec, &keys).into_iter().enumerate() {
            let mut at = (11.5, 7.5);
            let mut seen = Vec::new();
            for (op, arg) in layers.into_iter().rev() {
                if let Some(op) = op.filter(|o| o.kind() == RaKind::Geo) {
                    let m = ra_geo_matrix(op, arg, w, h);
                    at = (
                        m[0] * at.0 + m[1] * at.1 + m[2],
                        m[3] * at.0 + m[4] * at.1 + m[5],
                    );
                    seen.push(at);
                }
            }
            let near = |m: &M3, (x, y): (f64, f64)| {
                let q = |r: &[f64; 3]| r[0] * 11.5 + r[1] * 7.5 + r[2];
                (q(&m[0]) - x).abs() < 1e-9 && (q(&m[1]) - y).abs() < 1e-9
            };
            assert!(near(&g.inv[s], at));
            seen.pop();
            for (m, at) in g.between[s * 2..].iter().zip(seen) {
                assert!(near(m, at));
            }
        }
    }

    #[test]
    fn randaugment_takes_no_other_geometric_op() {
        let spec = ra(&[RaOp::Rotate], 1);
        let ops = [GeoOp::VFlip { p: 0.5 }, GeoOp::RandAugment { spec }];
        assert!(geometric_params(&ops, &[0], 8, 8).is_err());
    }

    #[test]
    fn inverse_is_inverse() {
        let m = affine_inverse(17.0, 3.0, -2.0, 1.2, 5.0, -3.0);
        let p = matmul(&m, &inv3(&m));
        for (i, row) in p.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }
}
