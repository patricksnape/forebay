//! Element types: the float storage types of image batches ([`FloatElem`]) and the dtypes the
//! geometric warp resamples ([`WarpElem`]), with the GPU kernels' conversions.
use half::{bf16, f16};

/// A float storage type (float32, bfloat16, float16): read as float32, written from float32
/// rounding to nearest, ties to even (Triton's `.to()` and PyTorch's casts).
pub trait FloatElem: Copy + Send + Sync + Default + 'static {
    fn from_f32(v: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl FloatElem for f32 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

impl FloatElem for bf16 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        bf16::from_f32(v)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        bf16::to_f32(self)
    }
}

impl FloatElem for f16 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        f16::from_f32(v)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
}

/// A dtype geometric_warp resamples: loaded as float32 (`.to(tl.float32)`), stored back as the
/// kernel stores it (uint8: rounded half to even and clamped to 0..255; other integers truncated
/// toward zero; floats rounded to nearest).
pub trait WarpElem: Copy + Send + Sync + Default + 'static {
    /// The value as float32.
    fn load(self) -> f32;
    /// A float32 value stored as this dtype.
    fn store(v: f32) -> Self;
    /// Whether this is uint8 (geometric_warp's OUT_U8 rounding).
    const U8: bool = false;
}

impl WarpElem for u8 {
    #[inline(always)]
    fn load(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn store(v: f32) -> Self {
        v.round_ties_even().clamp(0.0, 255.0) as u8
    }
    const U8: bool = true;
}

macro_rules! warp_int {
    ($($t:ty),*) => {$(
        impl WarpElem for $t {
            #[inline(always)]
            fn load(self) -> f32 {
                self as f32
            }
            #[inline(always)]
            fn store(v: f32) -> Self {
                v as $t
            }
        }
    )*};
}
warp_int!(u16, i16, i32, i64);

macro_rules! warp_float {
    ($($t:ty),*) => {$(
        impl WarpElem for $t {
            #[inline(always)]
            fn load(self) -> f32 {
                FloatElem::to_f32(self)
            }
            #[inline(always)]
            fn store(v: f32) -> Self {
                <$t as FloatElem>::from_f32(v)
            }
        }
    )*};
}
warp_float!(f32, bf16, f16);
