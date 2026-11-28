//! Run-time selection of the per-image bodies' instruction set.

/// Whether this CPU runs the AVX2 + FMA bodies (x86-64; detected once, then cached by std).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Define `$name(args)`: `$body` (an `#[inline(always)]` function of the same arguments) compiled
/// for the baseline and, on x86-64, for AVX2 + FMA, the latter used when the CPU has them.
macro_rules! multiversion {
    ($vis:vis fn $name:ident [$($g:tt)*] ($($a:ident : $t:ty),* $(,)?) => $body:ident $([$($gb:tt)*])?) => {
        $vis fn $name<$($g)*>($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn fast<$($g)*>($($a: $t),*) {
                    $body $(::<$($gb)*>)? ($($a),*)
                }
                if crate::simd::avx2_fma() {
                    // SAFETY: the CPU has AVX2 and FMA (checked just above).
                    return unsafe { fast $(::<$($gb)*>)? ($($a),*) };
                }
            }
            $body $(::<$($gb)*>)? ($($a),*)
        }
    };
}
pub(crate) use multiversion;
