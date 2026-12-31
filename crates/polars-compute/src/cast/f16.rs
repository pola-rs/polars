use std::mem::MaybeUninit;

use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::datatypes::ArrowDataType;
use polars_error::PolarsResult;
use polars_utils::float16::pf16;

#[inline]
fn alloc_and_fill<S, T>(src: &[S], fill: fn(&[S], &mut [MaybeUninit<T>])) -> Vec<T> {
    let len = src.len();
    let mut out = Vec::with_capacity(len);
    fill(src, &mut out.spare_capacity_mut()[..len]);
    // SAFETY: `fill` initializes all `len` elements.
    unsafe { out.set_len(len) };
    out
}

#[inline]
fn f32_to_f16_scalar(src: &[f32], dst: &mut [MaybeUninit<pf16>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(pf16(half::f16::from_f32(s)));
    }
}

#[inline]
fn f16_to_f32_scalar(src: &[pf16], dst: &mut [MaybeUninit<f32>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(s.0.to_f32());
    }
}

#[inline]
fn f16_to_f64_scalar(src: &[pf16], dst: &mut [MaybeUninit<f64>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(s.0.to_f64());
    }
}

fn f32_to_f16_into(src: &[f32], dst: &mut [MaybeUninit<pf16>]) {
    #[cfg(target_arch = "x86_64")]
    {
        if polars_utils::cpuid::is_avx512_enabled() {
            // SAFETY: `is_avx512_enabled()` verifies `avx512f` at runtime.
            unsafe { x86::f32_to_f16_avx512(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: `avx` and `f16c` verified at runtime.
            unsafe { x86::f32_to_f16_f16c(src, dst) };
            return;
        }
    }
    f32_to_f16_scalar(src, dst);
}

fn f16_to_f32_into(src: &[pf16], dst: &mut [MaybeUninit<f32>]) {
    #[cfg(target_arch = "x86_64")]
    {
        if polars_utils::cpuid::is_avx512_enabled() {
            // SAFETY: `is_avx512_enabled()` verifies `avx512f` at runtime.
            unsafe { x86::f16_to_f32_avx512(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: `avx` and `f16c` verified at runtime.
            unsafe { x86::f16_to_f32_f16c(src, dst) };
            return;
        }
    }
    f16_to_f32_scalar(src, dst);
}

fn f16_to_f64_into(src: &[pf16], dst: &mut [MaybeUninit<f64>]) {
    #[cfg(target_arch = "x86_64")]
    {
        if polars_utils::cpuid::is_avx512_enabled() {
            // SAFETY: `is_avx512_enabled()` verifies `avx512f` at runtime.
            unsafe { x86::f16_to_f64_avx512(src, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: `avx` and `f16c` verified at runtime.
            unsafe { x86::f16_to_f64_f16c(src, dst) };
            return;
        }
    }
    f16_to_f64_scalar(src, dst);
}

pub(super) fn cast_f32_to_f16_dyn(
    from: &dyn Array,
    to_type: &ArrowDataType,
) -> PolarsResult<Box<dyn Array>> {
    let from = from.as_any().downcast_ref::<PrimitiveArray<f32>>().unwrap();
    let values = alloc_and_fill(from.values().as_slice(), f32_to_f16_into);
    Ok(Box::new(PrimitiveArray::<pf16>::new(
        to_type.clone(),
        values.into(),
        from.validity().cloned(),
    )))
}

pub(super) fn cast_f16_to_f32_dyn(
    from: &dyn Array,
    to_type: &ArrowDataType,
) -> PolarsResult<Box<dyn Array>> {
    let from = from
        .as_any()
        .downcast_ref::<PrimitiveArray<pf16>>()
        .unwrap();
    let values = alloc_and_fill(from.values().as_slice(), f16_to_f32_into);
    Ok(Box::new(PrimitiveArray::<f32>::new(
        to_type.clone(),
        values.into(),
        from.validity().cloned(),
    )))
}

pub(super) fn cast_f16_to_f64_dyn(
    from: &dyn Array,
    to_type: &ArrowDataType,
) -> PolarsResult<Box<dyn Array>> {
    let from = from
        .as_any()
        .downcast_ref::<PrimitiveArray<pf16>>()
        .unwrap();
    let values = alloc_and_fill(from.values().as_slice(), f16_to_f64_into);
    Ok(Box::new(PrimitiveArray::<f64>::new(
        to_type.clone(),
        values.into(),
        from.validity().cloned(),
    )))
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    use polars_utils::float16::pf16;

    use super::{f16_to_f32_scalar, f16_to_f64_scalar, f32_to_f16_scalar};

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f32_to_f16_avx512(src: &[f32], dst: &mut [MaybeUninit<pf16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut u16;
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let v0 = _mm512_loadu_ps(sp.add(i));
                let v1 = _mm512_loadu_ps(sp.add(i + 16));
                let h0 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v0);
                let h1 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v1);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, h0);
                _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, h1);
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let v = _mm512_loadu_ps(sp.add(i));
                let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, h);
            }
            i += 16;
        }
        if i < len {
            f32_to_f16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx", enable = "f16c")]
    pub(super) unsafe fn f32_to_f16_f16c(src: &[f32], dst: &mut [MaybeUninit<pf16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut u16;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let v0 = _mm256_loadu_ps(sp.add(i));
                let v1 = _mm256_loadu_ps(sp.add(i + 8));
                let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v0);
                let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v1);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, h0);
                _mm_storeu_si128(dp.add(i + 8) as *mut __m128i, h1);
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let v = _mm256_loadu_ps(sp.add(i));
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, h);
            }
            i += 8;
        }
        if i < len {
            f32_to_f16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f16_to_f32_avx512(src: &[pf16], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut f32;
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let h0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let h1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
                _mm512_storeu_ps(dp.add(i), _mm512_cvtph_ps(h0));
                _mm512_storeu_ps(dp.add(i + 16), _mm512_cvtph_ps(h1));
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let h = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                _mm512_storeu_ps(dp.add(i), _mm512_cvtph_ps(h));
            }
            i += 16;
        }
        if i < len {
            f16_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx", enable = "f16c")]
    pub(super) unsafe fn f16_to_f32_f16c(src: &[pf16], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut f32;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let h0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let h1 = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
                _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(h0));
                _mm256_storeu_ps(dp.add(i + 8), _mm256_cvtph_ps(h1));
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let h = _mm_loadu_si128(sp.add(i) as *const __m128i);
                _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(h));
            }
            i += 8;
        }
        if i < len {
            f16_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    /// Fused `f16 -> f64` (`vcvtph2ps` -> `vcvtps2pd`), 16 elements/iter using pure `avx512f`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f16_to_f64_avx512(src: &[pf16], dst: &mut [MaybeUninit<f64>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut f64;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let h = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let f = _mm512_cvtph_ps(h);
                let lo = _mm512_castps512_ps256(f);
                let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(f)));
                _mm512_storeu_pd(dp.add(i), _mm512_cvtps_pd(lo));
                _mm512_storeu_pd(dp.add(i + 8), _mm512_cvtps_pd(hi));
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let h128 = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let h = _mm256_zextsi128_si256(h128);
                let f = _mm512_cvtph_ps(h);
                let lo = _mm512_castps512_ps256(f);
                _mm512_storeu_pd(dp.add(i), _mm512_cvtps_pd(lo));
            }
            i += 8;
        }
        if i < len {
            f16_to_f64_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx", enable = "f16c")]
    pub(super) unsafe fn f16_to_f64_f16c(src: &[pf16], dst: &mut [MaybeUninit<f64>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut f64;
        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let h = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let f = _mm256_cvtph_ps(h);
                let d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(f));
                let d1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(f));
                _mm256_storeu_pd(dp.add(i), d0);
                _mm256_storeu_pd(dp.add(i + 4), d1);
            }
            i += 8;
        }
        if i < len {
            f16_to_f64_scalar(&src[i..len], &mut dst[i..len]);
        }
    }
}

#[cfg(test)]
mod tests {
    use polars_arrow::bitmap::Bitmap;

    use super::*;
    use crate::cast::{CastOptionsImpl, cast};

    fn assert_f32_eq_or_nan(got: f32, want: f32) {
        if want.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    fn assert_f64_eq_or_nan(got: f64, want: f64) {
        if want.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    fn assert_f16_eq_or_nan(got: pf16, want: pf16) {
        if want.0.is_nan() {
            assert!(got.0.is_nan());
        } else {
            assert_eq!(got.0.to_bits(), want.0.to_bits());
        }
    }

    #[test]
    fn exhaustive_all_65536_f16_patterns_and_validity() {
        let all_f16: Vec<pf16> = (0u16..=u16::MAX)
            .map(|b| pf16(half::f16::from_bits(b)))
            .collect();
        let validity: Bitmap = (0..all_f16.len()).map(|i| i % 3 != 0).collect();

        for offset in [0usize, 1, 7] {
            let slice = all_f16[offset..].to_vec();
            let val_slice = validity.clone().sliced(offset, slice.len());
            let arr = PrimitiveArray::<pf16>::new(
                ArrowDataType::Float16,
                slice.clone().into(),
                Some(val_slice.clone()),
            );

            let out32 = cast(&arr, &ArrowDataType::Float32, CastOptionsImpl::default()).unwrap();
            let out32 = out32
                .as_any()
                .downcast_ref::<PrimitiveArray<f32>>()
                .unwrap();
            assert_eq!(out32.validity(), Some(&val_slice));
            for (&g, &s) in out32.values().iter().zip(slice.iter()) {
                assert_f32_eq_or_nan(g, s.0.to_f32());
            }

            let out64 = cast(&arr, &ArrowDataType::Float64, CastOptionsImpl::default()).unwrap();
            let out64 = out64
                .as_any()
                .downcast_ref::<PrimitiveArray<f64>>()
                .unwrap();
            assert_eq!(out64.validity(), Some(&val_slice));
            for (&g, &s) in out64.values().iter().zip(slice.iter()) {
                assert_f64_eq_or_nan(g, s.0.to_f64());
            }
        }
    }

    #[test]
    fn f32_to_f16_rounding_edges_and_tails() {
        let mut vals = vec![
            0.0f32,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFF80_0001),
            f32::from_bits(0x7FC0_1234),
            f32::MAX,
            f32::MIN,
            65504.0,
            65519.0,
            65520.0,
            -65520.0,
            6.103_515_6e-5,
            5.960_464_5e-8,
            2.980_232_2e-8,
            8.940_697e-8,
        ];
        // Exact half-ULP ties-to-even midpoints (normal & subnormal, +/-)
        for bits in (0u16..0x7C00).step_by(37) {
            let a = half::f16::from_bits(bits).to_f32();
            let b = half::f16::from_bits(bits + 1).to_f32();
            let mid = 0.5 * (a + b);
            vals.push(mid);
            vals.push(-mid);
            vals.push(f32::from_bits(mid.to_bits().saturating_sub(1)));
            vals.push(f32::from_bits(mid.to_bits().saturating_add(1)));
        }
        for i in 0..1024u32 {
            vals.push(f32::from_bits(i.wrapping_mul(2_654_435_761)));
        }
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, vals.len()] {
            let slice = vals[..len].to_vec();
            let arr = PrimitiveArray::<f32>::from_vec(slice.clone());
            let out = cast(&arr, &ArrowDataType::Float16, CastOptionsImpl::default()).unwrap();
            let out = out.as_any().downcast_ref::<PrimitiveArray<pf16>>().unwrap();
            for (&g, &s) in out.values().iter().zip(slice.iter()) {
                assert_f16_eq_or_nan(g, pf16(half::f16::from_f32(s)));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_f16c_and_avx512_tiers_match_scalar() {
        let src_f16: Vec<pf16> = (0u16..4095)
            .map(|i| pf16(half::f16::from_bits(i.wrapping_mul(17))))
            .collect();
        let src_f32: Vec<f32> = src_f16.iter().map(|&x| x.0.to_f32()).collect();
        let len = src_f16.len();

        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("f16c")
        {
            let mut o16 = vec![MaybeUninit::uninit(); len];
            let mut o32 = vec![MaybeUninit::uninit(); len];
            let mut o64 = vec![MaybeUninit::uninit(); len];
            unsafe {
                x86::f32_to_f16_f16c(&src_f32, &mut o16);
                x86::f16_to_f32_f16c(&src_f16, &mut o32);
                x86::f16_to_f64_f16c(&src_f16, &mut o64);
            }
            for i in 0..len {
                assert_f16_eq_or_nan(
                    unsafe { o16[i].assume_init() },
                    pf16(half::f16::from_f32(src_f32[i])),
                );
                assert_f32_eq_or_nan(unsafe { o32[i].assume_init() }, src_f16[i].0.to_f32());
                assert_f64_eq_or_nan(unsafe { o64[i].assume_init() }, src_f16[i].0.to_f64());
            }
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            let mut o16 = vec![MaybeUninit::uninit(); len];
            let mut o32 = vec![MaybeUninit::uninit(); len];
            let mut o64 = vec![MaybeUninit::uninit(); len];
            unsafe {
                x86::f32_to_f16_avx512(&src_f32, &mut o16);
                x86::f16_to_f32_avx512(&src_f16, &mut o32);
                x86::f16_to_f64_avx512(&src_f16, &mut o64);
            }
            for i in 0..len {
                assert_f16_eq_or_nan(
                    unsafe { o16[i].assume_init() },
                    pf16(half::f16::from_f32(src_f32[i])),
                );
                assert_f32_eq_or_nan(unsafe { o32[i].assume_init() }, src_f16[i].0.to_f32());
                assert_f64_eq_or_nan(unsafe { o64[i].assume_init() }, src_f16[i].0.to_f64());
            }
        }
    }
}
