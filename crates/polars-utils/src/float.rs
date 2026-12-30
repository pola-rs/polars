use crate::float16::pf16;

// TODO: rename to FloatOps.
/// # Safety
/// Unsafe code downstream relies on the correct is_float call.
pub unsafe trait IsFloat: private::Sealed + Sized {
    #[inline]
    fn is_float() -> bool {
        false
    }

    #[inline]
    fn is_f16() -> bool {
        false
    }

    #[inline]
    fn is_f32() -> bool {
        false
    }

    #[inline]
    fn is_f64() -> bool {
        false
    }

    fn nan_value() -> Self {
        unimplemented!()
    }

    fn pos_inf_value() -> Self {
        unimplemented!()
    }

    fn neg_inf_value() -> Self {
        unimplemented!()
    }

    #[allow(clippy::wrong_self_convention)]
    #[inline]
    fn is_nan(&self) -> bool
    where
        Self: Sized,
    {
        false
    }
    #[allow(clippy::wrong_self_convention)]
    #[inline]
    fn is_finite(&self) -> bool
    where
        Self: Sized,
    {
        true
    }

    /// Converts to the largest `f64` less than or equal to `self`.
    fn to_f64_floor(self) -> f64 {
        unimplemented!()
    }

    /// Converts to the smallest `f64` greater than or equal to `self`.
    fn to_f64_ceil(self) -> f64 {
        unimplemented!()
    }
}

/// Returns how many low bits must be cleared from an integer with
/// `significant_bits` significant bits for it to fit exactly in an `f64`.
#[inline(always)]
fn f64_excess_bits(significant_bits: u32) -> u32 {
    significant_bits.saturating_sub(f64::MANTISSA_DIGITS)
}

macro_rules! impl_is_float_signed {
    ($T:ty) => {
        unsafe impl IsFloat for $T {
            #[inline]
            fn to_f64_floor(self) -> f64 {
                if const { <$T>::BITS <= f64::MANTISSA_DIGITS } {
                    return self as f64;
                }
                let magnitude = self ^ (self >> (<$T>::BITS - 1));
                let s = f64_excess_bits(<$T>::BITS - magnitude.leading_zeros());
                // Clearing the low bits rounds towards negative infinity.
                (self & !((1 << s) - 1)) as f64
            }

            #[inline]
            fn to_f64_ceil(self) -> f64 {
                if const { <$T>::BITS <= f64::MANTISSA_DIGITS } {
                    return self as f64;
                }
                let magnitude = self ^ (self >> (<$T>::BITS - 1));
                let s = f64_excess_bits(<$T>::BITS - magnitude.leading_zeros());
                let low = (1 << s) - 1;
                let carry = ((self & low != 0) as $T) << s;
                // Only saturates if the result is 2^(BITS - 1), which MAX rounds to.
                (self & !low).saturating_add(carry) as f64
            }
        }
    };
}

macro_rules! impl_is_float_unsigned {
    ($T:ty) => {
        unsafe impl IsFloat for $T {
            #[inline]
            fn to_f64_floor(self) -> f64 {
                if const { <$T>::BITS <= f64::MANTISSA_DIGITS } {
                    return self as f64;
                }
                let s = f64_excess_bits(<$T>::BITS - self.leading_zeros());
                (self & !((1 << s) - 1)) as f64
            }

            #[inline]
            fn to_f64_ceil(self) -> f64 {
                if const { <$T>::BITS <= f64::MANTISSA_DIGITS } {
                    return self as f64;
                }
                let s = f64_excess_bits(<$T>::BITS - self.leading_zeros());
                let low = (1 << s) - 1;
                let carry = ((self & low != 0) as $T) << s;
                // Only saturates if the result is 2^BITS, which MAX rounds to.
                (self & !low).saturating_add(carry) as f64
            }
        }
    };
}

impl_is_float_signed!(i8);
impl_is_float_signed!(i16);
impl_is_float_signed!(i32);
impl_is_float_signed!(i64);
impl_is_float_signed!(i128);
impl_is_float_unsigned!(u8);
impl_is_float_unsigned!(u16);
impl_is_float_unsigned!(u32);
impl_is_float_unsigned!(u64);
impl_is_float_unsigned!(u128);
impl_is_float_unsigned!(usize);
unsafe impl IsFloat for &str {}
unsafe impl IsFloat for &[u8] {}
unsafe impl IsFloat for bool {}
unsafe impl<T: IsFloat> IsFloat for Option<T> {}

mod private {
    use super::*;

    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for i128 {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for u128 {}
    impl Sealed for usize {}
    impl Sealed for pf16 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for &str {}
    impl Sealed for &[u8] {}
    impl Sealed for bool {}
    impl<T: Sealed> Sealed for Option<T> {}
}

macro_rules! impl_is_float {
    ($tp:ty, $is_f16:literal, $is_f32:literal, $is_f64:literal) => {
        unsafe impl IsFloat for $tp {
            #[inline]
            fn is_float() -> bool {
                true
            }

            #[inline]
            fn is_f16() -> bool {
                $is_f16
            }

            #[inline]
            fn is_f32() -> bool {
                $is_f32
            }

            #[inline]
            fn is_f64() -> bool {
                $is_f64
            }

            #[inline]
            fn nan_value() -> Self {
                Self::NAN
            }

            #[inline]
            fn pos_inf_value() -> Self {
                Self::INFINITY
            }

            #[inline]
            fn neg_inf_value() -> Self {
                Self::NEG_INFINITY
            }

            #[inline]
            fn is_nan(&self) -> bool {
                <$tp>::is_nan(*self)
            }

            #[inline]
            fn is_finite(&self) -> bool {
                <$tp>::is_finite(*self)
            }

            #[inline]
            fn to_f64_floor(self) -> f64 {
                f64::from(self)
            }

            #[inline]
            fn to_f64_ceil(self) -> f64 {
                f64::from(self)
            }
        }
    };
}

impl_is_float!(pf16, true, false, false);
impl_is_float!(f32, false, true, false);
impl_is_float!(f64, false, false, true);
