//! Experimental rules for logical dtypes, independent of planner coercion.

use polars_core::prelude::*;
use polars_core::utils::get_numeric_upcast_supertype_lossless;

pub mod shadow;

pub enum Resolution {
    Typed(DataType),
    Unsupported(&'static str),
}

pub fn native_mul(left: &DataType, right: &DataType) -> Resolution {
    if left.is_signed_integer() && right.is_signed_integer() {
        if left == right {
            return Resolution::Typed(left.clone());
        }
        if let Some(dtype) = get_numeric_upcast_supertype_lossless(left, right) {
            return Resolution::Typed(dtype);
        }
    }

    #[cfg(feature = "dtype-decimal")]
    if let (DataType::Decimal(_, l), DataType::Decimal(_, r)) = (left, right) {
        use polars_compute::decimal::DEC128_MAX_PREC;
        return Resolution::Typed(DataType::Decimal(DEC128_MAX_PREC, *l.max(r)));
    }

    Resolution::Unsupported("expected two signed integers or two decimals")
}
