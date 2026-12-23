//! Experimental rules for logical dtypes, independent of planner coercion.

use polars_core::prelude::*;
use polars_core::utils::get_numeric_upcast_supertype_lossless;

pub mod consumer;
pub mod shadow;

#[derive(Clone, Copy)]
pub enum Personality {
    Native,
    Sql,
}

pub enum Resolution {
    Typed(DataType),
    Invalid(PolarsError),
    Unsupported(&'static str),
}

pub fn resolve_mul(language: Personality, left: &DataType, right: &DataType) -> Resolution {
    #[cfg(not(feature = "dtype-decimal"))]
    let _ = language;
    if left.is_signed_integer() && right.is_signed_integer() {
        if left == right {
            return Resolution::Typed(left.clone());
        }
        if let Some(dtype) = get_numeric_upcast_supertype_lossless(left, right) {
            return Resolution::Typed(dtype);
        }
    }

    #[cfg(feature = "dtype-decimal")]
    if let (DataType::Decimal(lp, l), DataType::Decimal(rp, r)) = (left, right) {
        use polars_compute::decimal::{DEC128_MAX_PREC, dec128_verify_prec_scale};
        for (precision, scale) in [(*lp, *l), (*rp, *r)] {
            if let Err(err) = dec128_verify_prec_scale(precision, scale) {
                return Resolution::Invalid(err);
            }
        }
        let scale = match language {
            Personality::Native => *l.max(r),
            Personality::Sql => match crate::dsl::SqlBinaryOp::decimal_mul_scale(*l, *r) {
                Ok(scale) => scale,
                Err(err) => return Resolution::Invalid(err),
            },
        };
        return Resolution::Typed(DataType::Decimal(DEC128_MAX_PREC, scale));
    }

    Resolution::Unsupported("expected two signed integers or two decimals")
}
