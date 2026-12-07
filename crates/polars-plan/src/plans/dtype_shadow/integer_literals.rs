use polars_core::prelude::DataType;
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, unsupported};

use super::representation::dtype_enabled;
use crate::dsl::{Expr, Operator};
use crate::plans::LiteralValue;

pub(super) fn infer(
    op: Operator,
    inputs: &[Operand],
    original: [&Expr; 2],
) -> Option<Result<DataType, Diagnostic>> {
    let comparison = op.is_comparison();
    let keeps_peer = matches!(op, Operator::Plus | Operator::Minus | Operator::Multiply);
    if !comparison && !keeps_peer && !matches!(op, Operator::FloorDivide | Operator::Modulus) {
        return None;
    }
    if matches!(op, Operator::FloorDivide) && !cfg!(feature = "round_series") {
        return None;
    }
    if let [Operand::IntLiteral(a), Operand::IntLiteral(b)] = inputs {
        if comparison || keeps_peer {
            return None;
        }
        let stable = [a, b]
            .into_iter()
            .all(|v| materialize_dyn_int(*v).dtype() == DataType::Int32)
            && !(op == Operator::FloorDivide && *a == i128::from(i32::MIN) && *b == -1);
        return Some(if stable {
            Ok(DataType::Int32)
        } else {
            Err(unsupported(
                "literal pair has no proven stable default integer width",
            ))
        });
    }
    let (peer, value, index) = match inputs {
        [Operand::Typed(peer), Operand::IntLiteral(value)] => (peer, *value, 1),
        [Operand::IntLiteral(value), Operand::Typed(peer)] => (peer, *value, 0),
        _ => return None,
    };
    let (lo, hi) = int_bounds(peer)?;
    if !dtype_enabled(peer) {
        return Some(Err(
            unsupported("typed integer lane is not enabled").operand(1 - index)
        ));
    }

    if keeps_peer {
        if !is_arithmetic_peer(original[1 - index]) {
            return Some(Err(unsupported(
                "integer arithmetic requires an independently typed original peer",
            )
            .operand(1 - index)));
        }
        let fits = lo <= value && value.max(0) as u128 <= hi;
        // Without Int128, native contextual materialization takes an i64.
        let materializable = dtype_enabled(&DataType::Int128) || i64::try_from(value).is_ok();
        return Some(if fits && materializable {
            Ok(peer.clone())
        } else {
            Err(
                unsupported("integer literal has no proven fit in the typed arithmetic lane")
                    .operand(index),
            )
        });
    }

    // Cover the full peer domain, not only the values in a particular query.
    let lo = lo.min(value);
    let hi = hi.max(value.max(0) as u128);
    let lane = cover_int_where(lo, hi, dtype_enabled);
    if comparison {
        return Some(
            if lane.is_some() && !materialize_dyn_int(value).dtype().is_null() {
                Ok(DataType::Boolean)
            } else {
                Err(unsupported(
                    "integer literal comparison has no proven exact native lane",
                ))
            },
        );
    }
    Some(lane.ok_or_else(|| {
        unsupported("no enabled exact integer domain for literal and peer").operand(index)
    }))
}

fn is_arithmetic_peer(expr: &Expr) -> bool {
    // A derived standalone dtype does not prove a contextual operand width.
    match super::float_literals::unaliased(expr) {
        Expr::Column(_) | Expr::Element | Expr::Literal(LiteralValue::Scalar(_)) => true,
        #[cfg(feature = "dtype-struct")]
        Expr::Field(names) => names.len() == 1,
        Expr::Cast { dtype, .. } => dtype.as_literal().is_some(),
        _ => false,
    }
}

pub(super) fn int_bounds(dtype: &DataType) -> Option<(i128, u128)> {
    use DataType::*;

    macro_rules! bounds {
        ($t:ty) => {
            Some((<$t>::MIN as i128, <$t>::MAX as u128))
        };
    }
    match dtype {
        Int8 => bounds!(i8),
        Int16 => bounds!(i16),
        Int32 => bounds!(i32),
        Int64 => bounds!(i64),
        Int128 => bounds!(i128),
        UInt8 => bounds!(u8),
        UInt16 => bounds!(u16),
        UInt32 => bounds!(u32),
        UInt64 => bounds!(u64),
        UInt128 => bounds!(u128),
        _ => None,
    }
}

pub(super) fn cover_int(lo: i128, hi: u128) -> Option<DataType> {
    cover_int_where(lo, hi, |_| true)
}

fn cover_int_where(lo: i128, hi: u128, allowed: impl Fn(&DataType) -> bool) -> Option<DataType> {
    use DataType::*;

    let candidates = if lo < 0 {
        [Int8, Int16, Int32, Int64, Int128]
    } else {
        [UInt8, UInt16, UInt32, UInt64, UInt128]
    };
    candidates
        .into_iter()
        .filter(allowed)
        .find(|dt| int_bounds(dt).is_some_and(|(min, max)| min <= lo && hi <= max))
}
