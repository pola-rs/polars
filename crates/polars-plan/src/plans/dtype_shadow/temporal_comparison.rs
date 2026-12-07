use polars_core::prelude::{DataType, TimeZone};
use polars_dtype_spec::{Diagnostic, Operand, unsupported};

use crate::dsl::Operator;

pub(super) fn infer(op: Operator, inputs: &[Operand]) -> Option<Result<DataType, Diagnostic>> {
    if !op.is_comparison() {
        return None;
    }
    let [Operand::Typed(left), Operand::Typed(right)] = inputs else {
        return None;
    };
    use DataType::*;
    match (left, right) {
        (Date, Date) | (Time, Time) | (Duration(_), Duration(_)) => {},
        (Datetime(_, a), Datetime(_, b)) if concrete_zone(a) && a == b => {},
        (Datetime(..), Datetime(..)) => {
            return Some(Err(unsupported(
                "datetime comparison across zone domains is not covered",
            )));
        },
        (Date, Datetime(_, zone)) | (Datetime(_, zone), Date) if concrete_zone(zone) => {},
        (Null, Date | Time | Duration(_)) | (Date | Time | Duration(_), Null) => {},
        (Null, Datetime(_, zone)) | (Datetime(_, zone), Null) if concrete_zone(zone) => {},
        _ => return None,
    }
    Some(Ok(Boolean))
}

fn concrete_zone(zone: &Option<TimeZone>) -> bool {
    zone.as_ref().is_none_or(|zone| zone.as_str() != "*")
}
