use polars_core::prelude::DataType;

use crate::dsl::BooleanFunction;

pub(super) fn infer(f: &BooleanFunction) -> Option<DataType> {
    // Admission and the Boolean output are independent of float width, not necessarily the value.
    match f {
        BooleanFunction::IsNull
        | BooleanFunction::IsNotNull
        | BooleanFunction::HasNulls
        | BooleanFunction::IsEmpty { .. }
        | BooleanFunction::IsFinite
        | BooleanFunction::IsInfinite
        | BooleanFunction::IsNan
        | BooleanFunction::IsNotNan => Some(DataType::Boolean),
        _ => None,
    }
}
