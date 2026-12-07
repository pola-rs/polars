use polars_core::prelude::DataType;
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};

use crate::dsl::BitwiseFunction;

pub(super) fn infer(f: &BitwiseFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [input] = inputs else {
        return Err(malformed("wrong number of operands"));
    };
    let dtype = match input {
        Operand::Typed(dt) => dt.clone(),
        Operand::IntLiteral(v) => {
            let dt = materialize_dyn_int(*v).dtype();
            if dt.is_null() {
                return Err(unsupported("integer literal needs a wider integer dtype").operand(0));
            }
            dt
        },
    };
    if !(dtype.is_bool() || dtype.is_integer()) {
        return Err(invalid("bitwise function requires Boolean or integer input").operand(0));
    }

    Ok(if group_scalar(f) {
        dtype
    } else {
        DataType::UInt32
    })
}

pub(super) fn group_scalar(f: &BitwiseFunction) -> bool {
    use BitwiseFunction as F;
    match f {
        F::And | F::Or | F::Xor => true,
        F::CountOnes
        | F::CountZeros
        | F::LeadingOnes
        | F::LeadingZeros
        | F::TrailingOnes
        | F::TrailingZeros => false,
    }
}

pub(super) fn source_variant(f: &BitwiseFunction) -> &'static str {
    macro_rules! variant_names {
        ($($variant:ident),+ $(,)?) => {
            match f {
                $(BitwiseFunction::$variant => stringify!($variant)),+
            }
        };
    }
    variant_names!(
        CountOnes,
        CountZeros,
        LeadingOnes,
        LeadingZeros,
        TrailingOnes,
        TrailingZeros,
        And,
        Or,
        Xor,
    )
}
