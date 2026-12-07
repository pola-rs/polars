use polars_core::prelude::DataType;
#[cfg(feature = "dtype-categorical")]
use polars_dtype_spec::invalid;
use polars_dtype_spec::{Diagnostic, Operand, unsupported};

use crate::dsl::Operator;

pub(super) fn infer(op: Operator, inputs: &[Operand]) -> Option<Result<DataType, Diagnostic>> {
    if !op.is_comparison() {
        return None;
    }
    let (left, right) = match inputs {
        [Operand::Typed(left), Operand::Typed(right)] => (left, right),
        [Operand::Typed(dt), Operand::IntLiteral(_)]
        | [Operand::IntLiteral(_), Operand::Typed(dt)]
            if label(dt) =>
        {
            return Some(Err(outside_domain()));
        },
        _ => return None,
    };
    if !label(left) && !label(right) && !(left.is_null() && right.is_null()) {
        return None;
    }
    Some(comparable(left, right).map(|()| DataType::Boolean))
}

fn label(dtype: &DataType) -> bool {
    matches!(dtype, DataType::String) || dtype.is_enum() || dtype.is_categorical()
}

fn outside_domain() -> Diagnostic {
    unsupported("comparison outside the original label/null domains")
}

fn comparable(left: &DataType, right: &DataType) -> Result<(), Diagnostic> {
    use DataType::*;
    if !(label(left) || left.is_null()) || !(label(right) || right.is_null()) {
        return Err(outside_domain());
    }
    match (left, right) {
        (Null, _) | (_, Null) | (String, String) => Ok(()),
        #[cfg(feature = "dtype-categorical")]
        (String, Categorical(..) | Enum(..)) | (Categorical(..) | Enum(..), String) => {
            // String equality uses labels. Ordering with an Enum uses its declared
            // order; a String value outside the Enum can fail during execution.
            Ok(())
        },
        #[cfg(feature = "dtype-categorical")]
        (Categorical(l, _), Categorical(r, _)) => same_domain(std::sync::Arc::ptr_eq(l, r), || {
            l.name() == r.name() && l.namespace() == r.namespace() && l.physical() == r.physical()
        }),
        #[cfg(feature = "dtype-categorical")]
        (Enum(l, _), Enum(r, _)) => same_domain(std::sync::Arc::ptr_eq(l, r), || {
            l.categories()
                .values_iter()
                .eq(r.categories().values_iter())
        }),
        _ => Err(unsupported(
            "comparison between Enum and Categorical is not modeled",
        )),
    }
}

#[cfg(feature = "dtype-categorical")]
fn same_domain(shared: bool, same_declaration: impl FnOnce() -> bool) -> Result<(), Diagnostic> {
    if shared {
        Ok(())
    } else if same_declaration() {
        Err(unsupported("equal label declarations without shared domain identity").operand(1))
    } else {
        Err(invalid("comparison requires matching domains").operand(1))
    }
}
