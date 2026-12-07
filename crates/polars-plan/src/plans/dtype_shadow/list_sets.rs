use polars_core::prelude::DataType;
use polars_dtype_spec::{Diagnostic, Operand, malformed, unsupported};

use crate::dsl::Expr;

pub(super) fn infer(inputs: &[Operand], original: &[Expr]) -> Result<DataType, Diagnostic> {
    use DataType::*;

    let ([lhs, rhs], [left, right]) = (inputs, original) else {
        return Err(malformed("expected two list set operands"));
    };
    let (a, b) = match (lhs, rhs) {
        (Operand::Typed(List(a)), Operand::Typed(List(b))) => (a.as_ref(), b.as_ref()),
        _ => {
            return Err(unsupported(
                "list set requires two independently typed lists",
            ));
        },
    };
    let inner = match (a, b, left, right) {
        (a, b, _, _) if a == b => a,
        (a, Null, Expr::Column(_), _) | (Null, a, _, Expr::Column(_)) => a,
        (a, String, Expr::Column(_), Expr::Literal(_))
        | (String, a, Expr::Literal(_), Expr::Column(_))
            if a.is_categorical() =>
        {
            a
        },
        _ => return Err(unsupported("list set element pair outside covered domains")),
    };
    if !has_kernel(inner) {
        return Err(unsupported(
            "list set element dtype outside covered kernels",
        ));
    }
    Ok(List(Box::new(inner.clone())))
}

fn has_kernel(inner: &DataType) -> bool {
    use DataType::*;

    // Only the covered logical types may use their physical set kernel; e.g.
    // BinaryOffset is not BinaryView, and nested equality is not a set kernel.
    if !(inner.is_primitive_numeric()
        || matches!(inner, String | Binary | Date | Datetime(..))
        || inner.is_categorical())
    {
        return false;
    }
    let physical = inner.to_physical();
    matches!(physical, String | Binary)
        || physical.is_primitive_numeric() && super::representation::dtype_enabled(&physical)
}
