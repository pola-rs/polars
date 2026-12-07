use polars_core::prelude::DataType;

use super::Node;
use crate::dsl::{Expr, Operator};
use crate::plans::{DynLiteralValue, LiteralValue};

pub(super) fn infer(
    op: Operator,
    left: &Expr,
    right: &Expr,
    children: &[Node; 2],
) -> Option<DataType> {
    if !op.is_comparison() || !children.iter().all(|node| node.single) {
        return None;
    }

    use Expr::{Column, Literal};
    use LiteralValue::Dyn;
    let (column, literal) = match (
        super::float_literals::unaliased(left),
        super::float_literals::unaliased(right),
    ) {
        (Column(_), Literal(Dyn(DynLiteralValue::Float(_)))) => (0, 1),
        (Literal(Dyn(DynLiteralValue::Float(_))), Column(_)) => (1, 0),
        _ => return None,
    };
    children[literal].description.get("float")?;
    let dtype = children[column].dtype()?;
    if dtype.is_unknown() || !dtype.is_primitive_numeric() {
        return None;
    }

    // Narrowing a float or rewriting an integer comparison can change the
    // values, but neither changes admission or the result dtype.
    Some(DataType::Boolean)
}
