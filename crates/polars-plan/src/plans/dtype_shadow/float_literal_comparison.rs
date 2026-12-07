use polars_core::prelude::DataType;

use super::Node;
use crate::dsl::{Expr, Operator};

pub(super) fn infer(
    op: Operator,
    left: &Expr,
    right: &Expr,
    children: &[Node; 2],
) -> Option<DataType> {
    if !op.is_comparison() || !children.iter().all(|node| node.single) {
        return None;
    }

    let (literal, _) = super::float_literals::literal_with_bound_peer(left, right)?;
    children[literal].description.get("float")?;
    let dtype = children[1 - literal].dtype()?;
    if dtype.is_unknown() || !dtype.is_primitive_numeric() {
        return None;
    }

    // Narrowing a float or rewriting an integer comparison can change the
    // values, but neither changes admission or the result dtype.
    Some(DataType::Boolean)
}
