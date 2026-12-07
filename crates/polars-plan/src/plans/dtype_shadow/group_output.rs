use polars_core::prelude::{DataType, FillNullStrategy, PlIndexSet};

use crate::dsl::{BooleanFunction, DslPlan, Expr, FunctionExpr};

/// Prove implicit list packaging for an original aggregation root of an ordinary group-by.
pub(super) fn is_implicit_list(plan: &DslPlan, root: &Expr) -> bool {
    let DslPlan::GroupBy {
        keys,
        predicates,
        options,
        apply: None,
        ..
    } = plan
    else {
        return false;
    };
    if keys.is_empty() || !predicates.is_empty() || options.is_dynamic() || options.is_rolling() {
        return false;
    }

    let (expr, alias) = unalias(root);
    let Some(input_name) = row_transform_input(expr).and_then(column_name) else {
        return false;
    };
    let output_name = alias.unwrap_or(input_name);
    // A name-based schema lookup must not resolve this aggregation to a grouping key.
    let mut key_names = PlIndexSet::default();
    keys.iter().all(|key| {
        column_name(key).is_some_and(|name| name != output_name && key_names.insert(name))
    })
}

/// Return the operand when the transform preserves its row count.
pub(super) fn row_transform_input(expr: &Expr) -> Option<&Expr> {
    let Expr::Function {
        function:
            FunctionExpr::Boolean(BooleanFunction::IsNull | BooleanFunction::IsNotNull)
            | FunctionExpr::Negate
            | FunctionExpr::FillNullWithStrategy(
                FillNullStrategy::Forward(_) | FillNullStrategy::Backward(_),
            )
            | FunctionExpr::Reverse,
        input,
    } = expr
    else {
        return None;
    };
    match input.as_slice() {
        [arg] => Some(arg),
        _ => None,
    }
}

pub(super) fn pack(intrinsic: DataType) -> DataType {
    intrinsic.implode()
}

fn unalias(mut expr: &Expr) -> (&Expr, Option<&str>) {
    let mut alias = None;
    while let Expr::Alias(input, name) = expr {
        alias.get_or_insert(name.as_str());
        expr = input;
    }
    (expr, alias)
}

fn column_name(expr: &Expr) -> Option<&str> {
    match unalias(expr) {
        (Expr::Column(name), alias) => Some(alias.unwrap_or_else(|| name.as_str())),
        _ => None,
    }
}
