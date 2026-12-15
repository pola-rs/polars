use polars_core::prelude::{DataType, ExplodeOptions, Scalar, Series, SortOptions};
use polars_error::PolarsResult;
use polars_lazy::prelude::{Expr, FunctionExpr, NULL, as_list, concat_list, element, lit, when};
use spark_connect_proto::Expression;
use spark_connect_proto::expression::ExprType;
use spark_connect_proto::expression::literal::LiteralType;

use crate::expr::ExprContext;

const EXPLODE_LIST: ExplodeOptions = ExplodeOptions {
    empty_as_null: false,
    keep_nulls: false,
};

fn has_null_element(list: Expr) -> Expr {
    list.list().agg(element().is_null().any(false))
}

fn set_operation(name: &str, left: Expr, right: Expr) -> PolarsResult<Expr> {
    // Keep each pair in one evaluation scope. Spark preserves left-side order
    // and accepts nested arrays, unlike the native list set operations.
    let pair = as_list([left.clone(), right.clone()])?;
    let items = element().first().explode(EXPLODE_LIST);
    let matches = items.clone().is_in(element().last(), true);
    let null_list = left.clone().is_null().or(right.clone().is_null());
    let result = if name == "arrays_overlap" {
        let found = pair.list().agg(items.is_not_null().and(matches).any(false));
        let empty = |list: &Expr| list.clone().list().len().eq(lit(0u32));
        // A null element makes a miss unknown, unless either list is empty.
        when(found)
            .then(lit(true))
            .when(empty(&left).or(empty(&right)))
            .then(lit(false))
            .when(has_null_element(left).or(has_null_element(right)))
            .then(lit(NULL))
            .otherwise(lit(false))
    } else {
        let keep = if name == "array_except" {
            matches.not()
        } else {
            matches
        };
        pair.list().eval(items.filter(keep).unique_stable())
    };
    Ok(when(null_list).then(lit(NULL)).otherwise(result))
}

fn sort_array(list: Expr, descending: bool, nulls_last: bool) -> Expr {
    list.list().sort(SortOptions {
        descending,
        nulls_last,
        ..Default::default()
    })
}

pub(super) fn lower(
    ctx: &ExprContext,
    name: &str,
    args: &[Expression],
) -> PolarsResult<Option<Expr>> {
    let is_literal = |expr: &Expression| matches!(expr.expr_type, Some(ExprType::Literal(_)));
    Ok(Some(match (name, args) {
        ("array", []) => lit(Scalar::new_list(Series::new_empty(
            "".into(),
            &DataType::Null,
        ))),
        ("array", [first, rest @ ..]) => ctx
            .scalar(first)?
            .try_map_n_ary(FunctionExpr::AsList, rest.iter().map(|arg| ctx.scalar(arg)))?,
        ("array_append" | "array_prepend", [list, value]) => {
            let list = ctx.scalar(list)?;
            let single = as_list([ctx.scalar(value)?])?;
            if name == "array_append" {
                concat_list([list, single])?
            } else {
                concat_list([single, list])?
            }
        },
        ("array_compact", [list]) => ctx.scalar(list)?.list().drop_nulls(),
        ("array_contains", [list, value]) => {
            let list = ctx.scalar(list)?;
            let value = ctx.scalar(value)?;
            let found = list.clone().list().contains(value.clone(), false);
            when(list.clone().is_null().or(value.is_null()))
                .then(lit(NULL))
                .when(found)
                .then(lit(true))
                .when(has_null_element(list))
                .then(lit(NULL))
                .otherwise(lit(false))
        },
        ("array_distinct", [list]) => ctx.scalar(list)?.list().eval(element().unique_stable()),
        ("array_except" | "array_intersect" | "arrays_overlap", [left, right]) => {
            set_operation(name, ctx.scalar(left)?, ctx.scalar(right)?)?
        },
        ("array_join", [list, separator, replacement @ ..])
            if is_literal(separator) && replacement.len() <= 1 =>
        {
            let list = ctx
                .scalar(list)?
                .strict_cast(DataType::List(Box::new(DataType::String)));
            let separator = ctx.scalar(separator)?.strict_cast(DataType::String);
            if let [replacement] = replacement {
                if !is_literal(replacement) {
                    return Ok(None);
                }
                let replacement = ctx.scalar(replacement)?.strict_cast(DataType::String);
                let joined = list
                    .list()
                    .eval(element().fill_null(replacement.clone()))
                    .list()
                    .join(separator, true);
                when(replacement.is_null())
                    .then(lit(NULL))
                    .otherwise(joined)
            } else {
                list.list().join(separator, true)
            }
        },
        // Spark orders NaN above all other floating-point values.
        ("array_max", [list]) => ctx.scalar(list)?.list().agg(element().nan_max()),
        ("array_min", [list]) => ctx.scalar(list)?.list().min(),
        ("array_position", [list, value]) if is_literal(value) => {
            let list = ctx.scalar(list)?;
            let value = ctx.scalar(value)?;
            let pos = list
                .clone()
                .list()
                .agg(element().index_of(value.clone()))
                .strict_cast(DataType::Int64);
            when(list.is_null().or(value.is_null()))
                .then(lit(NULL))
                .otherwise((pos + lit(1i64)).fill_null(lit(0i64)))
        },
        ("array_remove", [list, value]) if is_literal(value) => {
            let value = ctx.scalar(value)?;
            let filtered = ctx
                .scalar(list)?
                .list()
                .eval(element().filter(element().neq_missing(value.clone())));
            when(value.is_null()).then(lit(NULL)).otherwise(filtered)
        },
        ("array_repeat", [value, n]) => {
            let n = ctx.scalar(n)?;
            let n = when(n.clone().lt(lit(0i32))).then(lit(0i32)).otherwise(n);
            ctx.scalar(value)?.repeat_by(n)
        },
        ("array_size", [list]) => ctx.scalar(list)?.list().len().strict_cast(DataType::Int32),
        ("array_sort", [list]) => sort_array(ctx.scalar(list)?, false, true),
        ("array_union", [left, right]) => concat_list([ctx.scalar(left)?, ctx.scalar(right)?])?
            .list()
            .eval(element().unique_stable()),
        ("flatten", [list]) => {
            let list = ctx.scalar(list)?;
            let flattened = list.clone().list().eval(element().explode(EXPLODE_LIST));
            when(has_null_element(list))
                .then(lit(NULL))
                .otherwise(flattened)
        },
        ("get", [list, index]) => {
            let index = ctx.scalar(index)?;
            let index = when(index.clone().gt_eq(lit(0i32)))
                .then(index)
                .otherwise(lit(NULL));
            ctx.scalar(list)?.list().get(index, true)
        },
        ("sort_array", [list]) => sort_array(ctx.scalar(list)?, false, false),
        ("sort_array", [list, order]) => {
            let Some(ExprType::Literal(order)) = &order.expr_type else {
                return Ok(None);
            };
            let Some(LiteralType::Boolean(ascending)) = order.literal_type else {
                return Ok(None);
            };
            sort_array(ctx.scalar(list)?, !ascending, !ascending)
        },
        _ => return Ok(None),
    }))
}
