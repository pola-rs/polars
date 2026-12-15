use polars_error::PolarsResult;
use polars_lazy::prelude::{Expr, FunctionExpr, NULL, any_horizontal, lit, when};
use spark_connect_proto::Expression;

use crate::expr::ExprContext;

pub(super) fn lower(
    ctx: &ExprContext,
    name: &str,
    args: &[Expression],
) -> PolarsResult<Option<Expr>> {
    Ok(Some(match (name, args) {
        ("not" | "!", [x]) => ctx.scalar(x)?.not(),
        ("isNull" | "isnull", [x]) => ctx.scalar(x)?.is_null(),
        ("isNotNull" | "isnotnull", [x]) => ctx.scalar(x)?.is_not_null(),
        ("isNaN" | "isnan", [x]) => ctx.scalar(x)?.is_nan().fill_null(lit(false)),
        ("==" | "=", [l, r]) => ctx.scalar(l)?.eq(ctx.scalar(r)?),
        ("<=>" | "equal_null", [l, r]) => ctx.scalar(l)?.eq_missing(ctx.scalar(r)?),
        ("!=", [l, r]) => ctx.scalar(l)?.neq(ctx.scalar(r)?),
        (">", [l, r]) => ctx.scalar(l)?.gt(ctx.scalar(r)?),
        (">=", [l, r]) => ctx.scalar(l)?.gt_eq(ctx.scalar(r)?),
        ("<", [l, r]) => ctx.scalar(l)?.lt(ctx.scalar(r)?),
        ("<=", [l, r]) => ctx.scalar(l)?.lt_eq(ctx.scalar(r)?),
        ("and", [l, r]) => ctx.scalar(l)?.logical_and(ctx.scalar(r)?),
        ("or", [l, r]) => ctx.scalar(l)?.logical_or(ctx.scalar(r)?),
        ("in", [x, values @ ..]) => {
            let x = ctx.scalar(x)?;
            if values.is_empty() {
                // Retain the input's shape even when this is the only projection.
                x.is_null().logical_and(lit(false))
            } else {
                // Unlike `is_in`, a miss in a set containing NULL must be unknown.
                let comparisons = values
                    .iter()
                    .map(|v| Ok(x.clone().eq(ctx.conditional(v)?)))
                    .collect::<PolarsResult<Vec<_>>>()?;
                any_horizontal(comparisons)?
            }
        },
        ("coalesce", [x]) => ctx.scalar(x)?,
        ("coalesce", [x, _, ..]) | ("nvl" | "ifnull", [x, _]) => ctx.scalar(x)?.try_map_n_ary(
            FunctionExpr::Coalesce,
            args[1..].iter().map(|arg| ctx.conditional(arg)),
        )?,
        ("nvl2", [x, present, missing]) => when(ctx.scalar(x)?.is_not_null())
            .then(ctx.conditional(present)?)
            .otherwise(ctx.conditional(missing)?),
        ("nullif", [l, r]) => {
            let l = ctx.scalar(l)?;
            when(l.clone().eq(ctx.conditional(r)?))
                .then(lit(NULL))
                .otherwise(l)
        },
        ("when", [condition, value, rest @ ..]) => {
            let condition = ctx.scalar(condition)?;
            let value = ctx.conditional(value)?;
            let (branches, fallback) = rest.as_chunks::<2>();
            let mut result = match fallback {
                [value] => ctx.conditional(value)?,
                _ => lit(NULL),
            };
            for [condition, value] in branches.iter().rev() {
                result = when(ctx.conditional(condition)?)
                    .then(ctx.conditional(value)?)
                    .otherwise(result);
            }
            when(condition).then(value).otherwise(result)
        },
        _ => return Ok(None),
    }))
}
