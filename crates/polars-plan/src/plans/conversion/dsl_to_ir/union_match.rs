//! Lowers `union.match` to [`AExpr::UnionMatch`].
use super::expr_to_ir::{ExprToIRContext, to_aexpr_impl};
use super::*;
use crate::plans::{is_elementwise_rec, union_arm_schema, union_match_dtype};

/// Lowers `expr.union.match(...)` with the named `arms` and the `default`.
pub(super) fn lower_union_match(
    expr: &Expr,
    arms: &[(PlSmallStr, Expr)],
    default: Option<&Expr>,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<(Node, PlSmallStr)> {
    let (expr, output_name) = to_aexpr_impl(expr, ctx)?;
    let dtype = ctx.arena.get(expr).to_dtype(&ctx.to_field_ctx())?;
    let DataType::Union(fields) = &dtype else {
        polars_bail!(InvalidOperation: "`union.match` requires a Union dtype, got `{dtype}`");
    };
    let mut seen = PlIndexSet::with_capacity(arms.len());
    for (name, _) in arms {
        polars_ensure!(
            seen.insert(name),
            Duplicate: "variant `{name}` has more than one arm in `union.match`"
        );
        fields.try_index_of(name)?;
    }
    if default.is_none() {
        let missing: Vec<_> = fields
            .iter()
            .filter(|f| !seen.contains(f.name()))
            .map(|f| format!("`{}`", f.name()))
            .collect();
        polars_ensure!(
            missing.is_empty(),
            InvalidOperation: "`union.match` has no arm for the variants [{}]; add arms or a `default`",
            missing.join(", ")
        );
    }

    let mut dtypes = Vec::with_capacity(arms.len() + 1);
    let mut lower = |e: &Expr, what: String, schema: &Schema, ctx: &mut ExprToIRContext| {
        let mut branch_ctx = ExprToIRContext {
            with_fields: ctx.with_fields.clone(),
            schema,
            arena: ctx.arena,
            allow_unknown: ctx.allow_unknown,
            check_column_names: ctx.check_column_names,
            eval_columns: ctx.eval_columns.take(),
        };
        let node = to_aexpr_impl(e, &mut branch_ctx);
        ctx.eval_columns = branch_ctx.eval_columns;
        let (node, _) = node?;
        polars_ensure!(
            is_elementwise_rec(node, ctx.arena),
            InvalidOperation: "the arm for {what} in `union.match` must be elementwise"
        );
        let dt = ctx
            .arena
            .get(node)
            .to_dtype(&ToFieldContext::new(ctx.arena, schema))?;
        dtypes.push((what, dt));
        PolarsResult::Ok(node)
    };

    let names = arms.iter().map(|(name, _)| name.clone()).collect();
    let arms = arms
        .iter()
        .map(|(name, arm)| {
            let schema = union_arm_schema(ctx.schema, fields, name)?;
            lower(arm, format!("variant `{name}`"), &schema, ctx)
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    let schema = ctx.schema;
    let default = default
        .map(|d| lower(d, "`default`".to_string(), schema, ctx))
        .transpose()?;
    union_match_dtype(&dtypes)?;

    let node = ctx.arena.add(AExpr::UnionMatch {
        expr,
        names,
        arms,
        default,
    });
    Ok((node, output_name))
}
