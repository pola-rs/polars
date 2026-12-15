//! Lowers `union.match` to [`AExpr::UnionMatch`].
use super::expr_to_ir::{ExprToIRContext, to_aexpr_impl};
use super::*;
use crate::constants::{union_match_element_name, union_match_field_name};
use crate::plans::{is_elementwise_rec, union_arm_schema, union_match_dtype};

/// The values of the enclosing scope that the arms and default of a `union.match` read, by the
/// name under which they read them as an `EvalColumn`.
#[derive(Default)]
pub(super) struct UnionMatchInputs {
    inputs: PlIndexMap<PlSmallStr, Expr>,
    /// Whether a column is one of the enclosing scope, rather than of a nested `eval`.
    columns: bool,
    pub(super) fields: FieldScope,
    /// Whether `pl.element()` is that of the enclosing scope, as in the default.
    element: bool,
}

/// What `pl.field` is in a part of an arm.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum FieldScope {
    /// A field of a struct nested in the arm.
    #[default]
    Nested,
    /// A field of the enclosing struct, read as an `EvalColumn`.
    Enclosing,
    /// A field of the enclosing struct, read as a `StructField` in a nested `eval`.
    EnclosingInEval,
}

impl UnionMatchInputs {
    pub(super) fn column(&mut self, name: &PlSmallStr) -> Option<PlSmallStr> {
        if !self.columns {
            return None;
        }
        self.inputs
            .entry(name.clone())
            .or_insert_with(|| Expr::Column(name.clone()));
        Some(name.clone())
    }

    /// The name to read field `name` under, or `None` to read it as a `StructField`.
    #[cfg(feature = "dtype-struct")]
    pub(super) fn field(&mut self, name: &PlSmallStr) -> Option<PlSmallStr> {
        if self.fields == FieldScope::Nested {
            return None;
        }
        let alias = union_match_field_name(name);
        self.inputs
            .entry(alias.clone())
            .or_insert_with(|| Expr::Field(Arc::new([name.clone()])));
        (self.fields == FieldScope::Enclosing).then_some(alias)
    }

    /// Enters the evaluation of a nested `eval`, which binds its own columns and element.
    pub(super) fn enter_eval(&mut self) -> (bool, FieldScope, bool) {
        let saved = (self.columns, self.fields, self.element);
        self.columns = false;
        self.element = false;
        if self.fields == FieldScope::Enclosing {
            self.fields = FieldScope::EnclosingInEval;
        }
        saved
    }

    pub(super) fn leave(&mut self, saved: (bool, FieldScope, bool)) {
        (self.columns, self.fields, self.element) = saved;
    }

    pub(super) fn element(&mut self) -> Option<PlSmallStr> {
        if !self.element {
            return None;
        }
        let alias = union_match_element_name();
        self.inputs.entry(alias.clone()).or_insert(Expr::Element);
        Some(alias)
    }
}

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

    // The schema of the enclosing scope, with the names under which its struct fields and
    // `pl.element()` can be read.
    let mut match_schema = ctx.schema.clone();
    #[cfg(feature = "dtype-struct")]
    if let Some(with_fields) = &ctx.with_fields {
        for (name, dtype) in with_fields.iter() {
            match_schema.with_column(union_match_field_name(name), dtype.clone());
        }
    }
    let outer_element = ctx.schema.get(&get_pl_element_name()).cloned();
    if let Some(dtype) = &outer_element {
        match_schema.with_column(union_match_element_name(), dtype.clone());
    }

    let mut inputs = UnionMatchInputs::default();
    let mut dtypes = Vec::with_capacity(arms.len() + 1);
    let mut lower = |e: &Expr,
                     what: String,
                     schema: &Schema,
                     element: bool,
                     inputs: &mut UnionMatchInputs,
                     ctx: &mut ExprToIRContext| {
        let mut branch_inputs = std::mem::take(inputs);
        branch_inputs.columns = true;
        branch_inputs.fields = FieldScope::Enclosing;
        branch_inputs.element = element;
        let mut branch_ctx = ExprToIRContext {
            with_fields: ctx.with_fields.clone(),
            schema,
            arena: ctx.arena,
            allow_unknown: ctx.allow_unknown,
            check_column_names: ctx.check_column_names,
            eval_columns: None,
            union_match_inputs: Some(branch_inputs),
        };
        let node = to_aexpr_impl(e, &mut branch_ctx);
        *inputs = branch_ctx.union_match_inputs.take().unwrap();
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
            let schema = union_arm_schema(&match_schema, fields, name)?;
            lower(
                arm,
                format!("variant `{name}`"),
                &schema,
                false,
                &mut inputs,
                ctx,
            )
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    let default = default
        .map(|d| {
            let element = outer_element.is_some();
            lower(
                d,
                "`default`".to_string(),
                &match_schema,
                element,
                &mut inputs,
                ctx,
            )
        })
        .transpose()?;
    union_match_dtype(&dtypes)?;

    // The inputs are read in the enclosing scope, which may itself be an `eval` or an arm.
    let inputs = inputs
        .inputs
        .into_iter()
        .map(|(alias, e)| {
            let (node, _) = to_aexpr_impl(&e, ctx)?;
            Ok(ExprIR::new(node, OutputName::Alias(alias)))
        })
        .collect::<PolarsResult<Vec<_>>>()?;

    let node = ctx.arena.add(AExpr::UnionMatch {
        expr,
        names,
        arms,
        default,
        inputs,
    });
    Ok((node, output_name))
}
