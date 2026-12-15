//! Lowers `union.match` to [`AExpr::UnionMatch`].
use super::expr_to_ir::{ExprToIRContext, to_aexpr_impl};
use super::*;
use crate::constants::POLARS_STRUCTFIELDS;
use crate::plans::{
    UnionMatchCapture, ensure_union_match_elementwise, union_arm_schema, union_match_dtype,
};

/// What the arms and default of a `union.match` read from its enclosing scope.
#[derive(Default)]
pub(super) struct UnionMatchInputs {
    captures: PlIndexSet<UnionMatchCapture>,
    scope: MatchScope,
}

/// What `pl.col`, `pl.field` and `pl.element()` are in the part of an arm being lowered.
#[derive(Clone, Default)]
pub(super) struct MatchScope {
    /// Whether a column is one of the enclosing scope, rather than of a nested `eval`.
    columns: bool,
    fields: FieldScope,
    /// Whether `pl.element()` is that of the enclosing scope, as in the default.
    element: bool,
}

#[derive(Clone, Default)]
enum FieldScope {
    /// A field of a struct nested in the arm.
    #[default]
    Nested,
    /// A field of the enclosing struct.
    Enclosing,
    /// A field of the enclosing struct in a nested `eval`, which reads it as its column with this
    /// prefix and the name of the field.
    EnclosingInEval(PlSmallStr),
}

impl UnionMatchInputs {
    pub(super) fn column(&mut self, name: &PlSmallStr) -> Option<AExpr> {
        self.scope
            .columns
            .then(|| self.capture(UnionMatchCapture::Column(name.clone())))
    }

    pub(super) fn element(&mut self) -> Option<AExpr> {
        self.scope
            .element
            .then(|| self.capture(UnionMatchCapture::Element))
    }

    #[cfg(feature = "dtype-struct")]
    pub(super) fn field(&mut self, name: &PlSmallStr) -> Option<AExpr> {
        matches!(self.scope.fields, FieldScope::Enclosing)
            .then(|| self.capture(UnionMatchCapture::Field(name.clone())))
    }

    /// The column of the `eval` being lowered that reads field `name` of the enclosing struct.
    #[cfg(feature = "dtype-struct")]
    pub(super) fn eval_field(&self, name: &PlSmallStr) -> Option<PlSmallStr> {
        match &self.scope.fields {
            FieldScope::EnclosingInEval(prefix) => Some(format_pl_smallstr!("{prefix}{name}")),
            _ => None,
        }
    }

    fn capture(&mut self, capture: UnionMatchCapture) -> AExpr {
        self.captures.insert(capture.clone());
        AExpr::UnionMatchInput(capture)
    }

    /// Enters the evaluation of a nested `eval`, which binds its own columns and element, and
    /// adds the fields of the enclosing struct `with_fields` to its `schema` as columns.
    pub(super) fn enter_eval(
        &mut self,
        with_fields: Option<&Schema>,
        schema: &mut Schema,
    ) -> MatchScope {
        let saved = self.scope.clone();
        self.scope.columns = false;
        self.scope.element = false;
        if let (Some(with_fields), FieldScope::Enclosing | FieldScope::EnclosingInEval(_)) =
            (with_fields, &saved.fields)
        {
            // No column of the schema may be mistaken for a field.
            let mut prefix = format_pl_smallstr!("{POLARS_STRUCTFIELDS}.");
            while schema.iter_names().any(|n| n.starts_with(prefix.as_str())) {
                prefix = format_pl_smallstr!("{prefix}.");
            }
            for (name, dtype) in with_fields.iter() {
                schema.with_column(format_pl_smallstr!("{prefix}{name}"), dtype.clone());
            }
            self.scope.fields = FieldScope::EnclosingInEval(prefix);
        }
        saved
    }

    /// Enters the evaluation of a nested `struct.with_fields`, which binds its own fields.
    #[cfg(feature = "dtype-struct")]
    pub(super) fn enter_struct_eval(&mut self) -> MatchScope {
        let saved = self.scope.clone();
        self.scope.fields = FieldScope::Nested;
        saved
    }

    pub(super) fn leave(&mut self, saved: MatchScope) {
        self.scope = saved;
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

    let match_schema = ctx.schema;
    let mut inputs = UnionMatchInputs::default();
    let mut dtypes = Vec::with_capacity(arms.len() + 1);
    let mut lower = |e: &Expr,
                     what: String,
                     schema: &Schema,
                     element: bool,
                     inputs: &mut UnionMatchInputs,
                     ctx: &mut ExprToIRContext| {
        let mut branch_inputs = std::mem::take(inputs);
        branch_inputs.scope = MatchScope {
            columns: true,
            fields: FieldScope::Enclosing,
            element,
        };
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
        let dt = ctx
            .arena
            .get(node)
            .to_dtype(&ToFieldContext::new(ctx.arena, schema))?;
        dtypes.push((what, dt));
        PolarsResult::Ok(node)
    };

    let names: Vec<PlSmallStr> = arms.iter().map(|(name, _)| name.clone()).collect();
    let arms = arms
        .iter()
        .map(|(name, arm)| {
            let schema = union_arm_schema(match_schema, fields, name)?;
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
            // The default reads the `pl.element()` of an enclosing `eval`.
            let element = match_schema.contains(&get_pl_element_name());
            lower(
                d,
                "`default`".to_string(),
                match_schema,
                element,
                &mut inputs,
                ctx,
            )
        })
        .transpose()?;
    ensure_union_match_elementwise(&names, &arms, default, ctx.arena)?;
    union_match_dtype(&dtypes)?;

    // The inputs are read in the enclosing scope, which may itself be an `eval` or an arm.
    let inputs = inputs
        .captures
        .into_iter()
        .map(|capture| {
            let (node, _) = to_aexpr_impl(&capture.to_expr(), ctx)?;
            Ok((capture, node))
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
