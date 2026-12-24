//! Lowers `union.match` to [`AExpr::UnionMatch`].
use super::expr_to_ir::{ExprToIRContext, to_aexpr_impl};
use super::*;
use crate::constants::POLARS_UNION_MATCH_FIELD;
use crate::plans::{UnionMatchCapture, ensure_union_match_elementwise, union_arm_schema};

/// What the arms and default of a `union.match` read from its enclosing scope.
#[derive(Default)]
pub(super) struct UnionMatchInputs {
    captures: PlIndexSet<UnionMatchCapture>,
    scope: MatchScope,
}

/// What `pl.col`, `pl.field` and `pl.element()` are in the part of an arm being lowered.
#[derive(Clone, Copy, Default)]
pub(super) struct MatchScope {
    /// Whether a column is one of the enclosing scope, rather than of a nested `eval`.
    columns: bool,
    fields: FieldScope,
    /// Whether `pl.element()` is that of the enclosing scope, as in the default.
    element: bool,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum FieldScope {
    /// A field of a struct nested in the arm.
    #[default]
    Nested,
    /// A field of the enclosing struct.
    Enclosing,
    /// A field of the enclosing struct in a nested `eval`, which reads it as one of its columns.
    EnclosingInEval,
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
        (self.scope.fields == FieldScope::Enclosing)
            .then(|| self.capture(UnionMatchCapture::Field(name.clone())))
    }

    /// The column of the `eval` being lowered that reads field `name` of the enclosing struct.
    #[cfg(feature = "dtype-struct")]
    pub(super) fn eval_field(&self, name: &PlSmallStr) -> Option<PlSmallStr> {
        (self.scope.fields == FieldScope::EnclosingInEval)
            .then(|| format_pl_smallstr!("{POLARS_UNION_MATCH_FIELD}{name}"))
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
        let saved = self.scope;
        self.scope.columns = false;
        self.scope.element = false;
        if let (Some(with_fields), FieldScope::Enclosing | FieldScope::EnclosingInEval) =
            (with_fields, saved.fields)
        {
            for (name, dtype) in with_fields.iter() {
                let column = format_pl_smallstr!("{POLARS_UNION_MATCH_FIELD}{name}");
                schema.with_column(column, dtype.clone());
            }
            self.scope.fields = FieldScope::EnclosingInEval;
        }
        saved
    }

    /// Enters the evaluation of a nested `struct.with_fields`, which binds its own fields.
    #[cfg(feature = "dtype-struct")]
    pub(super) fn enter_struct_eval(&mut self) -> MatchScope {
        let saved = self.scope;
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

    let schema = ctx.schema;
    let mut inputs = UnionMatchInputs::default();
    let mut lower = |e: &Expr, schema: &Schema, element: bool| {
        inputs.scope = MatchScope {
            columns: true,
            fields: FieldScope::Enclosing,
            element,
        };
        let mut branch_ctx = ExprToIRContext {
            with_fields: ctx.with_fields.clone(),
            #[cfg(feature = "type-system")]
            arithmetic_types: Default::default(),
            schema,
            arena: ctx.arena,
            allow_unknown: ctx.allow_unknown,
            check_column_names: ctx.check_column_names,
            eval_columns: None,
            union_match_inputs: Some(std::mem::take(&mut inputs)),
        };
        let (node, _) = to_aexpr_impl(e, &mut branch_ctx)?;
        inputs = branch_ctx.union_match_inputs.unwrap();
        PolarsResult::Ok(node)
    };

    let names: Vec<PlSmallStr> = arms.iter().map(|(name, _)| name.clone()).collect();
    let arms = arms
        .iter()
        .map(|(name, arm)| lower(arm, &union_arm_schema(schema, fields, name)?, false))
        .collect::<PolarsResult<Vec<_>>>()?;
    // Only the default can read the element of the enclosing scope.
    let default = default
        .map(|d| lower(d, schema, schema.contains(&get_pl_element_name())))
        .transpose()?;
    ensure_union_match_elementwise(&names, &arms, default, ctx.arena)?;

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
    // The arms must agree on a dtype.
    ctx.arena.get(node).to_dtype(&ctx.to_field_ctx())?;
    Ok((node, output_name))
}
