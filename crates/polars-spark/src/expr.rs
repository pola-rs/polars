use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_lazy::prelude::{Expr, NULL, lit};
use polars_plan::plans::typed_lit;
use spark_connect_proto::data_type::Kind;
use spark_connect_proto::expression::ExprType;
use spark_connect_proto::expression::literal::LiteralType;
use spark_connect_proto::{Expression, Relation};

use super::required;

pub(super) fn reads_column(expr: &Expr) -> bool {
    expr.into_iter().any(|e| matches!(e, Expr::Column(_)))
}

pub(super) fn unalias(expr: &Expression) -> PolarsResult<(&Expression, Option<&str>)> {
    let Some(ExprType::Alias(alias)) = &expr.expr_type else {
        return Ok((expr, None));
    };
    let [name] = alias.name.as_slice() else {
        polars_bail!(InvalidOperation: "expected a single Spark alias name")
    };
    polars_ensure!(alias.metadata.is_none(), InvalidOperation: "Spark alias metadata is not supported");
    Ok((required(alias.expr.as_deref(), "alias.expr")?, Some(name)))
}

pub(super) struct ExprContext {
    input_id: Option<i64>,
    pub(super) guarded: bool,
}

impl ExprContext {
    pub(super) fn new(input: &Relation) -> Self {
        Self {
            input_id: input.common.as_ref().and_then(|c| c.plan_id),
            guarded: false,
        }
    }

    pub(super) fn conditional(&self, expr: &Expression) -> PolarsResult<Expr> {
        Self {
            guarded: true,
            ..*self
        }
        .scalar(expr)
    }

    pub(super) fn projection(&self, expressions: &[Expression]) -> PolarsResult<Vec<Expr>> {
        polars_ensure!(!expressions.is_empty(), InvalidOperation: "empty Spark projection");
        expressions
            .iter()
            .map(|e| {
                let (expr, alias) = unalias(e)?;
                let expr = self.scalar(expr)?;
                match alias {
                    Some(name) => Ok(expr.alias(name)),
                    None if matches!(expr, Expr::Column(_)) => Ok(expr),
                    None => {
                        polars_bail!(InvalidOperation: "computed Spark projections require an explicit alias")
                    },
                }
            })
            .collect()
    }

    pub(super) fn scalar(&self, expr: &Expression) -> PolarsResult<Expr> {
        match required(expr.expr_type.as_ref(), "expression.expr_type")? {
            ExprType::UnresolvedAttribute(attr) => {
                let name = attr.unparsed_identifier.as_str();
                polars_ensure!(
                    attr.plan_id.is_none() || attr.plan_id == self.input_id,
                    InvalidOperation: "Spark column `{name}` is bound to a different input"
                );
                polars_ensure!(
                    !attr.is_metadata_column.unwrap_or_default() && !name.is_empty() && !name.contains(['.', '`']),
                    InvalidOperation: "expected an unqualified Spark column, got `{name}`"
                );
                // `col` would interpret some identifiers as Polars selectors.
                Ok(Expr::Column(name.into()))
            },
            ExprType::Literal(literal) => {
                match required(literal.literal_type.as_ref(), "literal.literal_type")? {
                    LiteralType::Null(dtype) if matches!(dtype.kind, Some(Kind::Null(_))) => {
                        Ok(lit(NULL))
                    },
                    LiteralType::Boolean(v) => Ok(lit(*v)),
                    LiteralType::Integer(v) => Ok(typed_lit(*v)),
                    LiteralType::Long(v) => Ok(typed_lit(*v)),
                    LiteralType::Float(v) => Ok(typed_lit(*v)),
                    LiteralType::Double(v) => Ok(typed_lit(*v)),
                    LiteralType::String(v) => Ok(lit(v.as_str())),
                    _ => polars_bail!(InvalidOperation: "unsupported Spark literal type"),
                }
            },
            ExprType::UnresolvedFunction(func) => self.function(func),
            ExprType::ExpressionString(_) => {
                polars_bail!(InvalidOperation: "Spark SQL expression strings are not supported; use Column expressions")
            },
            _ => polars_bail!(InvalidOperation: "unsupported Spark scalar expression"),
        }
    }
}
