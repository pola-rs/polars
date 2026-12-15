mod aggregate;
mod arrays;
mod math;
mod predicates;
mod strings;
mod temporal;

use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_lazy::prelude::Expr;
use spark_connect_proto::expression::UnresolvedFunction;

use crate::expr::ExprContext;

fn builtin_name(func: &UnresolvedFunction) -> PolarsResult<&str> {
    let name = func.function_name.as_str();
    polars_ensure!(!func.is_distinct, InvalidOperation: "unsupported distinct Spark function: {name}");
    polars_ensure!(
        !func.is_user_defined_function && !func.is_internal.unwrap_or_default(),
        InvalidOperation: "expected a built-in Spark function, got {name}"
    );
    Ok(name)
}

impl ExprContext {
    pub(super) fn function(&self, func: &UnresolvedFunction) -> PolarsResult<Expr> {
        let name = builtin_name(func)?;
        // Only the matching family translates arguments. A translation error must
        // propagate, not be mistaken for an unrecognized function.
        if let Some(expr) = predicates::lower(self, name, &func.arguments)? {
            return Ok(expr);
        }
        // Spark can skip guarded subtrees row by row. Outside the predicate family,
        // only allow operations known to be safe to evaluate eagerly.
        polars_ensure!(
            !self.guarded || matches!(name, "length" | "len" | "char_length" | "character_length" | "array_size"),
            InvalidOperation: "unsupported Spark conditional expression: {name}"
        );
        for lower in [math::lower, arrays::lower, strings::lower, temporal::lower] {
            if let Some(expr) = lower(self, name, &func.arguments)? {
                return Ok(expr);
            }
        }
        polars_bail!(InvalidOperation: "unsupported Spark scalar function `{name}` with {} arguments", func.arguments.len())
    }
}
