use std::any::Any;
use std::sync::{Arc, Once};

use polars_error::PolarsResult;
use polars_io::cloud::DefaultCredentialProvider;
use polars_lazy::prelude::LazyFrame;
use polars_plan::dsl::{DslPlan, SqlCatalogTable, SqlResolver, set_sql_resolver};
use polars_plan::plans::{AExpr, IR};
use polars_utils::arena::Arena;
use polars_utils::pl_str::PlSmallStr;
use sqlparser::ast::Statement;

use crate::context::SQLContext;

struct DslSqlResolver;

impl SqlResolver for DslSqlResolver {
    fn resolve(
        &self,
        query: &str,
        relations: Vec<(PlSmallStr, DslPlan)>,
        catalog_tables: Vec<SqlCatalogTable>,
        default_credential_provider: Option<DefaultCredentialProvider>,
        cached: Option<&(dyn Any + Send + Sync)>,
        lp_arena: &mut Arena<IR>,
        expr_arena: &mut Arena<AExpr>,
    ) -> PolarsResult<DslPlan> {
        let mut ctx = SQLContext::new();
        ctx.set_default_credential_provider(default_credential_provider);
        for (name, plan) in relations {
            ctx.register(&name, LazyFrame::from(plan));
        }
        ctx.restore_catalog_tables(catalog_tables);
        let cached = cached.and_then(|stmt| stmt.downcast_ref::<Statement>());
        ctx.execute_with_arenas(query, cached, lp_arena, expr_arena)
    }
}

static REGISTERED: Once = Once::new();

/// Make [`DslPlan::SQL`] resolvable during DSL -> IR conversion.
pub fn register_sql_resolver() {
    REGISTERED.call_once(|| set_sql_resolver(Arc::new(DslSqlResolver)));
}
