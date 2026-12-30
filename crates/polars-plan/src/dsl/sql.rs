use std::any::Any;
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use polars_error::PolarsResult;
use polars_io::cloud::DefaultCredentialProvider;
use polars_utils::arena::Arena;
use polars_utils::pl_str::PlSmallStr;

use crate::dsl::DslPlan;
use crate::plans::{AExpr, IR};

/// The parsed form of a SQL query, cached so that resolving does not have to parse again.
///
/// Opaque here because the parser lives in `polars-sql`. Empty after deserialization.
#[derive(Clone, Default)]
pub struct CachedSqlStatement(Option<Arc<dyn Any + Send + Sync>>);

impl CachedSqlStatement {
    pub fn new(statement: Arc<dyn Any + Send + Sync>) -> Self {
        Self(Some(statement))
    }

    pub fn get(&self) -> Option<&(dyn Any + Send + Sync)> {
        self.0.as_deref()
    }
}

impl fmt::Debug for CachedSqlStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CachedSqlStatement")
    }
}

/// A catalog table that a deferred SQL query reads: the name the query wrote, the table's full
/// name (catalog, namespace, table), both as parts, and its scan.
pub type SqlCatalogTable = (Arc<[PlSmallStr]>, Arc<[PlSmallStr]>, DslPlan);

/// Resolves a SQL query into a [`DslPlan`].
///
/// Implemented by `polars-sql` and registered through [`set_sql_resolver`], as `polars-plan`
/// cannot depend on `polars-sql`.
pub trait SqlResolver: Send + Sync {
    /// `relations` are the named relations the query may reference, `catalog_tables` the
    /// catalog tables it reads (name as written, full name, scan) and
    /// `default_credential_provider` is that of its paths. The arenas are those of the ongoing
    /// DSL -> IR conversion.
    ///
    /// `cached` holds the already-parsed `query` when the node has not been deserialized.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &self,
        query: &str,
        relations: Vec<(PlSmallStr, DslPlan)>,
        catalog_tables: Vec<SqlCatalogTable>,
        default_credential_provider: Option<DefaultCredentialProvider>,
        cached: Option<&(dyn Any + Send + Sync)>,
        lp_arena: &mut Arena<IR>,
        expr_arena: &mut Arena<AExpr>,
    ) -> PolarsResult<DslPlan>;
}

static SQL_RESOLVER: LazyLock<RwLock<Option<Arc<dyn SqlResolver>>>> =
    LazyLock::new(Default::default);

pub fn set_sql_resolver(resolver: Arc<dyn SqlResolver>) {
    let mut lock = SQL_RESOLVER.write().unwrap();
    *lock = Some(resolver);
}

pub fn get_sql_resolver() -> Option<Arc<dyn SqlResolver>> {
    SQL_RESOLVER.read().unwrap().clone()
}
