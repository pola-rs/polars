//! What a SQL statement does, as [`SQLContext::resolve`](crate::SQLContext::resolve) gives it.

use std::sync::Arc;

use polars_core::prelude::*;
use polars_lazy::frame::LazyFrame;
use sqlparser::ast::Ident;

use crate::catalog::{CatalogPartitionField, CatalogStatement, CatalogTable};
use crate::context::View;
use crate::macros::MacroOverload;

/// What a SQL statement does, resolved without running anything. The caller performs it.
#[derive(Clone)]
pub enum SqlAction {
    /// The statement returns these rows: a query, `DESCRIBE`, `SHOW` or `EXPLAIN`.
    Rows(LazyFrame),
    /// `COPY ... TO '<file>'`: a plan that writes the rows to the file when it runs.
    WriteFile(LazyFrame),
    /// A change to a catalog.
    Catalog(Box<CatalogAction>),
    /// A change to the tables, views or macros of the context.
    Context(Box<ContextChange>),
}

/// A change to the tables, views or macros of a [`SQLContext`](crate::SQLContext), resolved
/// against that context. [`SQLContext::execute`](crate::SQLContext::execute) makes it right after
/// resolving it.
#[derive(Clone)]
pub struct ContextChange {
    change: Change,
}

impl ContextChange {
    /// A change to a table, which returns the table after the change.
    pub(crate) fn table(edit: TableEdit) -> Self {
        Self {
            change: Change::Table(edit),
        }
    }

    /// A change that returns `response`, such as the rows `CREATE VIEW v`.
    pub(crate) fn responding(edit: ContextEdit, response: LazyFrame) -> Self {
        Self {
            change: Change::Responding {
                edit,
                response: Box::new(response),
            },
        }
    }

    pub(crate) fn into_change(self) -> Change {
        self.change
    }
}

/// What a [`ContextChange`] does, and what making it returns.
#[derive(Clone)]
pub(crate) enum Change {
    /// A change to a table. Making it returns the table after the change.
    Table(TableEdit),
    /// Any change, returning `response`.
    Responding {
        edit: ContextEdit,
        response: Box<LazyFrame>,
    },
}

/// A change to one registered table. `key` is spelled as the context holds it.
#[derive(Clone)]
pub(crate) enum TableEdit {
    /// Register `plan` as table `key`, replacing a table of that name. With `compute`, its rows
    /// are computed first.
    Set {
        key: String,
        plan: Box<LazyFrame>,
        compute: bool,
    },
    /// Add `rows` to registered table `key`, whose frame is `table` (see `SQLContext::add_rows`).
    AddRows {
        key: String,
        table: Box<LazyFrame>,
        rows: Box<LazyFrame>,
        compute: bool,
        overwrite: bool,
    },
}

/// A change to the tables, views or macros of a context. Keys are spelled as the context holds
/// them.
#[derive(Clone)]
pub(crate) enum ContextEdit {
    Table(TableEdit),
    RemoveTables(Vec<String>),
    SetView {
        key: String,
        view: Arc<View>,
    },
    RemoveViews(Vec<String>),
    SetMacro {
        name: Ident,
        table: bool,
        overloads: Vec<MacroOverload>,
    },
    RemoveMacro {
        name: Ident,
        table: bool,
    },
    /// No change, e.g. for `CREATE TABLE IF NOT EXISTS` of a table that exists.
    Nothing,
}

/// A change to a catalog, for the caller to perform.
#[derive(Clone)]
pub enum CatalogAction {
    /// `INSERT INTO` or `INSERT OVERWRITE`: write `rows` to `table`.
    Write {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to write.
        table: CatalogTable,
        /// The columns that `rows` fill, by position. Empty for all of the table's columns, in
        /// the table's order.
        columns: Vec<String>,
        /// The rows, with the types that the query gives them. Converting them to the column
        /// types is up to the caller.
        rows: Box<LazyFrame>,
        /// Replace the table's rows, rather than add to them.
        overwrite: bool,
    },
    /// `CREATE TABLE`, empty or filled by a query.
    Create {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to create.
        table: CatalogTable,
        /// `OR REPLACE`.
        or_replace: bool,
        /// `IF NOT EXISTS`.
        if_not_exists: bool,
        /// What the new table holds.
        contents: TableContents,
        /// The columns declared `NOT NULL`.
        required: Vec<String>,
        /// The table location, from `LOCATION` or the `location` option.
        location: Option<String>,
        /// The other `WITH` options, as table properties.
        properties: Vec<(String, String)>,
        /// The partition fields, in the order written. Empty for an unpartitioned table.
        partition_by: Vec<CatalogPartitionField>,
    },
    /// Any other statement on a catalog: `DELETE`, `UPDATE`, `MERGE`, `TRUNCATE`, `DROP TABLE`,
    /// `ALTER TABLE`, `CALL`, `CREATE SCHEMA`, `DROP SCHEMA`, `SHOW TABLES` or `SHOW SCHEMAS`.
    /// Never `INSERT` or `CREATE TABLE`.
    ///
    /// Not resolved yet: the queries and conditions in `CatalogStatement` are SQL.
    Statement(CatalogStatement),
}

/// What a table that `CREATE TABLE` creates holds.
#[derive(Clone)]
pub enum TableContents {
    /// No rows, with the declared columns.
    Empty(Schema),
    /// The rows of `CREATE TABLE ... AS`. The columns of the table are those of the rows.
    Filled(Box<LazyFrame>),
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::*;
    use polars_lazy::prelude::*;

    use super::{ContextChange, SqlAction};
    use crate::{QueryParams, SQLContext};

    fn context() -> SQLContext {
        let ctx = SQLContext::new();
        ctx.register("df", df! { "a" => [1i64, 2, 3] }.unwrap().lazy());
        ctx
    }

    fn no_params() -> QueryParams {
        QueryParams::default()
    }

    fn one_param() -> QueryParams {
        QueryParams::Positional(vec![Scalar::new(DataType::Int64, AnyValue::Int64(1))])
    }

    fn context_change(ctx: &mut SQLContext, query: &str, params: &QueryParams) -> ContextChange {
        match ctx.resolve(query, vec![], params) {
            Ok(SqlAction::Context(change)) => *change,
            Ok(_) => panic!("{query}: expected a context change"),
            Err(e) => panic!("{query}: {e}"),
        }
    }

    #[test]
    fn resolve_context_change_applied() {
        let mut ctx = context();
        let change = context_change(&mut ctx, "INSERT INTO df VALUES ($1)", &one_param());
        // Resolving changes nothing; applying does.
        assert_eq!(table_a(&mut ctx, "df"), [Some(1), Some(2), Some(3)]);
        let table = ctx.apply(change).unwrap().collect().unwrap();
        assert_eq!(table.height(), 4);
        assert_eq!(
            table_a(&mut ctx, "df"),
            [Some(1), Some(1), Some(2), Some(3)]
        );

        // The new rows read the table, so applying computes them first.
        let change = context_change(
            &mut ctx,
            "INSERT INTO df SELECT a + 10 AS a FROM df",
            &no_params(),
        );
        ctx.apply(change).unwrap().collect().unwrap();
        assert_eq!(table_a(&mut ctx, "df").len(), 8);

        let change = context_change(
            &mut ctx,
            "CREATE TABLE t AS SELECT a FROM df WHERE a > 10",
            &no_params(),
        );
        assert_eq!(ctx.get_tables(), ["df"]);
        let response = ctx.apply(change).unwrap().collect().unwrap();
        assert_eq!(response, df! { "Response" => ["CREATE TABLE t"] }.unwrap());
        assert_eq!(
            table_a(&mut ctx, "t"),
            [Some(11), Some(11), Some(12), Some(13)]
        );

        let change = context_change(&mut ctx, "DROP TABLE t", &no_params());
        ctx.apply(change).unwrap().collect().unwrap();
        assert_eq!(ctx.get_tables(), ["df"]);
    }

    #[test]
    #[cfg(feature = "csv")]
    fn resolve_copy_from_applied() {
        let name = format!("polars_sql_copy_from_{}.csv", std::process::id());
        let path = std::env::temp_dir().join(name);
        // Without a header, as `COPY ... FROM` reads CSV by default.
        std::fs::write(&path, "7\n8\n").unwrap();
        let file = path.to_str().unwrap().replace('\\', "/");
        let mut ctx = context();
        let change = context_change(&mut ctx, &format!("COPY df FROM '{file}'"), &no_params());
        assert_eq!(table_a(&mut ctx, "df").len(), 3);
        ctx.apply(change).unwrap().collect().unwrap();
        assert_eq!(table_a(&mut ctx, "df").len(), 5);
        std::fs::remove_file(&path).unwrap();
    }

    /// The rows of these changes are computed when the change is applied: only `apply` fails.
    #[test]
    fn resolve_computes_nothing() {
        let file =
            std::env::temp_dir().join(format!("polars_sql_copy_bad_{}.csv", std::process::id()));
        std::fs::write(&file, "x\n").unwrap();
        let file = file.to_str().unwrap().replace('\\', "/");
        for query in [
            "INSERT INTO t (a) VALUES (2147483648)".to_string(),
            "INSERT INTO t SELECT CAST(s AS INT) AS a, s FROM t".to_string(),
            "DELETE FROM t WHERE a IN (SELECT CAST(s AS INT) FROM t)".to_string(),
            #[cfg(feature = "csv")]
            format!("COPY t (a) FROM '{file}'"),
        ] {
            let mut ctx = SQLContext::new();
            let t = df! { "a" => [1i32], "s" => ["x"] }.unwrap();
            ctx.register("t", t.lazy());
            let change = context_change(&mut ctx, &query, &no_params());
            assert!(ctx.apply(change).is_err(), "{query}");
            let a = ctx.execute("SELECT a FROM t").unwrap().collect().unwrap();
            assert_eq!(a, df! { "a" => [1i32] }.unwrap(), "{query}");
        }
        let _ = std::fs::remove_file(&file);
    }

    fn table_a(ctx: &mut SQLContext, table: &str) -> Vec<Option<i64>> {
        let rows = ctx
            .execute(&format!("SELECT a FROM {table} ORDER BY a"))
            .unwrap();
        let rows = rows.collect().unwrap();
        rows.column("a").unwrap().i64().unwrap().to_vec()
    }
}
