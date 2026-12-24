//! What a SQL statement does, as [`SQLContext::resolve`](crate::SQLContext::resolve) gives it.

use std::sync::Arc;

use polars_core::prelude::*;
use polars_lazy::frame::LazyFrame;
use sqlparser::ast::{Ident, ObjectName};

use crate::catalog::{
    CatalogPartitionField, CatalogStatement, CatalogTable, Owner, PartitionEntry,
    PartitionOverwrite,
};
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
    /// Register `plan` as table `key`. With `compute`, its rows are computed first.
    Set {
        key: String,
        plan: Box<LazyFrame>,
        compute: bool,
        target: Target,
    },
    AddRows(AddRows),
}

/// Add `rows` to registered table `key`, whose frame is `table` at `revision` (see
/// `SQLContext::add_rows`).
#[derive(Clone)]
pub(crate) struct AddRows {
    pub(crate) statement: &'static str,
    pub(crate) key: String,
    pub(crate) table: Box<LazyFrame>,
    pub(crate) revision: u64,
    pub(crate) rows: Box<LazyFrame>,
    pub(crate) compute: bool,
    pub(crate) overwrite: bool,
}

/// What a table edit needs of the table it sets when it's made.
#[derive(Clone, Copy)]
pub(crate) enum Target {
    /// A new table: `CREATE TABLE`, which replaces a table of the name only with `or_replace`,
    /// and leaves it with `if_not_exists`.
    New {
        or_replace: bool,
        if_not_exists: bool,
    },
    /// The table that `statement` changes, as registered at `revision`.
    Existing {
        statement: &'static str,
        revision: u64,
    },
}

/// A change to the tables, views, macros or settings of a context. Keys are spelled as the context holds
/// them.
#[derive(Clone)]
pub(crate) enum ContextEdit {
    Table(TableEdit),
    RemoveTables {
        names: Vec<ObjectName>,
        if_exists: bool,
    },
    SetView {
        key: String,
        view: Arc<View>,
        or_replace: bool,
        if_not_exists: bool,
    },
    RemoveViews {
        names: Vec<ObjectName>,
        if_exists: bool,
    },
    SetMacro {
        name: Ident,
        table: bool,
        or_replace: bool,
        overloads: Vec<MacroOverload>,
    },
    RemoveMacro {
        name: Ident,
        table: bool,
        if_exists: bool,
    },
    SetPartitionOverwrite(PartitionOverwrite),
    /// `USE`, with the name parts as written.
    Use(Vec<String>),
    /// `ATTACH`.
    Attach {
        name: String,
        owner: Owner,
        or_replace: bool,
        if_not_exists: bool,
    },
    /// `DETACH`.
    Detach {
        name: String,
        if_exists: bool,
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
        /// For `INSERT OVERWRITE`, which rows of the table `rows` replace.
        overwrite: Option<PartitionOverwrite>,
        /// The entries of `INSERT OVERWRITE ... PARTITION (...)`; empty without the clause.
        /// A column with a value is not in `rows`: the value fills it.
        partition: Vec<PartitionEntry>,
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

    fn apply(ctx: &mut SQLContext, change: ContextChange) {
        ctx.apply(change).unwrap().collect().unwrap();
    }

    fn apply_error(ctx: &mut SQLContext, change: ContextChange) -> String {
        match ctx.apply(change) {
            Ok(_) => panic!("applied"),
            Err(e) => e.to_string(),
        }
    }

    fn macro_value(ctx: &mut SQLContext) -> DataFrame {
        ctx.execute("SELECT m() AS v").unwrap().collect().unwrap()
    }

    /// Of two changes resolved against the same macros, the second sees the first.
    #[test]
    fn apply_conflicting_macro_changes() {
        let mut ctx = context();
        let first = context_change(&mut ctx, "CREATE MACRO m() AS 1", &no_params());
        let second = context_change(&mut ctx, "CREATE MACRO M() AS 2", &no_params());
        let replace = context_change(&mut ctx, "CREATE OR REPLACE MACRO m() AS 3", &no_params());
        apply(&mut ctx, first);
        let err = apply_error(&mut ctx, second);
        assert!(err.contains("macro 'M' already exists"), "{err}");
        assert_eq!(macro_value(&mut ctx), df! { "v" => [1i32] }.unwrap());
        apply(&mut ctx, replace);
        assert_eq!(macro_value(&mut ctx), df! { "v" => [3i32] }.unwrap());

        let first = context_change(&mut ctx, "DROP MACRO m", &no_params());
        let second = context_change(&mut ctx, "DROP MACRO m", &no_params());
        let if_exists = context_change(&mut ctx, "DROP MACRO IF EXISTS m", &no_params());
        apply(&mut ctx, first);
        let err = apply_error(&mut ctx, second);
        assert!(err.contains("macro 'm' does not exist"), "{err}");
        apply(&mut ctx, if_exists);
    }

    /// A drop removes all of its names or none.
    #[test]
    fn apply_conflicting_drops() {
        let mut ctx = context();
        ctx.register("t", df! { "a" => [1i64] }.unwrap().lazy());
        let both = context_change(&mut ctx, "DROP TABLE df, t", &no_params());
        let one = context_change(&mut ctx, "DROP TABLE T", &no_params());
        apply(&mut ctx, one);
        let err = apply_error(&mut ctx, both);
        assert!(err.contains("table 't' does not exist"), "{err}");
        assert_eq!(ctx.get_tables(), ["df"]);

        ctx.execute("CREATE VIEW v AS SELECT a FROM df")
            .unwrap()
            .collect()
            .unwrap();
        let first = context_change(&mut ctx, "DROP VIEW v", &no_params());
        let second = context_change(&mut ctx, "DROP VIEW v", &no_params());
        let if_exists = context_change(&mut ctx, "DROP VIEW IF EXISTS v", &no_params());
        apply(&mut ctx, first);
        let err = apply_error(&mut ctx, second);
        assert!(err.contains("view 'v' does not exist"), "{err}");
        apply(&mut ctx, if_exists);
    }

    /// A table or view created between resolving and applying a `CREATE` of the same name
    /// is kept, unless the `CREATE` replaces it.
    #[test]
    fn apply_conflicting_creates() {
        let mut ctx = context();
        let first = context_change(
            &mut ctx,
            "CREATE TABLE t AS SELECT a + 0 AS a FROM df WHERE a = 1",
            &no_params(),
        );
        let second = context_change(
            &mut ctx,
            "CREATE TABLE T AS SELECT a + 1 AS a FROM df WHERE a = 1",
            &no_params(),
        );
        let if_not_exists = context_change(
            &mut ctx,
            "CREATE TABLE IF NOT EXISTS t AS SELECT a + 2 AS a FROM df WHERE a = 1",
            &no_params(),
        );
        let replace = context_change(
            &mut ctx,
            "CREATE OR REPLACE TABLE T AS SELECT a + 3 AS a FROM df WHERE a = 1",
            &no_params(),
        );
        apply(&mut ctx, first);
        let err = apply_error(&mut ctx, second);
        assert!(err.contains("table 't' already exists"), "{err}");
        apply(&mut ctx, if_not_exists);
        assert_eq!(table_a(&mut ctx, "t"), [Some(1)]);
        apply(&mut ctx, replace);
        assert_eq!(table_a(&mut ctx, "t"), [Some(4)]);
        assert_eq!(ctx.get_tables(), ["df", "t"]);

        let first = context_change(
            &mut ctx,
            "CREATE VIEW v AS SELECT a + 0 AS a FROM df WHERE a = 1",
            &no_params(),
        );
        let second = context_change(
            &mut ctx,
            "CREATE VIEW v AS SELECT a + 1 AS a FROM df WHERE a = 1",
            &no_params(),
        );
        apply(&mut ctx, first);
        let err = apply_error(&mut ctx, second);
        assert!(err.contains("view 'v' already exists"), "{err}");
        assert_eq!(table_a(&mut ctx, "v"), [Some(1)]);
    }

    /// A change to a table that was replaced, or dropped and registered again, after the change
    /// was resolved fails, and leaves the table that took its place.
    #[test]
    fn apply_after_replacement() {
        for query in [
            "INSERT INTO df VALUES (4)",
            "INSERT INTO df SELECT a + 1 AS a FROM df",
            "DELETE FROM df WHERE a = 1",
            "DELETE FROM df WHERE a IN (SELECT MIN(a) FROM df)",
            "UPDATE df SET a = 0",
            "TRUNCATE df",
        ] {
            let mut ctx = context();
            let change = context_change(&mut ctx, query, &no_params());
            ctx.register("df", df! { "a" => [7i64] }.unwrap().lazy());
            let err = apply_error(&mut ctx, change);
            assert!(err.contains("the table was replaced"), "{query}: {err}");
            assert_eq!(table_a(&mut ctx, "df"), [Some(7)], "{query}");

            let change = context_change(&mut ctx, query, &no_params());
            ctx.unregister("df");
            let err = apply_error(&mut ctx, change);
            assert!(
                err.contains("requires a registered table"),
                "{query}: {err}"
            );
            assert!(ctx.get_tables().is_empty(), "{query}");
        }
    }

    fn table_a(ctx: &mut SQLContext, table: &str) -> Vec<Option<i64>> {
        let rows = ctx
            .execute(&format!("SELECT a FROM {table} ORDER BY a"))
            .unwrap();
        let rows = rows.collect().unwrap();
        rows.column("a").unwrap().i64().unwrap().to_vec()
    }
}
