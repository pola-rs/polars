use std::sync::Arc;

use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_plan::dsl::DslPlan;
use polars_sql::*;

fn context() -> SQLContext {
    let ctx = SQLContext::new();
    ctx.register("df", df! { "a" => [1i64, 2, 3] }.unwrap().lazy());
    ctx
}

/// A context with the catalog `lake` attached.
fn lake_context() -> SQLContext {
    let mut ctx = context();
    ctx.register_catalog("lake", None, false).unwrap();
    ctx
}

fn no_params() -> QueryParams {
    QueryParams::default()
}

fn one_param() -> QueryParams {
    QueryParams::Positional(vec![Scalar::new(DataType::Int64, AnyValue::Int64(1))])
}

fn resolve(ctx: &mut SQLContext, query: &str) -> SqlAction {
    ctx.resolve(query, vec![], &no_params())
        .unwrap_or_else(|e| panic!("{query}: {e}"))
}

/// `query` resolved with a scan of `rows` for each catalog table that it reads.
fn resolve_reading(ctx: &mut SQLContext, query: &str, rows: &DataFrame) -> SqlAction {
    let scans = ctx
        .catalog_tables(query)
        .unwrap()
        .into_iter()
        .map(|read| (read.key, rows.clone().lazy()))
        .collect();
    ctx.resolve(query, scans, &no_params())
        .unwrap_or_else(|e| panic!("{query}: {e}"))
}

fn resolve_error(ctx: &mut SQLContext, query: &str, params: &QueryParams) -> String {
    match ctx.resolve(query, vec![], params) {
        Ok(_) => panic!("{query}: resolved"),
        Err(e) => e.to_string(),
    }
}

fn rows(action: SqlAction) -> LazyFrame {
    match action {
        SqlAction::Rows(rows) => rows,
        _ => panic!("expected rows"),
    }
}

fn catalog(action: SqlAction) -> CatalogAction {
    match action {
        SqlAction::Catalog(action) => *action,
        _ => panic!("expected a catalog action"),
    }
}

fn written_rows(action: SqlAction) -> DataFrame {
    match catalog(action) {
        CatalogAction::Write { rows, .. } => (*rows).collect().unwrap(),
        _ => panic!("expected a write"),
    }
}

fn orders() -> CatalogTable {
    CatalogTable {
        catalog: "lake".into(),
        identifier: vec!["sales".into(), "orders".into()],
        ref_suffix: None,
        branch: None,
    }
}

fn x_rows() -> DataFrame {
    df! { "x" => [1i64, 2] }.unwrap()
}

#[test]
fn resolve_query_deferred() {
    let mut ctx = context();
    let rows = rows(resolve(&mut ctx, "SELECT a FROM df WHERE a > 1"));
    // As `execute` does.
    assert!(matches!(rows.logical_plan, DslPlan::SQL { .. }));
    assert_eq!(rows.collect().unwrap(), df! { "a" => [2i64, 3] }.unwrap());
}

#[test]
fn resolve_missing_table_collect_error() {
    let mut ctx = context();
    let rows = rows(resolve(&mut ctx, "SELECT * FROM missing"));
    let err = rows.collect().unwrap_err().to_string();
    assert!(err.contains("'missing' was not found"), "{err}");
}

#[test]
fn resolve_params_bound() {
    let mut ctx = context();
    let action = ctx
        .resolve("SELECT a FROM df WHERE a > $1", vec![], &one_param())
        .unwrap();
    assert_eq!(
        rows(action).collect().unwrap(),
        df! { "a" => [2i64, 3] }.unwrap()
    );
}

#[test]
fn resolve_macros_and_views_used() {
    let mut ctx = lake_context();
    for query in [
        "CREATE MACRO add1(x) AS x + 1",
        "CREATE VIEW v AS SELECT a FROM df WHERE a > 2",
    ] {
        ctx.execute(query).unwrap().collect().unwrap();
    }
    let expected = df! { "b" => [2i64, 3, 4] }.unwrap();
    let query = "SELECT add1(a) AS b FROM df";
    assert_eq!(rows(resolve(&mut ctx, query)).collect().unwrap(), expected);
    let query = "INSERT INTO lake.sales.orders SELECT add1(a) AS b FROM df";
    assert_eq!(written_rows(resolve(&mut ctx, query)), expected);
    let viewed = rows(resolve(&mut ctx, "SELECT * FROM v"))
        .collect()
        .unwrap();
    assert_eq!(viewed, df! { "a" => [3i64] }.unwrap());
}

#[test]
fn resolve_catalog_read() {
    let mut ctx = lake_context();
    let query = "SELECT x FROM lake.sales.orders WHERE x > 1";
    let action = resolve_reading(&mut ctx, query, &x_rows());
    assert_eq!(
        rows(action).collect().unwrap(),
        df! { "x" => [2i64] }.unwrap()
    );
}

#[test]
fn resolve_catalog_scan_missing_collect_error() {
    let mut ctx = lake_context();
    let rows = rows(resolve(&mut ctx, "SELECT x FROM lake.sales.orders"));
    let err = rows.collect().unwrap_err().to_string();
    assert!(err.contains("orders"), "{err}");
}

#[test]
fn resolve_descriptions_rows() {
    let mut ctx = context();
    let described = rows(resolve(&mut ctx, "DESCRIBE SELECT a FROM df"));
    assert_eq!(described.collect().unwrap().height(), 1);
    let tables = rows(resolve(&mut ctx, "SHOW TABLES")).collect().unwrap();
    assert_eq!(tables, df! { "name" => ["df"] }.unwrap());
    let explained = rows(resolve(&mut ctx, "EXPLAIN SELECT a FROM df"));
    assert!(explained.collect().unwrap().height() > 0);
}

#[test]
#[cfg(feature = "csv")]
fn resolve_copy_write_file() {
    let path = std::env::temp_dir().join(format!("polars_sql_resolve_{}.csv", std::process::id()));
    let target = path.to_str().unwrap().replace('\\', "/");
    let mut ctx = context();
    let action = resolve(&mut ctx, &format!("COPY (SELECT a FROM df) TO '{target}'"));
    let SqlAction::WriteFile(write) = action else {
        panic!("expected a file write")
    };
    assert!(matches!(write.logical_plan, DslPlan::Sink { .. }));
    assert!(!path.exists());
}

#[test]
fn resolve_catalog_insert() {
    let mut ctx = lake_context();
    let action = catalog(resolve(
        &mut ctx,
        "INSERT INTO lake.sales.orders SELECT a FROM df WHERE a > 1",
    ));
    let CatalogAction::Write {
        table,
        columns,
        rows,
        overwrite,
        ..
    } = action
    else {
        panic!("expected a write")
    };
    assert_eq!(table, orders());
    assert!(columns.is_empty());
    assert!(!overwrite);
    assert_eq!(
        (*rows).collect().unwrap(),
        df! { "a" => [2i64, 3] }.unwrap()
    );

    let action = catalog(resolve(
        &mut ctx,
        "INSERT OVERWRITE lake.sales.orders (x) SELECT a FROM df",
    ));
    let CatalogAction::Write {
        columns, overwrite, ..
    } = action
    else {
        panic!("expected a write")
    };
    assert_eq!(columns, ["x"]);
    assert!(overwrite);
}

#[test]
fn resolve_catalog_insert_values_lazy() {
    let mut ctx = lake_context();
    let action = resolve(&mut ctx, "INSERT INTO lake.sales.orders VALUES (7), (8)");
    let written = written_rows(action);
    assert_eq!(written.column("column_0").unwrap().len(), 2);
}

#[test]
fn resolve_catalog_insert_with_cte() {
    let mut ctx = lake_context();
    let query = "WITH n AS (SELECT a FROM df WHERE a > 1) \
                 INSERT INTO lake.sales.orders SELECT a FROM n";
    assert_eq!(
        written_rows(resolve(&mut ctx, query)),
        df! { "a" => [2i64, 3] }.unwrap()
    );
}

#[test]
fn resolve_catalog_write_reads_catalog() {
    let mut ctx = lake_context();
    let query = "INSERT INTO lake.sales.big SELECT x FROM lake.sales.orders WHERE x > 1";
    assert_eq!(
        written_rows(resolve_reading(&mut ctx, query, &x_rows())),
        df! { "x" => [2i64] }.unwrap()
    );
    let query = "INSERT INTO lake.sales.big SELECT * FROM missing";
    let CatalogAction::Write { rows, .. } = catalog(resolve(&mut ctx, query)) else {
        panic!("expected a write")
    };
    let err = (*rows).collect().unwrap_err().to_string();
    assert!(err.contains("'missing' was not found"), "{err}");
}

#[test]
fn resolve_catalog_create() {
    let mut ctx = lake_context();
    let query = "CREATE TABLE lake.sales.big AS SELECT x FROM lake.sales.orders WHERE x > 1";
    let CatalogAction::Create {
        contents: TableContents::Filled(rows),
        ..
    } = catalog(resolve_reading(&mut ctx, query, &x_rows()))
    else {
        panic!("expected a filled create")
    };
    assert_eq!((*rows).collect().unwrap(), df! { "x" => [2i64] }.unwrap());

    let action = catalog(resolve(
        &mut ctx,
        "CREATE TABLE lake.sales.empty (x INT NOT NULL)",
    ));
    let CatalogAction::Create {
        contents: TableContents::Empty(schema),
        required,
        ..
    } = action
    else {
        panic!("expected an empty create")
    };
    assert_eq!(schema, Schema::from_iter([("x".into(), DataType::Int32)]));
    assert_eq!(required, ["x"]);
}

#[test]
fn resolve_catalog_statement_unresolved() {
    let mut ctx = lake_context();
    let action = catalog(resolve(
        &mut ctx,
        "DELETE FROM lake.sales.orders WHERE x = 1",
    ));
    assert!(matches!(
        action,
        CatalogAction::Statement(CatalogStatement::Delete { .. })
    ));
    let action = catalog(resolve(&mut ctx, "DROP TABLE lake.sales.orders"));
    assert!(matches!(
        action,
        CatalogAction::Statement(CatalogStatement::DropTable { .. })
    ));
}

#[test]
fn resolve_change_params_error() {
    let mut ctx = lake_context();
    let err = resolve_error(&mut ctx, "DROP TABLE lake.sales.orders", &one_param());
    assert!(err.contains("changes a catalog"), "{err}");
    let err = resolve_error(&mut ctx, "CREATE MACRO m(x) AS x + 1", &one_param());
    assert!(err.contains("not used"), "{err}");
}

fn context_change(ctx: &mut SQLContext, query: &str, params: &QueryParams) -> ContextChange {
    match ctx.resolve(query, vec![], params) {
        Ok(SqlAction::Context(change)) => *change,
        Ok(_) => panic!("{query}: expected a context change"),
        Err(e) => panic!("{query}: {e}"),
    }
}

fn table_a(ctx: &mut SQLContext, table: &str) -> Vec<Option<i64>> {
    let rows = ctx
        .execute(&format!("SELECT a FROM {table} ORDER BY a"))
        .unwrap();
    let rows = rows.collect().unwrap();
    rows.column("a").unwrap().i64().unwrap().to_vec()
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

#[test]
fn resolve_context_changes_unapplied() {
    let mut ctx = context();
    for query in [
        "CREATE TABLE t AS SELECT a FROM df",
        "CREATE VIEW v AS SELECT a FROM df",
        "INSERT INTO df VALUES (4)",
        "WITH n AS (SELECT 4 AS a) INSERT INTO df SELECT a FROM n",
        "DELETE FROM df WHERE a = 1",
        "UPDATE df SET a = 0",
        "TRUNCATE df",
        "DROP TABLE df",
        "CREATE MACRO m(x) AS x + 1",
    ] {
        context_change(&mut ctx, query, &no_params());
    }
    // The context holds the table as it was.
    assert_eq!(ctx.get_tables(), ["df"]);
    let rows = ctx.execute("SELECT a FROM df").unwrap().collect().unwrap();
    assert_eq!(rows, df! { "a" => [1i64, 2, 3] }.unwrap());
}

fn execute_error(ctx: &mut SQLContext, query: &str) -> String {
    match ctx.execute(query) {
        Ok(_) => panic!("{query}: executed"),
        Err(e) => e.to_string(),
    }
}

/// `execute` and `resolve` reject the same statements, with the same error.
#[test]
fn resolve_rejects_as_execute() {
    let mut ctx = context();
    ctx.execute("CREATE MACRO m(x) AS x")
        .unwrap()
        .collect()
        .unwrap();
    for query in [
        // never performed
        "MERGE INTO df USING df AS s ON df.a = s.a WHEN MATCHED THEN DELETE",
        "ALTER TABLE df ADD COLUMN b INT",
        "CREATE SCHEMA s",
        "DROP SCHEMA s",
        "DROP INDEX i",
        "WITH n AS (SELECT 1 AS a) DELETE FROM df",
        "WITH n AS (SELECT 1 AS a) UPDATE df SET a = 0",
        "BEGIN",
        // performed, but not on this context
        "DROP TABLE missing",
        "DROP VIEW missing",
        "TRUNCATE missing",
        "CREATE VIEW df AS SELECT 1 AS a",
        "INSERT INTO df VALUES (1, 2)",
        "UPDATE df SET nope = 1",
        "DROP MACRO nope",
        "CREATE MACRO m(x) AS x + 1",
    ] {
        let executed = execute_error(&mut ctx, query);
        assert_eq!(
            resolve_error(&mut ctx, query, &no_params()),
            executed,
            "{query}"
        );
    }
    let mut ctx = lake_context();
    for query in [
        "COPY lake.sales.orders FROM 'x.csv'",
        "WITH n AS (SELECT 1 AS x) DELETE FROM lake.sales.orders",
    ] {
        let executed = execute_error(&mut ctx, query);
        assert_eq!(
            resolve_error(&mut ctx, query, &no_params()),
            executed,
            "{query}"
        );
    }
}

/// `execute` leaves a statement that changes a catalog to the caller.
#[test]
fn execute_catalog_statement_error() {
    let mut ctx = lake_context();
    for (query, what) in [
        (
            "CREATE TABLE lake.sales.t (x INT)",
            "CREATE TABLE of catalog table 'lake.sales.t'",
        ),
        (
            "CREATE TABLE lake.sales.t AS SELECT a FROM df",
            "CREATE TABLE of catalog table 'lake.sales.t'",
        ),
        (
            "INSERT INTO lake.sales.orders SELECT a FROM df",
            "INSERT of catalog table 'lake.sales.orders'",
        ),
        (
            "INSERT OVERWRITE lake.sales.orders SELECT a FROM df",
            "INSERT OVERWRITE of catalog table",
        ),
        (
            "WITH n AS (SELECT 1 AS a) INSERT INTO lake.sales.orders SELECT a FROM n",
            "INSERT of catalog table",
        ),
        ("DELETE FROM lake.sales.orders", "DELETE of catalog table"),
        (
            "UPDATE lake.sales.orders SET x = 1",
            "UPDATE of catalog table",
        ),
        (
            "MERGE INTO lake.sales.orders AS t USING df ON t.x = df.a WHEN MATCHED THEN DELETE",
            "MERGE into catalog table",
        ),
        (
            "TRUNCATE TABLE lake.sales.orders",
            "TRUNCATE of catalog table",
        ),
        (
            "DROP TABLE lake.sales.orders",
            "DROP TABLE of catalog table",
        ),
        (
            "ALTER TABLE lake.sales.orders ADD COLUMN y INT",
            "ALTER TABLE of catalog table",
        ),
        (
            "CREATE SCHEMA lake.s",
            "CREATE SCHEMA of catalog schema 'lake.s'",
        ),
        (
            "DROP SCHEMA lake.s",
            "DROP SCHEMA of catalog schema 'lake.s'",
        ),
        (
            "CALL lake.system.rewrite_manifests(table => 'sales.orders')",
            "CALL on catalog table",
        ),
    ] {
        let err = execute_error(&mut ctx, query);
        assert!(err.contains(what), "{query}: {err}");
        assert!(
            err.contains("must be performed on the catalog"),
            "{query}: {err}"
        );
    }
    assert_eq!(ctx.get_tables(), ["df"]);
}

/// The rows of these changes are computed when the change is applied: only `apply` fails.
#[test]
fn resolve_computes_nothing() {
    let file = std::env::temp_dir().join(format!("polars_sql_copy_bad_{}.csv", std::process::id()));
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

#[test]
fn resolve_error_leaves_no_scans() {
    let mut ctx = lake_context();
    let key = ["lake", "sales", "orders"].map(String::from).to_vec();
    let scans = vec![(key, x_rows().lazy())];
    // A syntax error.
    let query = "SELECT x FROM lake.sales.orders WHERE";
    assert!(ctx.resolve(query, scans, &no_params()).is_err());
    let read = ctx.execute("SELECT x FROM lake.sales.orders").unwrap();
    assert!(read.collect().is_err());
    assert_eq!(ctx.get_tables(), ["df"]);
}

/// A deferred plan holds a query. Other SQL in one is an error, not a context change.
#[test]
fn deferred_context_change_error() {
    let _ctx = context(); // registers the SQL resolver
    let df = df! { "a" => [1i64] }.unwrap().lazy();
    let plan = DslPlan::SQL {
        query: Arc::new("TRUNCATE df".to_string()),
        relations: vec![("df".into(), df.logical_plan)],
        catalog_tables: vec![],
        // as after deserialization
        cached_stmt: Default::default(),
    };
    let err = LazyFrame::from(plan).collect().unwrap_err().to_string();
    assert!(err.contains("can't be planned as a query"), "{err}");
}

/// A table held in memory takes inserted rows in memory, so its plan doesn't grow.
#[test]
fn insert_keeps_table_in_memory() {
    let mut ctx = context();
    for _ in 0..3 {
        ctx.execute("INSERT INTO df VALUES (4)")
            .unwrap()
            .collect()
            .unwrap();
    }
    let table = ctx.execute("INSERT INTO df VALUES (5)").unwrap();
    assert!(matches!(table.logical_plan, DslPlan::DataFrameScan { .. }));
    assert_eq!(table.collect().unwrap().height(), 7);
}

/// A view expands its macros when it is read, so creating one that exists expands nothing.
#[test]
fn create_existing_view_skips_macros() {
    let mut ctx = context();
    for query in [
        "CREATE MACRO m(x) AS x + 1",
        "CREATE VIEW v AS SELECT a FROM df",
    ] {
        ctx.execute(query).unwrap().collect().unwrap();
    }
    let query = "CREATE VIEW IF NOT EXISTS v AS SELECT m(DISTINCT a) FROM df";
    let out = ctx.execute(query).unwrap().collect().unwrap();
    assert_eq!(out, df! { "Response" => ["CREATE VIEW v"] }.unwrap());
}
