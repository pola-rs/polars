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
    for query in ["INSERT INTO df VALUES ($1)", "CREATE MACRO m(x) AS x + 1"] {
        let err = resolve_error(&mut ctx, query, &one_param());
        assert!(err.contains("changes the context"), "{query}: {err}");
    }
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
        "COPY df FROM 'df.csv'",
    ] {
        let SqlAction::Context { sql } = resolve(&mut ctx, query) else {
            panic!("{query}: expected a context change")
        };
        assert_eq!(sql, query);
    }
    // The context holds the table as it was.
    assert_eq!(ctx.get_tables(), ["df"]);
    let rows = ctx.execute("SELECT a FROM df").unwrap().collect().unwrap();
    assert_eq!(rows, df! { "a" => [1i64, 2, 3] }.unwrap());
}

/// Statements that `execute` never performs are errors in `resolve` too.
#[test]
fn resolve_unperformable_error() {
    let mut ctx = context();
    for query in [
        "MERGE INTO df USING df AS s ON df.a = s.a WHEN MATCHED THEN DELETE",
        "ALTER TABLE df ADD COLUMN b INT",
        "CREATE SCHEMA s",
        "DROP SCHEMA s",
        "DROP INDEX i",
        "WITH n AS (SELECT 1 AS a) DELETE FROM df",
        "WITH n AS (SELECT 1 AS a) UPDATE df SET a = 0",
        "BEGIN",
    ] {
        assert!(ctx.execute(query).is_err(), "{query}");
        resolve_error(&mut ctx, query, &no_params());
    }
    let mut ctx = lake_context();
    for query in [
        "COPY lake.sales.orders FROM 'x.csv'",
        "WITH n AS (SELECT 1 AS x) DELETE FROM lake.sales.orders",
    ] {
        assert!(ctx.execute(query).is_err(), "{query}");
        resolve_error(&mut ctx, query, &no_params());
    }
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
