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
    assert_eq!(overwrite, None);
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
    assert_eq!(overwrite, Some(PartitionOverwrite::Static));
}

#[test]
fn resolve_catalog_insert_partition_overwrite() {
    let mut ctx = lake_context();
    let set = "SET partition_overwrite = 'dynamic'";
    let mode = |ctx: &mut SQLContext| {
        let query = "INSERT OVERWRITE lake.sales.orders SELECT a FROM df";
        match catalog(resolve(ctx, query)) {
            CatalogAction::Write { overwrite, .. } => overwrite,
            _ => panic!("expected a write"),
        }
    };
    // Resolving a statement does not run it.
    assert!(matches!(resolve(&mut ctx, set), SqlAction::Context(_)));
    assert_eq!(mode(&mut ctx), Some(PartitionOverwrite::Static));
    let _response = ctx.execute(set).unwrap();
    assert_eq!(mode(&mut ctx), Some(PartitionOverwrite::Dynamic));
}

#[test]
fn resolve_catalog_insert_partition() {
    let mut ctx = lake_context();
    let query =
        "INSERT OVERWRITE lake.sales.orders PARTITION (d = DATE '2026-01-01', k) SELECT a FROM df";
    // An entry without a value needs dynamic mode.
    let err = resolve_error(&mut ctx, query, &no_params());
    assert!(err.contains("partition_overwrite = 'dynamic'"), "{err}");
    let _response = ctx.execute("SET partition_overwrite = 'dynamic'").unwrap();
    let CatalogAction::Write { partition, .. } = catalog(resolve(&mut ctx, query)) else {
        panic!("expected a write")
    };
    assert_eq!(
        partition,
        [
            PartitionEntry {
                column: "d".into(),
                value: Some(PartitionLiteral::Date("2026-01-01".into())),
            },
            PartitionEntry {
                column: "k".into(),
                value: None,
            },
        ]
    );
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
    // The query of a catalog write is planned when it is resolved.
    let query = "INSERT INTO lake.sales.big SELECT * FROM missing";
    let err = resolve_error(&mut ctx, query, &no_params());
    assert!(err.contains("'missing' was not found"), "{err}");
    assert!(err.contains("LINE 1: INSERT INTO lake.sales.big"), "{err}");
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
        default_credential_provider: None,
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

/// A frame that runs `on_schema` the first time its schema is resolved.
fn with_schema_hook(lf: LazyFrame, on_schema: impl Fn() + Send + Sync + 'static) -> LazyFrame {
    let called = std::sync::atomic::AtomicBool::new(false);
    lf.map(
        Ok,
        AllowedOptimizations::empty(),
        Some(Arc::new(move |schema: &Schema| {
            if !called.swap(true, std::sync::atomic::Ordering::Relaxed) {
                on_schema();
            }
            Ok(Arc::new(schema.clone()))
        })),
        None,
    )
}

/// Planning a statement that reads its own target leaves the shared tables alone: another
/// handle that replaces the target meanwhile keeps its table, also when the change is dropped.
#[test]
fn resolve_leaves_shared_tables() {
    let mut ctx = context();
    for (query, resolves) in [
        ("INSERT INTO df SELECT a FROM src", true),
        ("DELETE FROM df WHERE a IN (SELECT a FROM src)", true),
        ("INSERT INTO df SELECT b FROM src", false),
        ("DELETE FROM df WHERE a IN (SELECT b FROM src)", false),
    ] {
        let other = ctx.clone();
        let source = with_schema_hook(df! { "a" => [5i64] }.unwrap().lazy(), move || {
            other.register("df", df! { "a" => [99i64] }.unwrap().lazy())
        });
        ctx.register("src", source);
        ctx.register("df", df! { "a" => [1i64] }.unwrap().lazy());
        match resolves {
            true => drop(context_change(&mut ctx, query, &no_params())),
            false => drop(resolve_error(&mut ctx, query, &no_params())),
        }
        let df = ctx.execute("SELECT a FROM df").unwrap().collect().unwrap();
        assert_eq!(df, df! { "a" => [99i64] }.unwrap(), "{query}");
    }
}

/// A target read through a view shares one plan with the target, so each self-insert doubles
/// the rows and the table stays in memory.
#[test]
fn self_insert_through_view() {
    let mut ctx = context();
    ctx.execute("CREATE VIEW v AS SELECT a FROM df")
        .unwrap()
        .collect()
        .unwrap();
    for height in [6, 12, 24] {
        let table = ctx.execute("INSERT INTO df SELECT a FROM v").unwrap();
        assert!(matches!(table.logical_plan, DslPlan::DataFrameScan { .. }));
        assert_eq!(table.collect().unwrap().height(), height);
    }
    let query = "DELETE FROM df WHERE a IN (SELECT a FROM v WHERE a > 1)";
    let table = ctx.execute(query).unwrap().collect().unwrap();
    assert_eq!(table.height(), 8);
}

/// An `INSERT` whose target is dropped while its rows are computed fails, and leaves the
/// target dropped.
#[test]
fn insert_target_dropped_while_computing() {
    let mut ctx = SQLContext::new();
    let other = ctx.clone();
    let table = df! { "a" => [1i64, 2, 3] }.unwrap().lazy().map(
        move |df| {
            other.unregister("t");
            Ok(df)
        },
        AllowedOptimizations::empty(),
        None,
        Some("drop_target"),
    );
    ctx.register("t", table);
    let err = execute_error(&mut ctx, "INSERT INTO t SELECT * FROM t");
    assert!(err.contains("requires a registered table"), "{err}");
    assert!(ctx.get_tables().is_empty());
}

/// An error of making a change is located at the statement, which changes nothing.
#[test]
fn change_error_located() {
    let mut ctx = SQLContext::new();
    ctx.register("t", df! { "a" => [1i32] }.unwrap().lazy());
    for sql in ["INSERT INTO t VALUES (2147483648)", "BEGIN"] {
        let err = ctx.execute(sql).err().expect(sql);
        let line = err.sql_location().map(|location| location.line.as_str());
        assert_eq!(line, Some(sql), "{err}");
    }
    let t = ctx.execute("SELECT a FROM t").unwrap().collect().unwrap();
    assert_eq!(t, df! { "a" => [1i32] }.unwrap());
}

/// A catalog write writes the rows of its query as written, also where printing the query as
/// SQL would change it.
#[test]
fn catalog_write_rows_as_query() {
    let mut ctx = lake_context();
    ctx.execute("CREATE MACRO plus_one(x) AS x + 1")
        .unwrap()
        .collect()
        .unwrap();
    for (query, expected) in [
        ("VALUES ('a''''b')", df! { "column_0" => ["a''b"] }.unwrap()),
        (
            "SELECT list_transform([1, 2], lambda x: x + 1) AS b",
            df! { "b" => [Series::new("".into(), [2i64, 3])] }.unwrap(),
        ),
        (
            "WITH n AS (SELECT a FROM df WHERE a > 1) SELECT plus_one(a) AS a FROM n",
            df! { "a" => [3i64, 4] }.unwrap(),
        ),
    ] {
        let direct = ctx.execute(query).unwrap().collect().unwrap();
        assert_eq!(direct, expected, "{query}");
        let insert = format!("INSERT INTO lake.sales.orders {query}");
        let CatalogAction::Write { rows, .. } = catalog(resolve(&mut ctx, &insert)) else {
            panic!("{insert}: expected a write")
        };
        // No SQL text that a serialized plan would parse again.
        let deferred = (&rows.logical_plan)
            .into_iter()
            .any(|plan| matches!(plan, DslPlan::SQL { .. }));
        assert!(!deferred, "{insert}");
        assert_eq!((*rows).collect().unwrap(), expected, "{insert}");
        let create = format!("CREATE TABLE lake.sales.big AS {query}");
        let CatalogAction::Create {
            contents: TableContents::Filled(rows),
            ..
        } = catalog(resolve(&mut ctx, &create))
        else {
            panic!("{create}: expected a filled create")
        };
        assert_eq!((*rows).collect().unwrap(), expected, "{create}");
    }
    // A write that reads its own table reads the scan it is given.
    let query = "WITH o AS (SELECT x FROM lake.sales.orders) \
                 INSERT INTO lake.sales.orders SELECT x + 10 AS x FROM o";
    assert_eq!(
        written_rows(resolve_reading(&mut ctx, query, &x_rows())),
        df! { "x" => [11i64, 12] }.unwrap()
    );
}

/// `CREATE <first> x` with option `option`, while another handle creates `<second> x` as the
/// query of the first is planned.
fn create_while_planning(first: &str, second: &'static str, option: &str) {
    let mut ctx = SQLContext::new();
    let other = ctx.clone();
    let source = with_schema_hook(df! { "a" => [1i64] }.unwrap().lazy(), move || {
        let query = format!("CREATE {second} x AS SELECT 99 AS a");
        other.clone().execute(&query).unwrap().collect().unwrap();
    });
    ctx.register("src", source);
    let query = match option {
        "OR REPLACE" => format!("CREATE OR REPLACE {first} x AS SELECT a FROM src"),
        _ => format!("CREATE {first} {option} x AS SELECT a FROM src"),
    };
    let created = ctx.execute(&query);
    assert_eq!(created.is_ok(), option == "IF NOT EXISTS", "{query}");
    assert_eq!(ctx.get_tables(), ["src", "x"], "{query}");
    let x = ctx.execute("SELECT a FROM x").unwrap().collect().unwrap();
    assert_eq!(x, df! { "a" => [99i32] }.unwrap(), "{query}");
}

/// A table and a view never share a name, also when both are created at once: the second fails,
/// unless `IF NOT EXISTS`.
#[test]
fn create_table_and_view_of_one_name() {
    for option in ["", "IF NOT EXISTS", "OR REPLACE"] {
        create_while_planning("TABLE", "VIEW", option);
        create_while_planning("VIEW", "TABLE", option);
    }
}

/// An `INSERT` into `t` while another handle registers and drops `t` beside `T` writes to the
/// table whose rows it read, or fails. Depends on thread scheduling.
#[test]
fn insert_while_name_case_changes() {
    let mut ctx = SQLContext::new();
    let other = ctx.clone();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stopped = stop.clone();
    let writer = std::thread::spawn(move || {
        while !stopped.load(std::sync::atomic::Ordering::Relaxed) {
            other.register("t", df! { "a" => [99i64] }.unwrap().lazy());
            other.unregister("t");
        }
    });
    for _ in 0..300 {
        ctx.register("T", df! { "a" => [1i64] }.unwrap().lazy());
        let _ = ctx.execute("INSERT INTO t VALUES (0)");
        let upper = ctx.execute("SELECT a FROM T").unwrap().collect().unwrap();
        let values = upper.column("a").unwrap().i64().unwrap().to_vec();
        assert!(
            values == [Some(1)] || values == [Some(1), Some(0)],
            "T holds {values:?}"
        );
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    writer.join().unwrap();
}

#[test]
fn caught_panic_keeps_tables_shared() -> PolarsResult<()> {
    let mut ctx = SQLContext::new();
    let other = ctx.clone();
    let src = df! {"a" => [1i64]}?.lazy().map(
        Ok,
        AllowedOptimizations::empty(),
        Some(Arc::new(|_: &Schema| -> PolarsResult<Arc<Schema>> {
            panic!("schema callback")
        })),
        None,
    );
    ctx.register("src", src);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ctx.execute("CREATE VIEW v AS SELECT a FROM src");
    }));
    assert!(result.is_err());
    other.register("later", df! {"a" => [2i64]}?.lazy());
    assert_eq!(ctx.get_tables(), other.get_tables());
    Ok(())
}
