use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use polars_catalog::PinnedTable;
use polars_core::prelude::*;
#[cfg(feature = "parquet")]
use polars_lazy::frame::LazyFrame;
#[cfg(feature = "parquet")]
use polars_plan::dsl::ScanSources;
use polars_plan::dsl::{ScanRequest, ScanResponse, TableFormat, TableFormatFns, TableScanProvider};
use polars_sql::SQLContext;
use polars_sql::keywords::all_functions;

static OPENED: AtomicUsize = AtomicUsize::new(0);
static READ: AtomicUsize = AtomicUsize::new(0);

/// A table whose only column is named after its path and version.
struct Table(PlSmallStr);

impl TableScanProvider for Table {
    fn schema(&self) -> Arc<Schema> {
        Arc::new(Schema::from_iter([(self.0.clone(), DataType::Int64)]))
    }

    fn has_tight_statistics(&self) -> bool {
        false
    }

    /// Three rows, from a Parquet file.
    #[cfg(feature = "parquet")]
    fn plan(&self, _request: &ScanRequest) -> PolarsResult<ScanResponse> {
        let mut df = df!(self.0.as_str() => [1i64, 2, 3])?;
        let mut file = Vec::new();
        polars_io::prelude::ParquetWriter::new(&mut file).finish(&mut df)?;
        let sources = ScanSources::Buffers([file.into()].into_iter().collect());
        let scan = LazyFrame::scan_parquet_sources(sources, Default::default())?.logical_plan;
        Ok(ScanResponse { scan })
    }

    #[cfg(not(feature = "parquet"))]
    fn plan(&self, _request: &ScanRequest) -> PolarsResult<ScanResponse> {
        unreachable!("no query is run")
    }
}

/// The path that `read_iceberg(<args>)` opens.
fn scan(ctx: &mut SQLContext, args: &str) -> Result<String, String> {
    call(ctx, "read_iceberg", args)
}

/// The path that `SELECT * FROM <function>(<args>)` opens.
fn call(ctx: &mut SQLContext, function: &str, args: &str) -> Result<String, String> {
    let schema = ctx
        .execute(&format!("SELECT * FROM {function}({args})"))
        .and_then(|mut lf| lf.collect_schema())
        .map_err(|e| e.to_string())?;
    Ok(schema.get_at_index(0).unwrap().0.to_string())
}

#[test]
fn read_iceberg() {
    let ctx = &mut SQLContext::new();
    let create_macro = "CREATE MACRO read_iceberg(x) AS TABLE SELECT x";
    let is_listed = || all_functions().contains(&"read_iceberg");
    assert!(!is_listed());
    assert!(SQLContext::new().execute(create_macro).is_ok());
    let error = scan(ctx, "'t.metadata.json'").unwrap_err();
    assert!(error.contains("'read_iceberg' is not supported"), "{error}");

    let register = || {
        TableFormat::Iceberg.set_fns(TableFormatFns {
            open: |table, version, _options| {
                let PinnedTable::Iceberg {
                    metadata_location,
                    metadata,
                    ..
                } = table;
                OPENED.fetch_add(1, Ordering::Relaxed);
                metadata.get_or_init(|| {
                    READ.fetch_add(1, Ordering::Relaxed);
                    Default::default()
                });
                let name = match version {
                    None => metadata_location.to_string(),
                    Some(version) => format!("{metadata_location} {version:?}"),
                };
                Ok(Arc::new(Table(name.into())))
            },
            pruning_filter: |_, _, _| None,
            metadata_table: |_, _| Ok(None),
            metadata_table_schema: |_| None,
        })
    };
    assert!(register());
    assert!(!register());
    assert!(!is_listed());
    polars_sql::enable_read_iceberg();
    assert!(is_listed());
    assert!(SQLContext::new().execute(create_macro).is_err());
    let error = call(ctx, "scan_iceberg", "'t'").unwrap_err();
    assert!(error.contains("`read_iceberg("), "{error}");

    let cwd = std::env::current_dir().unwrap();
    let home = std::env::home_dir().unwrap();
    let path = |p: std::path::PathBuf| p.to_str().unwrap().replace('\\', "/");
    for (arg, expected) in [
        ("'s3://b/t.metadata.json'", "s3://b/t.metadata.json".into()),
        ("'t.metadata.json'", path(cwd.join("t.metadata.json"))),
        ("'~/t.metadata.json'", path(home.join("t.metadata.json"))),
        // Only a `file://` URI without a hostname is decoded.
        (
            "'s3://b/a%20b/t.metadata.json'",
            "s3://b/a%20b/t.metadata.json".into(),
        ),
        (
            "'file://host/a%20b/t.metadata.json'",
            "file://host/a%20b/t.metadata.json".into(),
        ),
        // A time on `main` is a time.
        (
            "'s3://b/t', snapshot_id => -1",
            "s3://b/t Snapshot(-1)".into(),
        ),
        (
            "'s3://b/t', REF => 'main'",
            r#"s3://b/t Ref("main")"#.into(),
        ),
        (
            "'s3://b/t', as_of => DATE '1970-01-02', ref => 'main'",
            "s3://b/t Timestamp(86400000000)".into(),
        ),
    ] {
        assert_eq!(scan(ctx, arg), Ok(expected));
    }

    for (args, message) in [
        ("", "expects a file path"),
        ("1", "expects the path of a table metadata file"),
        ("['a', 'b']", "expects the path of a table metadata file"),
        ("'a', 'b'", "options must be named with '=>' (found: 'b')"),
        (
            "'a', storage_options => 'b'",
            "'storage_options' is not supported in SQL: cloud credentials are read from",
        ),
        ("'a', b => 1", "unknown `read_iceberg` option 'b'"),
        (
            "'a', snapshot_id => 1, ref => 'b'",
            "cannot combine `snapshot_id` with `ref`",
        ),
        (
            "'a', ref => 'b', as_of => '2026-01-01'",
            "cannot combine `ref` with `as_of`: a time is read on the main branch only",
        ),
        ("'a', snapshot_id => 'b'", "expects a 64-bit integer"),
        ("'a', as_of => 1", "expects a timestamp"),
        (
            "'a') FOR VERSION AS OF 'b' --",
            "`read_iceberg` takes the version as an option",
        ),
        (
            "'hf://datasets/n/r/t.metadata.json'",
            "does not read Hugging Face locations",
        ),
    ] {
        let error = scan(ctx, args).unwrap_err();
        assert!(error.contains(message), "{args}: {error}");
    }

    // The alias.
    assert!(all_functions().contains(&"iceberg_scan"));
    let path = "s3://b/t.metadata.json";
    assert_eq!(
        call(ctx, "iceberg_scan", &format!("'{path}'")),
        Ok(path.into())
    );
    let error = call(ctx, "ICEBERG_SCAN", "1").unwrap_err();
    assert!(error.contains("`iceberg_scan` expects the path"), "{error}");

    // A statement opens a table once, also in a subquery, and reads its metadata file once.
    let read = |path: &str| format!("read_iceberg('s3://b/{path}')");
    let (a, b) = (read("a"), read("b"));
    let a_ref = "read_iceberg('s3://b/a', ref => 'r')";
    let on = r#"ON x."s3://b/a" = y."s3://b/a""#;
    for (query, opened, read) in [
        (format!("SELECT x.* FROM {a} x JOIN {a} y {on}"), 1, 1),
        (
            format!("SELECT * FROM {a} WHERE EXISTS (SELECT 1 FROM {a})"),
            1,
            1,
        ),
        (
            format!("SELECT * FROM {a} UNION ALL SELECT * FROM {b}"),
            2,
            2,
        ),
        // Two versions of one table.
        (
            format!("SELECT * FROM {a} UNION ALL SELECT * FROM {a_ref}"),
            2,
            1,
        ),
    ] {
        OPENED.store(0, Ordering::Relaxed);
        READ.store(0, Ordering::Relaxed);
        let mut lf = ctx.execute(&query).unwrap();
        lf.collect_schema().unwrap();
        let counts = (OPENED.load(Ordering::Relaxed), READ.load(Ordering::Relaxed));
        assert_eq!(counts, (opened, read), "{query}");
    }

    #[cfg(feature = "parquet")]
    {
        // The `k=7` is not a column.
        let path = "s3://b/k=7/t";
        let table = format!("read_iceberg('{path}')");
        let mut collect = |sql: String| ctx.execute(&sql).and_then(|lf| lf.collect()).unwrap();
        let rows = df!(path => [2i64, 3]).unwrap();
        assert_eq!(
            collect(format!(r#"SELECT * FROM {table} WHERE "{path}" > 1"#)),
            rows
        );
        let count = collect(format!("SELECT count(*) AS n FROM {table}"));
        assert_eq!(
            count.column("n").unwrap().get(0).unwrap().extract(),
            Some(3)
        );
    }

    let ctx = &mut SQLContext::new().with_file_reads(false);
    let error = scan(ctx, "'a'").unwrap_err();
    assert!(error.contains("reading files is disabled"), "{error}");
}
