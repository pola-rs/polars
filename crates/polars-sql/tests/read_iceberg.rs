use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_sql::keywords::all_functions;
use polars_sql::{SQLContext, set_read_iceberg};

fn scan(ctx: &mut SQLContext, args: &str) -> Result<String, String> {
    call(ctx, "read_iceberg", args)
}

/// Runs `SELECT * FROM <function>(<args>)`.
fn call(ctx: &mut SQLContext, function: &str, args: &str) -> Result<String, String> {
    let df = ctx
        .execute(&format!("SELECT * FROM {function}({args})"))
        .and_then(|lf| lf.collect())
        .map_err(|e| e.to_string())?;
    Ok(df["path"].str().unwrap().get(0).unwrap().to_string())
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

    // A "scan" that returns the path that it is given.
    let register = || set_read_iceberg(|path| Ok(df!["path" => [path]]?.lazy().logical_plan));
    assert!(register());
    assert!(!register());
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
    ] {
        assert_eq!(scan(ctx, arg), Ok(expected));
    }

    for (args, message) in [
        ("", "expects a file path"),
        ("1", "expects the path of a table metadata file"),
        ("['a', 'b']", "expects the path of a table metadata file"),
        ("'a', 'b'", "takes one argument (found: 'b')"),
        (
            "'a', storage_options => 'b'",
            "'storage_options' is not supported in SQL: cloud credentials are read from",
        ),
        ("'a', b => 1", "unknown `read_iceberg` option 'b'"),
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

    let ctx = &mut SQLContext::new().with_file_reads(false);
    let error = scan(ctx, "'a'").unwrap_err();
    assert!(error.contains("reading files is disabled"), "{error}");
}
