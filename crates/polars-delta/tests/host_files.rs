use std::fs;

use delta_kernel::arrow::datatypes::DataType;
use delta_kernel::arrow::ffi::FFI_ArrowSchema;
use delta_kernel::arrow::ffi_stream::FFI_ArrowArrayStream;
use delta_kernel::arrow::record_batch::RecordBatchIterator;
use polars_io_ext_ffi::common::{ArrowArrayStream, ArrowSchema, FfiError, FfiErrorKind, FfiResult};
use polars_io_ext_ffi::delta_v1::{self, FfiRequest, Host, Output, Plugin, Request};
use polars_io_ext_ffi::registry;
use polars_io_ext_host::delta;

unsafe extern "C" fn export_plan(
    host: *const Host,
    request: *const FfiRequest,
) -> FfiResult<Output> {
    let ffi_error = |message| FfiError::new(FfiErrorKind::OTHER, message);
    let export = || {
        // SAFETY: the host supplies valid pointers for the duration of the call.
        let request =
            Request::from_ffi(unsafe { &*request }).map_err(|e| ffi_error(e.to_string()))?;
        let plan = unsafe { polars_delta::delta::plan_files(&*host, &request)? };
        let schema = FFI_ArrowSchema::try_from(DataType::Struct(plan.schema.fields().clone()))
            .map_err(|e| ffi_error(e.to_string()))?;
        let reader = RecordBatchIterator::new(plan.batches.into_iter().map(Ok), plan.file_schema);
        let files = FFI_ArrowArrayStream::new(Box::new(reader));
        // SAFETY: both Arrow values use the contract's C layouts.
        Ok(Output {
            header: plan.header.into_ffi(),
            schema: unsafe { ArrowSchema::transmute_from(schema) },
            files: unsafe { ArrowArrayStream::transmute_from(files) },
        })
    };
    export().into()
}

static PLUGIN: Plugin = Plugin { plan: export_plan };

// Planning reads the transaction log only. The add actions need no Parquet payloads.
fn table(field: &str, adds: &str) -> (tempfile::TempDir, Request) {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("_delta_log");
    fs::create_dir(&log).unwrap();
    let schema = format!(r#"{{"type":"struct","fields":[{field}]}}"#);
    let protocol = r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#;
    let metadata = format!(
        r#"{{"metaData":{{"id":"test","format":{{"provider":"parquet","options":{{}}}},"schemaString":{schema:?},"partitionColumns":[],"configuration":{{}},"createdTime":0}}}}"#
    );
    fs::write(
        log.join("00000000000000000000.json"),
        format!("{protocol}\n{metadata}\n"),
    )
    .unwrap();
    fs::write(log.join("00000000000000000001.json"), adds).unwrap();
    let table_uri = url::Url::from_directory_path(dir.path().canonicalize().unwrap())
        .unwrap()
        .into();
    (
        dir,
        Request {
            table_uri,
            ..Default::default()
        },
    )
}

#[test]
fn imports_file_plans_through_the_host() {
    assert!(registry::set_locator(Box::new(|package, id| {
        assert_eq!(package, "polars_delta");
        assert_eq!(id, delta_v1::ID);
        Ok((&raw const PLUGIN).cast())
    })));
    let (_nested_dir, mut request) = table(
        r#"{"name":"outer","type":{"type":"struct","fields":[{"name":"x","type":"long","nullable":true,"metadata":{}}]},"nullable":true,"metadata":{}}"#,
        r#"{"add":{"path":"nested.parquet","partitionValues":{},"size":5,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":3,\"minValues\":{\"outer\":{\"x\":2}},\"maxValues\":{\"outer\":{\"x\":7}},\"nullCount\":{\"outer\":{\"x\":1}}}"}}
"#,
    );
    request.version = Some(0);
    let empty = delta::plan(&request, None).unwrap();
    assert_eq!(empty.header.version, 0);
    assert!(empty.schema.contains("outer"));
    assert_eq!(empty.files.height(), 0);

    request.version = None;
    let nested = delta::plan(&request, None).unwrap();
    assert_eq!(nested.header.version, 1);
    assert_eq!(nested.header.min_reader_version, 1);
    assert_eq!(nested.schema, empty.schema);
    assert_eq!(nested.files.schema(), empty.files.schema());
    assert_eq!(nested.files.height(), 1);
    assert_eq!(
        nested.files.column("size").unwrap().i64().unwrap().get(0),
        Some(5)
    );
    for (name, expected) in [("min", 2), ("max", 7), ("null_count", 1)] {
        let outer = nested
            .files
            .column(name)
            .unwrap()
            .struct_()
            .unwrap()
            .field_by_name("outer")
            .unwrap();
        let x = outer.struct_().unwrap().field_by_name("x").unwrap();
        assert_eq!(x.i64().unwrap().get(0), Some(expected), "{name}");
    }

    let (_binary_dir, request) = table(
        r#"{"name":"data","type":"binary","nullable":true,"metadata":{}}"#,
        r#"{"add":{"path":"counted.parquet","partitionValues":{},"size":5,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":3,\"nullCount\":{\"data\":1}}"}}
{"add":{"path":"unknown.parquet","partitionValues":{},"size":7,"modificationTime":0,"dataChange":true}}
"#,
    );
    let binary = delta::plan(&request, None).unwrap();
    assert_eq!(binary.files.height(), 2);
    for name in ["min", "max"] {
        let bounds = binary.files.column(name).unwrap().struct_().unwrap();
        assert!(bounds.struct_fields().is_empty(), "{name}");
    }
    let paths = binary.files.column("path").unwrap().str().unwrap();
    let records = binary.files.column("num_records").unwrap().i64().unwrap();
    let counts = binary
        .files
        .column("null_count")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name("data")
        .unwrap();
    let counts = counts.i64().unwrap();
    for (file, expected) in [
        ("counted.parquet", (Some(3), Some(1))),
        ("unknown.parquet", (None, None)),
    ] {
        let row = (0..binary.files.height())
            .find(|&row| paths.get(row).is_some_and(|path| path.ends_with(file)))
            .unwrap_or_else(|| panic!("missing {file}"));
        assert_eq!((records.get(row), counts.get(row)), expected, "{file}");
    }
}
