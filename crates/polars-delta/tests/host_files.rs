use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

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
        // Split the stream to exercise imports across batch boundaries.
        let batches = plan
            .batches
            .into_iter()
            .flat_map(|batch| (0..batch.num_rows()).map(move |i| Ok(batch.slice(i, 1))));
        let reader = RecordBatchIterator::new(batches, plan.file_schema);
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

fn install_plugin() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        assert!(registry::set_locator(Box::new(|package, id| {
            assert_eq!(package, "polars_delta");
            assert_eq!(id, delta_v1::ID);
            Ok((&raw const PLUGIN).cast())
        })));
    });
}

// Planning reads the transaction log only. The add actions need no Parquet payloads.
fn table(field: &str, adds: &str) -> (tempfile::TempDir, Request) {
    make_table(
        field,
        adds,
        r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#,
    )
}

fn make_table(field: &str, adds: &str, protocol: &str) -> (tempfile::TempDir, Request) {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("_delta_log");
    fs::create_dir(&log).unwrap();
    let schema = format!(r#"{{"type":"struct","fields":[{field}]}}"#);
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
    install_plugin();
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

fn deletion_vector_table(adds: &str) -> (tempfile::TempDir, Request) {
    make_table(
        r#"{"name":"x","type":"long","nullable":true,"metadata":{}}"#,
        adds,
        r#"{"protocol":{"minReaderVersion":3,"minWriterVersion":7,"readerFeatures":["deletionVectors"],"writerFeatures":["deletionVectors"]}}"#,
    )
}

// A stored vector deleting rows 1 and 4.
const FRAME: [u8; 44] = [
    0, 0, 0, 36, 0xd1, 0xd3, 0x39, 0x64, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3a, 0x30, 0, 0, 1,
    0, 0, 0, 0, 0, 1, 0, 16, 0, 0, 0, 1, 0, 4, 0, 0x27, 0x75, 0x01, 0x6e,
];
const UUID_Z85: &str = "NB9%!*R(^lZqAtR/0{C?";
const DV_FILE: &str = "deletion_vector_99d137a1-dbc5-4a7e-bec3-4419d6b88631.bin";
const KEEP_MASK: [bool; 6] = [true, false, true, true, false, true];

#[test]
fn reads_selected_deletion_vectors_from_a_file_plan() {
    install_plugin();
    let (dir, request) = deletion_vector_table("");

    // Pack vectors deleting rows 1 and 4, then rows 2 and 5.
    let mut second_frame = FRAME;
    second_frame[36..].copy_from_slice(&[2, 0, 5, 0, 0x2c, 0xdb, 0x9f, 0xc1]);
    let mut packed = [[1].as_slice(), &FRAME, &second_frame].concat();
    let relative = format!("percent%2520{UUID_Z85}");
    // The descriptor's UUID suffix is the last 20 bytes, before decoding the prefix.
    let path = dir.path().join("percent%20").join(DV_FILE);
    let absolute = url::Url::from_file_path(&path).unwrap();
    let localhost = format!("FILE://LOCALHOST{}", absolute.path());
    let single_slash = format!("FILE:{}", absolute.path());
    let triple_slash = format!("FiLe://{}", absolute.path());
    let outside_dir = tempfile::tempdir().unwrap();
    let outside = outside_dir.path().join("dv.bin");
    fs::write(&outside, &packed).unwrap();
    let outside = url::Url::from_file_path(outside).unwrap();
    let outside = format!("file://localhost{}", outside.path());
    let descriptor = |kind: &str, location: &str, offset: &str, size: i32, cardinality: i64| {
        format!(
            r#","deletionVector":{{"storageType":"{kind}","pathOrInlineDv":"{location}"{offset},"sizeInBytes":{size},"cardinality":{cardinality}}}"#
        )
    };
    let mut adds = String::new();
    let mut add = |path: &str, dv: &str, count: Option<i64>| {
        let stats = count
            .map(|count| format!(r#","stats":"{{\"numRecords\":{count}}}""#))
            .unwrap_or_default();
        adds.push_str(&format!(
            r#"{{"add":{{"path":"{path}.parquet","partitionValues":{{}},"size":5,"modificationTime":0,"dataChange":true{stats}{dv}}}}}"#
        ));
        adds.push('\n');
    };
    let relative_dv = descriptor("u", &relative, "", 36, 2);
    add("default", &relative_dv, Some(6));
    add("no_prefix", &descriptor("u", UUID_Z85, "", 36, 2), Some(8));
    add(
        "second",
        &descriptor("p", &localhost, r#","offset":45"#, 36, 2),
        Some(8),
    );
    add(
        "single_slash",
        &descriptor("p", &single_slash, "", 36, 2),
        Some(6),
    );
    add(
        "triple_slash",
        &descriptor("p", &triple_slash, "", 36, 2),
        Some(6),
    );
    add(
        "zero",
        &descriptor("p", absolute.as_str(), r#","offset":0"#, 36, 2),
        Some(6),
    );
    add("outside", &descriptor("p", &outside, "", 36, 2), Some(6));
    add("missing_count", &relative_dv, None);
    add("large", &relative_dv, Some((1 << 30) + 1));
    add("budget", &relative_dv, Some(1 << 30));
    add("past_end", &relative_dv, Some(4));
    add("plain", "", None);
    // An inline vector deleting rows 3, 4, 7, 11, 18 and 29.
    let inline = "^Bg9^0rr910000000000iXQKl0rr91000f55c8Xg0@@D72lkbi5=-{L";
    add("inline", &descriptor("i", inline, "", 44, 6), Some(32));
    add("empty", &descriptor("i", "", "", 0, 0), Some(3));

    fs::write(
        dir.path().join("_delta_log/00000000000000000001.json"),
        adds,
    )
    .unwrap();
    let plan = delta::plan(&request, None).unwrap();
    let reader = plan.deletion_vector_reader().clone();
    let files = plan.files.clone();
    drop(plan);
    let paths = files.column("path").unwrap().str().unwrap();
    let row = |name: &str| {
        let file = format!("{name}.parquet");
        (0..paths.len())
            .find(|&row| {
                paths
                    .get(row)
                    .and_then(|path| Path::new(path).file_name())
                    .is_some_and(|name| name == file.as_str())
            })
            .unwrap()
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let selected = files.select(["deletion_vector", "num_records"]).unwrap();
    let masks = |rows: &[usize]| {
        let mut batch = selected.slice(0..0);
        for &row in rows {
            batch.vstack_mut(&selected.slice(row..row + 1)).unwrap();
        }
        runtime.block_on(reader.masks(&batch))
    };
    assert!(masks(&[]).unwrap().is_empty());
    for missing in ["deletion_vector", "num_records"] {
        let batch = selected.drop(missing).unwrap();
        assert!(
            runtime
                .block_on(reader.masks(&batch))
                .unwrap_err()
                .to_string()
                .contains(missing)
        );
    }

    // Planning and selecting unrelated rows work even while the stored object is missing.
    let first = masks(&[row("plain"), row("inline"), row("empty")]).unwrap();
    assert!(first[0].is_none());
    assert_eq!(
        first[1]
            .as_ref()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(i, keep)| (!keep).then_some(i))
            .collect::<Vec<_>>(),
        [3, 4, 7, 11, 18, 29],
    );
    assert_eq!(first[1].as_ref().unwrap().len(), 32);
    assert!(first[2].as_ref().unwrap().iter().eq([true; 3]));

    let offset = selected
        .column("deletion_vector")
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name("offset")
        .unwrap();
    assert_eq!(offset.i32().unwrap().get(row("default")), Some(1));
    assert_eq!(offset.i32().unwrap().get(row("zero")), Some(0));

    fs::create_dir(path.parent().unwrap()).unwrap();
    fs::write(&path, &packed).unwrap();
    fs::write(
        dir.path().join(DV_FILE),
        [[1].as_slice(), &second_frame].concat(),
    )
    .unwrap();
    let masks_in_order = masks(&[
        row("second"),
        row("default"),
        row("no_prefix"),
        row("single_slash"),
        row("triple_slash"),
        row("second"),
    ])
    .unwrap();
    let second_mask = [true, true, false, true, true, false, true, true];
    for (mask, expected) in masks_in_order.iter().zip([
        second_mask.as_slice(),
        &KEEP_MASK,
        &second_mask,
        &KEEP_MASK,
        &KEEP_MASK,
        &second_mask,
    ]) {
        assert!(mask.as_ref().unwrap().iter().eq(expected.iter().copied()));
    }

    for (name, message) in [
        ("zero", "offset"),
        ("outside", "outside the Delta table root"),
        ("missing_count", "missing physical num_records"),
        ("large", "physical num_records"),
        ("past_end", "position outside"),
    ] {
        let error = masks(&[row(name)]).unwrap_err();
        assert!(error.to_string().contains(message), "{name}: {error}");
    }
    let error = masks(&[row("budget"), row("default")]).unwrap_err();
    assert!(error.to_string().contains("mask limit"), "{error}");

    let replacement = path.with_extension("new");
    let file = fs::File::create(&replacement).unwrap();
    packed[0] = 2;
    (&file).write_all(&packed).unwrap();
    let timestamp = path.metadata().unwrap().modified().unwrap();
    file.set_modified(timestamp - Duration::from_secs(60))
        .unwrap();
    drop(file);
    fs::remove_file(&path).unwrap();
    fs::rename(replacement, &path).unwrap();
    let error = masks(&[row("default")]).unwrap_err();
    assert!(error.to_string().contains("changed while"), "{error}");

    let fresh = delta::plan(&request, None).unwrap();
    let fresh_paths = fresh.files.column("path").unwrap().str().unwrap();
    let default = (0..fresh_paths.len())
        .find(|&row| {
            fresh_paths
                .get(row)
                .is_some_and(|path| Path::new(path).ends_with("default.parquet"))
        })
        .unwrap();
    let error = runtime
        .block_on(
            fresh
                .deletion_vector_reader()
                .masks(&fresh.files.slice(default..default + 1)),
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing or invalid file version"),
        "{error}"
    );
}

#[test]
fn reads_local_deletion_vector_from_blocking_thread() {
    install_plugin();
    let adds = format!(
        r#"{{"add":{{"path":"data.parquet","partitionValues":{{}},"size":5,"modificationTime":0,"dataChange":true,"stats":"{{\"numRecords\":6}}","deletionVector":{{"storageType":"u","pathOrInlineDv":"vectors{UUID_Z85}","sizeInBytes":36,"cardinality":2}}}}}}"#
    );
    let (dir, request) = deletion_vector_table(&adds);
    let vectors = dir.path().join("vectors");
    fs::create_dir(&vectors).unwrap();
    fs::write(vectors.join(DV_FILE), [[1].as_slice(), &FRAME].concat()).unwrap();
    let plan = delta::plan(&request, None).unwrap();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    let handle = runtime.handle().clone();
    let masks = runtime
        .block_on(async {
            tokio::task::spawn_blocking(move || {
                handle.block_on(async {
                    // Time out inside the caller to free the thread before runtime shutdown.
                    tokio::time::timeout(
                        Duration::from_secs(2),
                        plan.deletion_vector_reader().masks(&plan.files),
                    )
                    .await
                })
            })
            .await
            .unwrap()
        })
        .expect("local deletion vector read stalled on the only blocking thread")
        .unwrap();
    assert!(masks[0].as_ref().unwrap().iter().eq(KEEP_MASK));
}
