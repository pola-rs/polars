use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use polars_delta::delta::PLUGIN_V2;
use polars_io_ext_ffi::delta_v2::{self, Request};
use polars_io_ext_ffi::registry;
use polars_io_ext_host::delta;

fn install_plugin() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        assert!(registry::set_locator(Box::new(|package, id| {
            assert_eq!(package, "polars_delta");
            assert_eq!(id, delta_v2::ID);
            Ok((&raw const PLUGIN_V2).cast())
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
    let metadata = metadata("test", field, "", "");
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

fn metadata(id: &str, fields: &str, partitions: &str, configuration: &str) -> String {
    let schema = format!(r#"{{"type":"struct","fields":[{fields}]}}"#);
    format!(
        r#"{{"metaData":{{"id":"{id}","format":{{"provider":"parquet","options":{{}}}},"schemaString":{schema:?},"partitionColumns":[{partitions}],"configuration":{{{configuration}}},"createdTime":0}}}}"#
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

    let (binary_dir, request) = table(
        r#"{"name":"data","type":"binary","nullable":true,"metadata":{}}"#,
        r#"{"add":{"path":"counted.parquet","partitionValues":{},"size":5,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":3,\"nullCount\":{\"data\":1}}"}}
"#,
    );
    fs::write(
        binary_dir.path().join("_delta_log/00000000000000000002.json"),
        r#"{"add":{"path":"unknown.parquet","partitionValues":{},"size":7,"modificationTime":0,"dataChange":true}}"#,
    )
    .unwrap();
    let binary = delta::open(&request, None)
        .unwrap()
        .plan(Some(vec!["data".into()]))
        .unwrap();
    assert_eq!(binary.files.column("path").unwrap().n_chunks(), 2);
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

const X: &str = r#"{"name":"x","type":"long","nullable":true,"metadata":{}}"#;
const Y: &str = r#"{"name":"y","type":"long","nullable":true,"metadata":{}}"#;

#[test]
fn open_returns_the_schema_before_file_planning() {
    install_plugin();
    let (_dir, request) = table(
        X,
        r#"{"add":{"path":"file:///invalid.parquet","partitionValues":{},"size":1,"modificationTime":0,"dataChange":true}}"#,
    );
    let opened = delta::open(&request, None).unwrap();
    assert_eq!(opened.header().version, 1);
    assert!(opened.schema().contains("x"));
    assert!(matches!(
        opened.plan(None),
        Err(delta::PlanError::MalformedTable(message)) if message.contains("invalid relative add path")
    ));
}

#[test]
fn open_pins_a_version_across_appends_and_fails_after_cleanup_or_replacement() {
    install_plugin();
    let (dir, request) = table(
        X,
        r#"{"add":{"path":"old.parquet","partitionValues":{},"size":1,"modificationTime":0,"dataChange":true}}"#,
    );
    let log = dir.path().join("_delta_log");
    let opened = delta::open(&request, None).unwrap();
    assert_eq!(opened.header().version, 1);
    let v2 = metadata("test", &format!("{X},{Y}"), "", "");
    let add = r#"{"add":{"path":"new.parquet","partitionValues":{},"size":1,"modificationTime":0,"dataChange":true}}"#;
    fs::write(
        log.join("00000000000000000002.json"),
        format!("{v2}\n{add}"),
    )
    .unwrap();

    let latest = delta::plan(&request, None).unwrap();
    assert_eq!(latest.header.version, 2);
    assert!(latest.schema.contains("y"));
    assert_eq!(latest.files.height(), 2);

    let pinned = opened.plan(None).unwrap();
    assert_eq!(&pinned.header, opened.header());
    assert_eq!(&pinned.schema, opened.schema());
    assert!(!pinned.schema.contains("y"));
    assert_eq!(pinned.files.height(), 1);
    let path = pinned
        .files
        .column("path")
        .unwrap()
        .str()
        .unwrap()
        .get(0)
        .unwrap();
    assert!(
        std::path::Path::new(path).ends_with("old.parquet"),
        "{path}"
    );

    let v0_path = log.join("00000000000000000000.json");
    let v0 = fs::read_to_string(&v0_path).unwrap();
    fs::write(&v0_path, "{").unwrap();
    assert!(matches!(
        opened.plan(None),
        Err(delta::PlanError::MalformedTable(_))
    ));

    fs::write(
        &v0_path,
        v0.replace(r#""id":"test""#, r#""id":"replacement""#),
    )
    .unwrap();
    assert!(matches!(
        opened.plan(None),
        Err(delta::PlanError::SnapshotUnavailable(message)) if message.contains("table ID changed")
    ));

    fs::remove_file(v0_path).unwrap();
    assert!(matches!(
        opened.plan(None),
        Err(delta::PlanError::SnapshotUnavailable(message))
            if message.contains("version 1 has no complete history")
    ));

    fs::remove_file(log.join("00000000000000000001.json")).unwrap();
    // A malformed latest commit would fail if replay tried to resolve a newer snapshot.
    fs::write(log.join("00000000000000000002.json"), "{").unwrap();
    assert!(matches!(
        opened.plan(None),
        Err(delta::PlanError::SnapshotUnavailable(message))
            if message.contains("version 1 is no longer available")
    ));

    fs::remove_dir_all(dir.path()).unwrap();
    assert!(matches!(
        opened.plan(None),
        Err(delta::PlanError::SnapshotUnavailable(message))
            if message.contains("version 1 is no longer available")
    ));
}

#[test]
fn selects_only_exact_indexed_nonpartition_statistics_in_schema_order() {
    install_plugin();
    const OUTER: &str = r#"{"name":"outer","type":{"type":"struct","fields":[{"name":"leaf","type":"long","nullable":true,"metadata":{}}]},"nullable":true,"metadata":{}}"#;
    const PART: &str = r#"{"name":"part","type":"string","nullable":true,"metadata":{}}"#;
    const UNINDEXED: &str = r#"{"name":"unindexed","type":"long","nullable":true,"metadata":{}}"#;
    let add = r#"{"add":{"path":"data.parquet","partitionValues":{"part":"p"},"size":1,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":3,\"minValues\":{\"x\":1,\"outer\":{\"leaf\":2}},\"maxValues\":{\"x\":3,\"outer\":{\"leaf\":4}},\"nullCount\":{\"x\":0,\"outer\":{\"leaf\":1}}}"}}"#;
    let (dir, request) = table(X, add);
    let path = dir.path().join("_delta_log/00000000000000000000.json");
    let protocol = fs::read_to_string(&path).unwrap();
    let protocol = protocol.lines().next().unwrap();
    let meta = metadata(
        "test",
        &format!("{X},{OUTER},{Y},{PART},{UNINDEXED}"),
        r#""part""#,
        r#""delta.dataSkippingNumIndexedCols":"3""#,
    );
    fs::write(path, format!("{protocol}\n{meta}")).unwrap();

    let opened = delta::open(&request, None).unwrap();
    let plan = |names: &[&str]| {
        opened
            .plan(Some(names.iter().map(|name| (*name).to_owned()).collect()))
            .unwrap()
    };
    let excluded = ["missing", "part", "outer.leaf", "unindexed"];
    let projected = plan(&["outer", "missing", "x", "x"]);
    for (name, expected) in [("min", 2), ("max", 4), ("null_count", 1)] {
        let stats = projected.files.column(name).unwrap().struct_().unwrap();
        let fields = stats
            .struct_fields()
            .iter_names()
            .map(|n| n.as_str())
            .collect::<Vec<_>>();
        assert_eq!(fields, ["x", "outer"]);
        let outer = stats.field_by_name("outer").unwrap();
        let leaf = outer.struct_().unwrap().field_by_name("leaf").unwrap();
        assert_eq!(leaf.i64().unwrap().get(0), Some(expected));
    }
    let omitted = plan(&excluded);
    for name in ["min", "max", "null_count"] {
        assert!(omitted.files.column(name).is_err());
    }
    assert!(omitted.files.column("partition").is_ok());
    assert_eq!(
        omitted
            .files
            .column("num_records")
            .unwrap()
            .i64()
            .unwrap()
            .get(0),
        Some(3)
    );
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
    let plan = delta::open(&request, None)
        .unwrap()
        .plan(Some(vec![]))
        .unwrap();
    for name in ["min", "max", "null_count"] {
        assert!(plan.files.column(name).is_err());
    }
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
