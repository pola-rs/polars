use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use delta_kernel::arrow::compute::concat_batches;
use delta_kernel::parquet::arrow::ArrowWriter;
use delta_kernel::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use polars_io_ext_ffi::common::{FfiBuf, FfiFuture, FfiResult, FfiStr, FutureExt};
use polars_io_ext_ffi::delta_v2::{PlanRequest, Request, StorageHandle};
use polars_io_ext_host::delta::{DeltaStorage, HostCtx};

use super::*;
use crate::delta::test_host::{TestHost, storage_get};
use crate::delta::{plan_files, snapshot};

const PROTOCOL: &str = r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#;
const DV_PROTOCOL: &str = r#"{"protocol":{"minReaderVersion":3,"minWriterVersion":7,"readerFeatures":["deletionVectors"],"writerFeatures":["deletionVectors"]}}"#;

fn request(root: &Path) -> Request {
    Request {
        table_uri: Url::from_directory_path(root).unwrap().into(),
        ..Default::default()
    }
}

fn commit(root: &Path, version: u64, text: &str) {
    let log = root.join("_delta_log");
    fs::create_dir_all(&log).unwrap();
    fs::write(log.join(format!("{version:020}.json")), text).unwrap();
}

fn field(name: &str, dtype: &str) -> String {
    format!(r#"{{\"name\":\"{name}\",\"type\":{dtype},\"nullable\":true,\"metadata\":{{}}}}"#)
}

fn metadata(fields: &str, partitions: &str, configuration: &str) -> String {
    format!(
        r#"{{"metaData":{{"id":"test","format":{{"provider":"parquet","options":{{}}}},"schemaString":"{{\"type\":\"struct\",\"fields\":[{fields}]}}","partitionColumns":[{partitions}],"configuration":{{{configuration}}}}}}}"#
    )
}

fn local_host(request: &Request) -> HostCtx {
    HostCtx::new(Arc::new(
        DeltaStorage::new(&request.table_uri, None).unwrap(),
    ))
}

fn plan(request: &Request) -> FilePlan {
    unsafe { plan_files(&local_host(request).host(), request, None) }.unwrap()
}

fn all_files(plan: &FilePlan) -> RecordBatch {
    concat_batches(&plan.file_schema, &plan.batches).unwrap()
}

fn child<'a, A: 'static>(batch: &'a RecordBatch, column: &str, field: &str) -> &'a A {
    batch
        .column_by_name(column)
        .unwrap()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap()
        .column_by_name(field)
        .unwrap()
        .as_any()
        .downcast_ref::<A>()
        .unwrap()
}

#[test]
fn file_paths_decode_once_without_reparsing_cloud_keys() {
    let root = Url::parse("s3://bucket/root%2520/").unwrap();
    assert_eq!(
        file_path(&root, "sub/a%23b%3Fc%20d%2520.parquet").unwrap(),
        "s3://bucket/root%20/sub/a#b?c d%20.parquet",
    );
    assert_eq!(
        file_path(&root, "file%3A/tmp/table/real.parquet").unwrap(),
        "s3://bucket/root%20/file:/tmp/table/real.parquet",
    );
    for invalid in [
        "../x",
        "a/%2e%2e/x",
        "%2Fx",
        "x%2f",
        "s3://other/x",
        "file:/tmp/table/real.parquet",
    ] {
        assert!(file_path(&root, invalid).is_err(), "{invalid}");
    }
}

#[test]
fn checkpoint_replay_stays_at_the_opened_version_after_append() {
    let dir = tempfile::tempdir().unwrap();
    let canonical_root = dir.path().canonicalize().unwrap();
    let root = canonical_root.as_path();
    let log = root.join("_delta_log");
    fs::create_dir(&log).unwrap();
    fs::write(
        log.join("_last_checkpoint"),
        include_bytes!("../../../tests/fixtures/checkpoint/_last_checkpoint"),
    )
    .unwrap();
    fs::write(
        log.join("00000000000000000003.checkpoint.parquet"),
        include_bytes!(
            "../../../tests/fixtures/checkpoint/00000000000000000003.checkpoint.parquet"
        ),
    )
    .unwrap();

    let request = request(root);
    let host = local_host(&request);
    let vtable = host.host();
    let opened = snapshot::open(
        unsafe { crate::delta::Host::from_raw(&vtable) }.unwrap(),
        &request,
    )
    .unwrap();
    let header = snapshot::header(&opened.snapshot).unwrap();
    assert_eq!(header.version, 3);
    commit(
        root,
        4,
        r#"{"add":{"path":"part=y/new%23file.parquet","partitionValues":{"part":"y"},"size":512,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":2,\"minValues\":{\"payload\":7},\"maxValues\":{\"payload\":9},\"nullCount\":{\"payload\":0}}"}}"#,
    );

    // Round-trip through the URL as file_path does to match Windows path prefixes.
    let path_prefix = Url::parse(&request.table_uri)
        .unwrap()
        .to_file_path()
        .unwrap();
    let rows = |batch: &RecordBatch| {
        let paths = batch
            .column_by_name("path")
            .unwrap()
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let num_records = batch
            .column_by_name("num_records")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let part = child::<StringArray>(batch, "partition", "part");
        let min = child::<Int64Array>(batch, "min", "payload");
        let max = child::<Int64Array>(batch, "max", "payload");
        (0..batch.num_rows())
            .map(|i| {
                let path = Path::new(paths.value(i))
                    .strip_prefix(&path_prefix)
                    .unwrap();
                (
                    path.to_owned(),
                    (
                        part.value(i).to_owned(),
                        min.value(i),
                        max.value(i),
                        num_records.is_valid(i).then(|| num_records.value(i)),
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let (schema, batches) = opened.files(&header, None, &|_| {}).unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
    let mut expected: BTreeMap<PathBuf, _> = BTreeMap::from([
        (
            "part=x/part-00000-82007eca-857c-4ddf-a0bd-a5e9c664c537-c000.snappy.parquet".into(),
            ("x".to_owned(), 1, 1, Some(1)),
        ),
        (
            "part=x/part-00000-3c27a488-74f7-44ea-8dd1-acb01c6c9f2b-c000.snappy.parquet".into(),
            ("x".to_owned(), 1, 1, Some(1)),
        ),
        (
            "part=x/part-00000-6c852767-49d4-4151-95ce-0031402e2276-c000.snappy.parquet".into(),
            ("x".to_owned(), 1, 1, Some(1)),
        ),
        (
            "part=x/part-00000-20ea6928-f7af-4732-90fb-9c3bb8bba75b-c000.snappy.parquet".into(),
            ("x".to_owned(), 1, 1, Some(1)),
        ),
    ]);
    assert_eq!(rows(&concat_batches(&schema, &batches).unwrap()), expected);
    let latest = plan(&request);
    assert_eq!(latest.header.version, 4);
    let batch = all_files(&latest);
    assert_eq!(batch.num_rows(), 5);
    expected.insert(
        "part=y/new#file.parquet".into(),
        ("y".to_owned(), 7, 9, Some(2)),
    );
    assert_eq!(rows(&batch), expected);

    let old = Request {
        version: Some(0),
        ..request
    };
    let error = unsafe { plan_files(&vtable, &old, None) }.unwrap_err();
    assert_eq!(error.kind(), FfiErrorKind::INVALID_INPUT);
}

#[test]
fn empty_statistics_selection_preserves_checkpoint_row_counts() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("_delta_log");
    fs::create_dir(&log).unwrap();
    let checkpoint = include_bytes!(
        "../../../tests/fixtures/checkpoint/00000000000000000003.checkpoint.parquet"
    );
    let batch = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from_static(checkpoint))
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let index = batch.schema().index_of("add").unwrap();
    let add = batch
        .column(index)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    let counts = StructArray::new(
        vec![Field::new("numRecords", DataType::Int64, true)].into(),
        vec![Arc::new(Int64Array::from_value(1, add.len()))],
        None,
    );
    // Remove the JSON stats so the count can come only from stats_parsed.
    let (mut fields, mut columns): (Vec<_>, Vec<ArrayRef>) = add
        .fields()
        .iter()
        .zip(add.columns())
        .filter(|(field, _)| !matches!(field.name().as_str(), "stats" | "stats_parsed"))
        .map(|(field, column)| (field.clone(), column.clone()))
        .unzip();
    fields.push(Arc::new(Field::new(
        "stats_parsed",
        counts.data_type().clone(),
        true,
    )));
    columns.push(Arc::new(counts));
    let add = StructArray::new(fields.into(), columns, add.nulls().cloned());
    let mut fields = batch.schema().fields().to_vec();
    fields[index] = Arc::new(
        fields[index]
            .as_ref()
            .clone()
            .with_data_type(add.data_type().clone()),
    );
    let mut columns = batch.columns().to_vec();
    columns[index] = Arc::new(add);
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let path = log.join("00000000000000000003.checkpoint.parquet");
    let mut writer =
        ArrowWriter::try_new(fs::File::create(path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let request = request(dir.path());
    for selection in [None, Some(&[][..])] {
        let plan =
            unsafe { plan_files(&local_host(&request).host(), &request, selection) }.unwrap();
        assert_eq!(plan.header.version, 3);
        let batch = all_files(&plan);
        let counts = batch.column_by_name("num_records").unwrap();
        assert_eq!(
            counts.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(vec![1; 4])
        );
        if selection.is_some() {
            for name in ["min", "max", "null_count"] {
                assert!(batch.column_by_name(name).is_none());
            }
        }
    }
}

#[test]
fn statistics_selection_keeps_literal_names_and_only_indexed_leaves() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let long = |name| field(name, r#"\"long\""#);
    let (x, y) = (long("x"), long("y"));
    let nested = field(
        "values",
        &format!(r#"{{\"type\":\"struct\",\"fields\":[{x},{y}]}}"#),
    );
    let fields = [
        nested,
        long("values.x"),
        field("blob", r#"\"binary\""#),
        long("unindexed"),
    ]
    .join(",");
    let meta = metadata(
        &fields,
        "",
        r#""delta.dataSkippingStatsColumns":"values.x,`values.x`,blob""#,
    );
    let add = r#"{"add":{"path":"file.parquet","partitionValues":{},"size":1,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":2,\"minValues\":{\"values\":{\"x\":3,\"y\":4},\"values.x\":5,\"unindexed\":6},\"maxValues\":{\"values\":{\"x\":3,\"y\":4},\"values.x\":5,\"unindexed\":6},\"nullCount\":{\"values\":{\"x\":0,\"y\":0},\"values.x\":0,\"blob\":1,\"unindexed\":0}}"}}"#;
    commit(root, 0, &format!("{PROTOCOL}\n{meta}\n{add}"));
    let request = request(root);
    let selected = |names: &[&str]| {
        let names: Vec<_> = names.iter().map(|name| name.to_string()).collect();
        let plan =
            unsafe { plan_files(&local_host(&request).host(), &request, Some(&names)) }.unwrap();
        all_files(&plan)
    };
    let batch = selected(&["unknown", "unindexed", "values.x", "values.x"]);
    let min = batch
        .column_by_name("min")
        .unwrap()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(min.num_columns(), 1);
    assert_eq!(child::<Int64Array>(&batch, "min", "values.x").value(0), 5);

    let batch = selected(&["values"]);
    let min = child::<StructArray>(&batch, "min", "values");
    assert_eq!(min.num_columns(), 1);
    let x = min
        .column_by_name("x")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(x.value(0), 3);

    let batch = selected(&["blob"]);
    let min = batch
        .column_by_name("min")
        .unwrap()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(min.num_columns(), 0);
    assert!(min.is_valid(0));
    assert_eq!(
        child::<Int64Array>(&batch, "null_count", "blob").value(0),
        1
    );
}

#[test]
fn empty_and_sparse_file_tables_keep_nested_stat_types() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let long = field("x", r#"\"long\""#);
    let binary = field("blob", r#"\"binary\""#);
    let nested = field(
        "values",
        &format!(r#"{{\"type\":\"struct\",\"fields\":[{long},{binary}]}}"#),
    );
    let meta = metadata(&nested, "", "");
    commit(root, 0, &format!("{PROTOCOL}\n{meta}"));
    let request = request(root);
    let empty = plan(&request);
    assert!(empty.batches.is_empty());
    commit(
        root,
        1,
        concat!(
            r#"{"add":{"path":"known.parquet","partitionValues":{},"size":1,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":2,\"minValues\":{\"values\":{\"x\":3}},\"maxValues\":{\"values\":{\"x\":6}},\"nullCount\":{\"values\":{\"x\":0,\"blob\":1}}}"}}"#,
            "\n",
            r#"{"add":{"path":"unknown.parquet","partitionValues":{},"size":1,"modificationTime":0,"dataChange":true}}"#,
        ),
    );
    let latest = plan(&request);
    assert_eq!(latest.file_schema, empty.file_schema);
    let batch = all_files(&latest);
    assert_eq!(batch.num_rows(), 2);
    let paths = batch
        .column_by_name("path")
        .unwrap()
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let counts = batch
        .column_by_name("num_records")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let minimum = child::<StructArray>(&batch, "min", "values");
    let nulls = child::<StructArray>(&batch, "null_count", "values");
    assert_eq!(minimum.num_columns(), 1);
    assert_eq!(nulls.num_columns(), 2);
    let min_x = minimum
        .column_by_name("x")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let null_blob = nulls
        .column_by_name("blob")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    for (i, path) in paths.iter().enumerate() {
        let known = Path::new(path.unwrap()).file_name().unwrap() == "known.parquet";
        if known {
            assert_eq!(
                (counts.value(i), min_x.value(i), null_blob.value(i)),
                (2, 3, 1)
            );
        } else {
            assert!(counts.is_null(i));
            assert!(minimum.is_null(i) || min_x.is_null(i));
            assert!(nulls.is_null(i) || null_blob.is_null(i));
        }
    }
}

#[test]
fn deletion_vector_offsets_follow_log_and_feature() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let meta = metadata(&field("x", r#"\"long\""#), "", "");
    let add = |name, kind, path, offset| {
        format!(
            r#"{{"add":{{"path":"{name}.parquet","partitionValues":{{}},"size":1,"modificationTime":0,"dataChange":true,"deletionVector":{{"storageType":"{kind}","pathOrInlineDv":"{path}","sizeInBytes":12,"cardinality":1{offset}}}}}}}"#,
        )
    };
    let absolute = "s3://bucket/table/dv%2520.bin";
    let relative = "00000000000000000000";
    let p = add("absolute", "p", absolute, "");
    let u = add("relative", "u", relative, r#","offset":0"#);
    let inline = add("inline", "i", "00000", "");
    commit(
        root,
        0,
        &format!("{DV_PROTOCOL}\n{meta}\n{p}\n{u}\n{inline}"),
    );
    let request = request(root);
    let batch = all_files(&plan(&request));
    let kinds = child::<StringArray>(&batch, "deletion_vector", "storage_type");
    let locations = child::<StringArray>(&batch, "deletion_vector", "path_or_inline_dv");
    let offsets = child::<Int32Array>(&batch, "deletion_vector", "offset");
    let actual: BTreeMap<_, _> = (0..batch.num_rows())
        .map(|i| {
            (
                kinds.value(i),
                (
                    locations.value(i),
                    offsets.is_valid(i).then(|| offsets.value(i)),
                ),
            )
        })
        .collect();
    assert_eq!(
        actual,
        BTreeMap::from([
            ("p", (absolute, Some(1))),
            ("u", (relative, Some(0))),
            ("i", ("00000", None))
        ])
    );
    let counts = batch.column_by_name("num_records").unwrap();
    assert_eq!(counts.null_count(), 3);

    let malformed = add("inline", "i", "00000", r#","offset":0"#);
    commit(root, 0, &format!("{DV_PROTOCOL}\n{meta}\n{malformed}"));
    let host = local_host(&request);
    let error = unsafe { plan_files(&host.host(), &request, None) }.unwrap_err();
    assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
    assert!(error.message().contains("inline"));

    for vector in [p, add("unknown", "x", "unused", "")] {
        commit(root, 0, &format!("{PROTOCOL}\n{meta}\n{vector}"));
        let error = unsafe { plan_files(&host.host(), &request, None) }.unwrap_err();
        assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
        assert!(
            error
                .message()
                .contains("no deletionVectors reader feature")
        );
    }
}

#[test]
fn a_refusal_during_replay_survives_a_successful_read_on_the_same_storage() {
    static REFUSE_NEXT: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn refuse_once(
        handle: StorageHandle,
        url: FfiStr,
    ) -> FfiFuture<FfiResult<FfiBuf>> {
        if url.as_str().unwrap().ends_with(".json") && REFUSE_NEXT.swap(false, Ordering::Relaxed) {
            std::future::ready(FfiResult::Err(FfiError::new(
                FfiErrorKind::INVALID_ARGUMENT,
                "log replay read refused",
            )))
            .into_ffi()
        } else {
            unsafe { storage_get(handle, url) }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let meta = metadata(&field("x", r#"\"long\""#), "", "");
    commit(root, 0, &format!("{PROTOCOL}\n{meta}"));
    let host = TestHost::new();
    let vtable = polars_io_ext_ffi::delta_v2::Host {
        storage_get: refuse_once,
        ..host.vtable()
    };
    let request = request(root);
    let opened = snapshot::open(
        unsafe { crate::delta::Host::from_raw(&vtable) }.unwrap(),
        &request,
    )
    .unwrap();
    let header = snapshot::header(&opened.snapshot).unwrap();
    assert!(opened.storage.refusal().is_none());

    REFUSE_NEXT.store(true, Ordering::Relaxed);
    let error = opened.files(&header, None, &|_| {}).unwrap_err();
    assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
    assert!(error.message().contains("log replay read refused"));
    assert!(!REFUSE_NEXT.load(Ordering::Relaxed));

    // The callback has recovered and Kernel can now finish replay. The request's
    // recorded refusal still wins over the successful result.
    assert!(opened.replay_files(&header, None, &|_| {}).is_ok());
    let error = opened.files(&header, None, &|_| {}).unwrap_err();
    assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
    assert!(error.message().contains("log replay read refused"));
    REFUSE_NEXT.store(true, Ordering::Relaxed);
    let pin = PlanRequest {
        table_uri: request.table_uri,
        version: header.version,
        statistics_columns: None,
        verbose: false,
    };
    let error = pin
        .with_ffi(|request| unsafe { (crate::delta::PLUGIN_V2.plan)(&vtable, request) })
        .into_result()
        .err()
        .unwrap();
    assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
    assert!(error.message().contains("log replay read refused"));
}

#[test]
fn partition_order_and_null_count_only_statistics_match_the_schema() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let ts = field("ts", r#"\"timestamp\""#);
    let number = field("number", r#"\"integer\""#);
    let blob = field("blob", r#"\"binary\""#);
    let meta = metadata(&format!("{ts},{number},{blob}"), r#""number","ts""#, "");
    let add = r#"{"add":{"path":"file.parquet","partitionValues":{"ts":"1970-01-01 00:00:01","number":"007"},"size":1,"modificationTime":0,"dataChange":true,"stats":"{\"numRecords\":2,\"nullCount\":{\"blob\":1}}"}}"#;
    commit(root, 0, &format!("{PROTOCOL}\n{meta}\n{add}"));

    let plan = plan(&request(root));
    assert_eq!(plan.header.partition_columns, ["number", "ts"]);
    let batch = all_files(&plan);
    let partition = batch
        .column_by_name("partition")
        .unwrap()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(partition.fields()[0].name(), "number");
    assert_eq!(
        child::<Int32Array>(&batch, "partition", "number").value(0),
        7
    );
    assert_eq!(
        child::<TimestampMicrosecondArray>(&batch, "partition", "ts").value(0),
        1_000_000
    );
    for name in ["min", "max"] {
        let bounds = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(bounds.num_columns(), 0);
        assert_eq!(bounds.len(), 1);
    }
    assert_eq!(
        child::<Int64Array>(&batch, "null_count", "blob").value(0),
        1
    );
}
