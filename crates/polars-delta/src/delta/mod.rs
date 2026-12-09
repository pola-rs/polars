//! Delta Lake scan planning over host storage, for the contract `polars.io_plugin.delta.v1`.
//!
//! Polars calls [`PLUGIN_V1`]`.plan` once per table, from a blocking thread without the GIL, and
//! `dv_masks` for the deletion vectors of its scans. Planning is Kernel's (public API:
//! `Snapshot`, `scan_metadata`, DV decoding) over an `object_store` adapter whose calls go to the
//! host's storage functions ([`store`]); nothing else in the plugin does IO.
//! Kernel runs its own executor, so the plugin needs no runtime of its own. The plugin applies no
//! protocol gate: the header carries the reader version and features for the host to check.
use std::sync::Arc;

use delta_kernel::arrow::datatypes::DataType;
use delta_kernel::arrow::ffi::FFI_ArrowSchema;
use delta_kernel::arrow::ffi_stream::FFI_ArrowArrayStream;
use delta_kernel::arrow::record_batch::RecordBatchIterator;
use polars_io_ext_ffi::common::{
    ArrowArrayStream, ArrowSchema, FfiError, FfiErrorKind, FfiResult, FfiSlice,
};
use polars_io_ext_ffi::delta_v1::{
    self, DvDescriptor, FfiDvDescriptor, Output, Request, SnapshotHandle,
};

use crate::catch_panic;
use crate::delta::host::{Host, PluginResult};
use crate::delta::snapshot::Table;

#[allow(dead_code, reason = "the contract export calls it")]
mod dv;
mod error;
mod files;
mod host;
mod snapshot;
mod store;
#[cfg(test)]
mod test_host;

pub static PLUGIN_V1: delta_v1::Plugin = delta_v1::Plugin {
    plan: plan_v1,
    snapshot_release,
    dv_masks: dv_masks_v1,
};

/// A snapshot handle is an `Arc<Table>` (Kernel's snapshot, its engine and the host storage).
fn handle_of(table: Arc<Table>) -> SnapshotHandle {
    SnapshotHandle(Arc::into_raw(table) as *const std::ffi::c_void)
}

unsafe extern "C" fn snapshot_release(snapshot: SnapshotHandle) {
    // SAFETY: the host passes a handle from `plan` once; the call then owns its reference.
    drop(unsafe { Arc::from_raw(snapshot.0 as *const Table) });
}

unsafe extern "C" fn plan_v1(
    host: *const delta_v1::Host,
    request: *const delta_v1::FfiRequest,
) -> FfiResult<Output> {
    catch_panic(|| {
        if request.is_null() {
            return Err(FfiError::new(
                FfiErrorKind::INVALID_ARGUMENT,
                "null request",
            ));
        }
        let request = Request::from_ffi(unsafe { &*request })
            .map_err(|e| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, e.to_string()))?;
        let host = unsafe { Host::from_raw(host)? };
        plan(host, &request)
    })
    .into()
}

unsafe extern "C" fn dv_masks_v1(
    host: *const delta_v1::Host,
    snapshot: SnapshotHandle,
    descriptors: FfiSlice<FfiDvDescriptor>,
) -> FfiResult<ArrowArrayStream> {
    catch_panic(|| {
        let descriptors: Vec<DvDescriptor> = (descriptors.as_slice().iter())
            .map(DvDescriptor::from_ffi)
            .collect::<Result<_, _>>()
            .map_err(|e| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, e.to_string()))?;
        // The storage functions the snapshot reads through are the handle's own; `host` is only
        // checked.
        let _host = unsafe { Host::from_raw(host)? };
        // SAFETY: a live handle from `plan` (the host keeps it until it releases it).
        let table = unsafe {
            Arc::increment_strong_count(snapshot.0 as *const Table);
            Arc::from_raw(snapshot.0 as *const Table)
        };
        // `Host::log` is for requests that ask for verbose output; this one has no such flag.
        let masks = table.dv_masks(&descriptors, &|_| {})?;
        let schema = masks.schema();
        let reader = RecordBatchIterator::new([Ok(masks)], schema);
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        Ok(unsafe { ArrowArrayStream::transmute_from(stream) })
    })
    .into()
}

fn plan(host: Host, request: &Request) -> PluginResult<Output> {
    let log = |msg: String| {
        if request.verbose {
            host.log(&msg)
        }
    };
    let t0 = std::time::Instant::now();
    let table = Arc::new(Table::open_at(
        host,
        &request.table_uri,
        request.version,
        request.timestamp_ms,
        &request.storage_options,
    )?);
    let header = table.header();
    log(format!(
        "delta: snapshot at version {} built in {:.1} ms",
        header.version,
        t0.elapsed().as_secs_f64() * 1e3,
    ));

    let schema = table.arrow_schema()?;
    let ffi_schema = FFI_ArrowSchema::try_from(DataType::Struct(schema.fields().clone()))
        .map_err(|e| FfiError::new(FfiErrorKind::OTHER, e.to_string()))?;

    // One replay of the log, with the statistics of the table's indexed columns.
    let files = table.files(&log)?;
    log(format!(
        "delta: {} files in {} batches",
        files.batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        files.batches.len()
    ));
    let t_export = std::time::Instant::now();
    let reader =
        RecordBatchIterator::new(files.batches.into_iter().map(Ok), Arc::clone(&files.schema));
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    log(format!(
        "delta: arrow stream created in {:.2} ms (batches are exported when the host reads them)",
        t_export.elapsed().as_secs_f64() * 1e3
    ));
    let files = unsafe { ArrowArrayStream::transmute_from(stream) };
    Ok(Output {
        snapshot: handle_of(table),
        header: header.into_ffi(),
        schema: unsafe { ArrowSchema::transmute_from(ffi_schema) },
        files,
    })
}

#[cfg(test)]
mod tests {
    use delta_kernel::arrow::array::{
        Array, BooleanArray, LargeListArray, StringArray, StructArray,
    };
    use delta_kernel::arrow::ffi_stream::RecordBatchStreamReader;
    use delta_kernel::arrow::record_batch::RecordBatchReader;

    use super::*;
    use crate::delta::snapshot::tests::fixture;
    use crate::delta::test_host::TestHost;

    fn call(request: &Request) -> FfiResult<Output> {
        let host = TestHost::new();
        request.with_ffi(|r| unsafe { (PLUGIN_V1.plan)(host.raw(), r) })
    }

    fn released() -> ArrowArrayStream {
        ArrowArrayStream {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }

    fn open(request: &Request) -> Output {
        match call(request) {
            FfiResult::Ok(out) => out,
            FfiResult::Err(e) => panic!("{}", e.message()),
        }
    }

    fn release(handle: SnapshotHandle) {
        unsafe { (PLUGIN_V1.snapshot_release)(handle) };
    }

    fn batches(
        stream: ArrowArrayStream,
    ) -> (Vec<String>, Vec<delta_kernel::arrow::array::RecordBatch>) {
        let stream: FFI_ArrowArrayStream = unsafe { stream.transmute_into() };
        let reader = RecordBatchStreamReader::try_new(stream).unwrap();
        let names = reader
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        (names, reader.map(|b| b.unwrap()).collect())
    }

    #[test]
    fn plan_through_the_contract() {
        let request = Request {
            table_uri: fixture("deletion-vector"),
            ..Default::default()
        };
        let mut out = open(&request);
        assert_eq!((out.header.version, out.header.min_reader_version), (1, 3));
        let features = out.header.reader_features.into_option().unwrap();
        assert_eq!(
            features
                .as_slice()
                .iter()
                .map(|f| f.to_string_lossy())
                .collect::<Vec<_>>(),
            ["deletionVectors"]
        );
        let (names, files) = batches(std::mem::replace(&mut out.files, released()));
        assert_eq!(
            names,
            [
                "path",
                "size",
                "num_records",
                "min",
                "max",
                "null_count",
                "deletion_vector"
            ]
        );
        let rows: usize = files.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 1);
        release(out.snapshot);
    }

    #[test]
    fn masks_are_decoded_through_the_snapshot_handle() {
        let host = TestHost::new();
        let request = Request {
            table_uri: fixture("deletion-vector"),
            ..Default::default()
        };
        let FfiResult::Ok(mut out) =
            request.with_ffi(|r| unsafe { (PLUGIN_V1.plan)(host.raw(), r) })
        else {
            panic!()
        };
        let (_, files) = batches(std::mem::replace(&mut out.files, released()));
        let dv = files[0]
            .column_by_name("deletion_vector")
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let text = |n: &str| {
            let c = dv.column_by_name(n).unwrap();
            c.as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0)
                .to_string()
        };
        let descriptor = DvDescriptor {
            storage_type: text("storage_type"),
            path_or_inline_dv: text("path_or_inline_dv"),
            offset: None,
            size_in_bytes: 0,
            cardinality: 0,
            num_records: 6,
        };
        // The real offset and sizes are in the descriptor the table gives.
        let int = |n: &str| {
            let c = dv.column_by_name(n).unwrap();
            c.as_any()
                .downcast_ref::<delta_kernel::arrow::array::Int32Array>()
                .unwrap()
                .iter()
                .next()
                .unwrap()
        };
        let descriptor = DvDescriptor {
            offset: int("offset"),
            size_in_bytes: int("size_in_bytes").unwrap(),
            cardinality: 2,
            ..descriptor
        };
        let stream = DvDescriptor::with_ffi(&[descriptor], |d| unsafe {
            (PLUGIN_V1.dv_masks)(host.raw(), out.snapshot, d)
        });
        let FfiResult::Ok(stream) = stream else {
            panic!("dv_masks failed")
        };
        let (names, masks) = batches(stream);
        assert_eq!(names, ["selection_vector"]);
        let l = masks[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap();
        let mask: Vec<bool> = l
            .value(0)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(mask, [true, false, true, true, false, true]);
        release(out.snapshot);
    }

    /// A copy of the fixture whose commits have the modification times `times` (ms).
    fn table_with_commit_times(times: [u64; 2], ict: bool) -> (tempfile::TempDir, String) {
        let src =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/spark-delta-table");
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("t");
        std::fs::create_dir_all(root.join("_delta_log")).unwrap();
        for e in std::fs::read_dir(&src).unwrap().flatten() {
            if e.path().is_file() {
                std::fs::copy(e.path(), root.join(e.file_name())).unwrap();
            }
        }
        for (i, t) in times.iter().enumerate() {
            let name = format!("{i:020}.json");
            let mut text = std::fs::read_to_string(src.join("_delta_log").join(&name)).unwrap();
            if ict {
                text = text.replace(
                    r#""configuration":{}"#,
                    r#""configuration":{"delta.enableInCommitTimestamps":"true"}"#,
                );
            }
            let path = root.join("_delta_log").join(&name);
            std::fs::write(&path, text).unwrap();
            let file = std::fs::File::options().write(true).open(&path).unwrap();
            let time = std::time::UNIX_EPOCH + std::time::Duration::from_millis(*t);
            file.set_modified(time).unwrap();
        }
        let uri = url::Url::from_directory_path(root.canonicalize().unwrap()).unwrap();
        (dir, uri.into())
    }

    #[test]
    fn a_timestamp_resolves_to_the_latest_version_at_or_before_it() {
        let (_dir, uri) = table_with_commit_times([1_000_000, 2_000_000], false);
        let at = |ts: i64| {
            call(&Request {
                table_uri: uri.clone(),
                timestamp_ms: Some(ts),
                ..Default::default()
            })
        };
        for (ts, version) in [
            (1_000_000, 0),
            (1_999_999, 0),
            (2_000_000, 1),
            (9_000_000, 1),
        ] {
            let FfiResult::Ok(out) = at(ts) else {
                panic!("{ts}")
            };
            assert_eq!(out.header.version, version, "{ts}");
            release(out.snapshot);
        }
        // Before the first commit: left to the host's other route.
        let FfiResult::Err(e) = at(999_999) else {
            panic!()
        };
        assert_eq!(e.kind(), FfiErrorKind::INVALID_OPERATION);
        // Both a version and a timestamp is a mistake of the host.
        let FfiResult::Err(e) = call(&Request {
            table_uri: uri.clone(),
            version: Some(0),
            timestamp_ms: Some(0),
            ..Default::default()
        }) else {
            panic!()
        };
        assert_eq!(e.kind(), FfiErrorKind::INVALID_ARGUMENT);
    }

    #[test]
    fn a_timestamp_on_a_table_with_in_commit_timestamps_is_refused() {
        let (_dir, uri) = table_with_commit_times([1_000_000, 2_000_000], true);
        let FfiResult::Err(err) = call(&Request {
            table_uri: uri,
            timestamp_ms: Some(2_000_000),
            ..Default::default()
        }) else {
            panic!()
        };
        assert_eq!(err.kind(), FfiErrorKind::INVALID_OPERATION);
        assert!(err.message().contains("in-commit"), "{}", err.message());
    }

    #[test]
    fn error_kinds() {
        let kind = |request: Request| match call(&request) {
            FfiResult::Err(e) => e.kind(),
            FfiResult::Ok(_) => panic!("expected an error"),
        };
        let uri = fixture("deletion-vector");
        assert_eq!(
            kind(Request {
                table_uri: uri.clone(),
                version: Some(7),
                ..Default::default()
            }),
            FfiErrorKind::INVALID_INPUT
        );
        // A directory that does not exist, as a URL of the platform's own path form.
        let dir = tempfile::tempdir().unwrap();
        let missing_table: String = url::Url::from_directory_path(dir.path().join("table"))
            .unwrap()
            .into();
        assert_eq!(
            kind(Request {
                table_uri: missing_table,
                ..Default::default()
            }),
            FfiErrorKind::NOT_FOUND
        );
        assert_eq!(
            kind(Request {
                table_uri: "s3://bucket/x".into(),
                ..Default::default()
            }),
            FfiErrorKind::NOT_IMPLEMENTED
        );
    }
}
