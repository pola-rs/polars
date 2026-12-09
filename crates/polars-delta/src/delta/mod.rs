//! Delta Lake scan planning over host storage, for the contract `polars.io_plugin.delta.v1`.
//!
//! [`plan`] is Kernel's (public API: `Snapshot`, `scan_metadata`) over an `object_store` adapter
//! whose calls go to the host's storage functions ([`store`]); nothing else in the plugin does IO.
//! Kernel runs its own executor, so the plugin needs no runtime of its own. The plugin applies no
//! protocol gate: the header carries the reader version and features for the host to check.
use std::sync::Arc;

use delta_kernel::arrow::datatypes::DataType;
use delta_kernel::arrow::ffi::FFI_ArrowSchema;
use delta_kernel::arrow::ffi_stream::FFI_ArrowArrayStream;
use delta_kernel::arrow::record_batch::RecordBatchIterator;
use polars_io_ext_ffi::common::{ArrowArrayStream, ArrowSchema, FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::{Output, Request, SnapshotHandle};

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

/// A snapshot handle is an `Arc<Table>` (Kernel's snapshot, its engine and the host storage).
fn handle_of(table: Arc<Table>) -> SnapshotHandle {
    SnapshotHandle(Arc::into_raw(table) as *const std::ffi::c_void)
}

pub fn plan(host: Host<'_>, request: &Request) -> PluginResult<Output> {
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
    use delta_kernel::arrow::datatypes::Schema;

    use super::*;
    use crate::delta::snapshot::tests::fixture;
    use crate::delta::test_host::TestHost;

    /// Drops the reference a returned handle holds.
    fn release(handle: SnapshotHandle) {
        // SAFETY: a handle from `plan` is released once.
        drop(unsafe { Arc::from_raw(handle.0 as *const Table) });
    }

    #[test]
    fn plan_header_and_schema() {
        let host = TestHost::new();
        let request = Request {
            table_uri: fixture("spark-delta-table"),
            ..Default::default()
        };
        let out = plan(host.host(), &request).unwrap();
        assert_eq!((out.header.version, out.header.min_reader_version), (1, 1));
        let s =
            Schema::try_from(&unsafe { out.schema.transmute_into::<FFI_ArrowSchema>() }).unwrap();
        assert_eq!(s.fields().len(), 3);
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
        let host = TestHost::new();
        let (_dir, uri) = table_with_commit_times([1_000_000, 2_000_000], false);
        let at = |ts: i64| {
            plan(
                host.host(),
                &Request {
                    table_uri: uri.clone(),
                    timestamp_ms: Some(ts),
                    ..Default::default()
                },
            )
        };
        for (ts, version) in [
            (1_000_000, 0),
            (1_999_999, 0),
            (2_000_000, 1),
            (9_000_000, 1),
        ] {
            let out = at(ts).unwrap();
            assert_eq!(out.header.version, version, "{ts}");
            release(out.snapshot);
        }
        // Before the first commit: left to the host's other route.
        assert_eq!(
            at(999_999).err().unwrap().kind(),
            FfiErrorKind::INVALID_OPERATION
        );
        // Both a version and a timestamp is a mistake of the host.
        let both = plan(
            host.host(),
            &Request {
                table_uri: uri.clone(),
                version: Some(0),
                timestamp_ms: Some(0),
                ..Default::default()
            },
        );
        assert_eq!(both.err().unwrap().kind(), FfiErrorKind::INVALID_ARGUMENT);
    }

    #[test]
    fn a_timestamp_on_a_table_with_in_commit_timestamps_is_refused() {
        let host = TestHost::new();
        let (_dir, uri) = table_with_commit_times([1_000_000, 2_000_000], true);
        let err = plan(
            host.host(),
            &Request {
                table_uri: uri,
                timestamp_ms: Some(2_000_000),
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert_eq!(err.kind(), FfiErrorKind::INVALID_OPERATION);
        assert!(err.message().contains("in-commit"), "{}", err.message());
    }

    #[test]
    fn error_kinds() {
        let host = TestHost::new();
        let kind = |request: Request| match plan(host.host(), &request) {
            Err(e) => e.kind(),
            Ok(_) => panic!("expected an error"),
        };
        assert_eq!(
            kind(Request {
                table_uri: fixture("spark-delta-table"),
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
