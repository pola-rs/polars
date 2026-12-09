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

pub fn plan(host: Host, request: &Request) -> PluginResult<Output> {
    let log = |msg: String| {
        if request.verbose {
            host.log(&msg)
        }
    };
    let t0 = std::time::Instant::now();
    let table = match request.snapshot {
        Some(handle) => {
            // SAFETY: a live handle from `plan` (the host keeps it until it releases it).
            let table = unsafe {
                Arc::increment_strong_count(handle.0 as *const Table);
                Arc::from_raw(handle.0 as *const Table)
            };
            let version = table.snapshot.version() as i64;
            if request.version.is_some_and(|v| v != version) {
                return Err(FfiError::new(
                    FfiErrorKind::INVALID_ARGUMENT,
                    format!(
                        "snapshot handle is at version {version}, the request names version {:?}",
                        request.version
                    ),
                ));
            }
            table
        },
        None => Arc::new(Table::open(
            host,
            &request.table_uri,
            request.version,
            &request.storage_options,
        )?),
    };
    let header = table.header();
    log(format!(
        "delta: snapshot at version {} {} in {:.1} ms ({})",
        header.version,
        if request.snapshot.is_some() {
            "reused"
        } else {
            "built"
        },
        t0.elapsed().as_secs_f64() * 1e3,
        if request.schema_only {
            "schema only"
        } else {
            "full"
        }
    ));

    let schema = table.arrow_schema()?;
    let ffi_schema = FFI_ArrowSchema::try_from(DataType::Struct(schema.fields().clone()))
        .map_err(|e| FfiError::new(FfiErrorKind::OTHER, e.to_string()))?;

    let files = if request.schema_only {
        // Released from the start: no file replay.
        ArrowArrayStream {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: std::ptr::null_mut(),
        }
    } else {
        let files = table.files(&request.stats_columns, &log)?;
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
        unsafe { ArrowArrayStream::transmute_from(stream) }
    };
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
    fn schema_only_plan() {
        let host = TestHost::new();
        let request = Request {
            table_uri: fixture("spark-delta-table"),
            schema_only: true,
            ..Default::default()
        };
        let out = plan(host.host(), &request).unwrap();
        assert_eq!((out.header.version, out.header.min_reader_version), (1, 1));
        // A schema-only request has no stream (released from the start).
        assert!(out.files.release.is_none());
        let s =
            Schema::try_from(&unsafe { out.schema.transmute_into::<FFI_ArrowSchema>() }).unwrap();
        assert_eq!(s.fields().len(), 3);
        release(out.snapshot);
    }

    #[test]
    fn a_snapshot_handle_is_reused() {
        let host = TestHost::new();
        let mut request = Request {
            table_uri: fixture("spark-delta-table"),
            schema_only: true,
            ..Default::default()
        };
        let first = plan(host.host(), &request).unwrap();
        // Planning at the handle: same version, and no new snapshot is opened.
        request.snapshot = Some(first.snapshot);
        let again = plan(host.host(), &request).unwrap();
        assert_eq!(again.header.version, first.header.version);
        assert_eq!(again.snapshot, first.snapshot);
        // A version that is not the handle's is refused.
        request.version = Some(0);
        match plan(host.host(), &request) {
            Err(e) => assert_eq!(e.kind(), FfiErrorKind::INVALID_ARGUMENT),
            Ok(_) => panic!("expected an error"),
        }
        // The handle outlives the host call that made it; each reference is released once.
        release(again.snapshot);
        release(first.snapshot);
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
