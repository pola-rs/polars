//! Delta Lake snapshot planning over host storage, for `polars.io_plugin.delta.v2`.
use delta_kernel::arrow::datatypes::Schema;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use polars_io_ext_ffi::delta_v2::{self, OutputHeader, Request};

use self::error::from_kernel;
pub use self::export::PLUGIN_V2;
pub use self::files::FilePlan;
use self::host::{Host, PluginResult};

mod engine;
mod error;
mod export;
mod files;
mod host;
mod snapshot;
mod store;
#[cfg(test)]
mod test_host;

/// Resolve the requested snapshot and return its header and logical Arrow schema.
/// This does not build the scan's file list or read its data files.
///
/// # Safety
/// The host callbacks and their context must be valid for this call. Storage operations and
/// release must continue to work for any storage handle still retained by a background task
/// after this call returns, as required by `delta.v2`.
pub unsafe fn plan_schema(
    host: &delta_v2::Host,
    request: &Request,
) -> PluginResult<(OutputHeader, Schema)> {
    let host = unsafe { Host::from_raw(host)? };
    schema_at(host, request)
}

fn schema_at(host: Host<'_>, request: &Request) -> PluginResult<(OutputHeader, Schema)> {
    let opened = snapshot::open(host, request)?;
    snapshot_schema(&opened.snapshot)
}

/// Open the requested snapshot and replay its file metadata once.
///
/// # Safety
/// The host callbacks, context and storage handles must satisfy the requirements of
/// [`plan_schema`].
pub unsafe fn plan_files(
    host: &delta_v2::Host,
    request: &Request,
    statistics_columns: Option<&[String]>,
) -> PluginResult<FilePlan> {
    let host = unsafe { Host::from_raw(host)? };
    let opened = snapshot::open(host, request)?;
    files_at(host, opened, statistics_columns, request.verbose)
}

fn files_at(
    host: Host<'_>,
    opened: snapshot::OpenedSnapshot,
    statistics_columns: Option<&[String]>,
    verbose: bool,
) -> PluginResult<FilePlan> {
    let (header, schema) = snapshot_schema(&opened.snapshot)?;
    let (file_schema, batches) = opened.files(&header, statistics_columns, &|message| {
        if verbose {
            host.log(&message);
        }
    })?;
    Ok(FilePlan {
        header,
        schema,
        file_schema,
        batches,
    })
}

fn snapshot_schema(snapshot: &delta_kernel::Snapshot) -> PluginResult<(OutputHeader, Schema)> {
    let header = snapshot::header(snapshot)?;
    let schema = snapshot
        .schema()
        .as_ref()
        .try_into_arrow()
        .map_err(|error| from_kernel("cannot convert the schema to Arrow", error.into()))?;
    Ok((header, schema))
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, UNIX_EPOCH};

    use polars_io_ext_ffi::common::FfiErrorKind;
    use polars_io_ext_ffi::delta_v2::PlanRequest;
    use polars_io_ext_host::delta::{DeltaStorage, HostCtx};
    use url::Url;

    use super::*;
    use crate::delta::test_host::TestHost;

    fn write_commit(root: &Path, version: u64, text: &str) {
        let log = root.join("_delta_log");
        fs::create_dir_all(&log).unwrap();
        let path = log.join(format!("{version:020}.json"));
        fs::write(&path, text).unwrap();
        let mtime = UNIX_EPOCH + Duration::from_secs(1000 * (1 + version));
        File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
    }

    fn uri(root: &Path) -> String {
        // In requests the trailing slash is optional.
        Url::from_file_path(root).unwrap().into()
    }

    fn metadata(fields: &str, configuration: &str) -> String {
        format!(
            r#"{{"metaData":{{"id":"5fba94ed-9794-4965-ba6e-6ee3c0d22af9","format":{{"provider":"parquet","options":{{}}}},"schemaString":"{{\"type\":\"struct\",\"fields\":[{fields}]}}","partitionColumns":["part"],"configuration":{{{configuration}}}}}}}"#,
        )
    }

    const PART: &str =
        r#"{\"name\":\"part\",\"type\":\"string\",\"nullable\":true,\"metadata\":{}}"#;
    const PAYLOAD: &str =
        r#"{\"name\":\"payload\",\"type\":\"long\",\"nullable\":true,\"metadata\":{}}"#;
    const PROTOCOL: &str = r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#;

    fn write_table(root: &Path, configuration: &str) {
        // Deliberately leave out the data file: resolving a schema only needs the log.
        let v0 = metadata(PART, configuration);
        let add = r#"{"add":{"path":"absent.parquet","partitionValues":{"part":"x"},"size":1,"modificationTime":0,"dataChange":true}}"#;
        write_commit(root, 0, &format!("{PROTOCOL}\n{v0}\n{add}\n"));
        let v1 = metadata(&format!("{PART},{PAYLOAD}"), configuration);
        write_commit(root, 1, &format!("{v1}\n"));
    }

    fn local_host(table_uri: &str) -> HostCtx {
        HostCtx::new(Arc::new(DeltaStorage::new(table_uri, None).unwrap()))
    }

    fn resolve(
        root: &Path,
        version: Option<i64>,
        timestamp_ms: Option<i64>,
    ) -> PluginResult<(OutputHeader, Schema)> {
        let table_uri = uri(root);
        let host = local_host(&table_uri);
        unsafe {
            plan_schema(
                &host.host(),
                &Request {
                    table_uri,
                    version,
                    timestamp_ms,
                    verbose: true,
                },
            )
        }
    }

    #[test]
    fn future_versions_use_bounded_listings() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_table(root, "");
        const LIMIT: usize = 8;
        for version in [10_000_000, i64::MAX] {
            let host = TestHost::with_listing_limit(LIMIT);
            let error = schema_at(
                host.host(),
                &Request {
                    table_uri: uri(root),
                    version: Some(version),
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert!(
                host.listings() <= LIMIT,
                "version {version}: {}",
                host.listings()
            );
            assert_eq!(error.kind(), FfiErrorKind::INVALID_INPUT, "{error:?}");
        }
    }

    #[test]
    fn a_historical_pin_survives_an_unsupported_latest_protocol() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_table(root, "");
        write_commit(
            root,
            2,
            r#"{"protocol":{"minReaderVersion":3,"minWriterVersion":7,"readerFeatures":["futureFeature"],"writerFeatures":["futureFeature"]}}"#,
        );
        assert_eq!(resolve(root, Some(1), None).unwrap().0.version, 1);
        assert_eq!(
            resolve(root, None, None).unwrap_err().kind(),
            FfiErrorKind::NOT_IMPLEMENTED,
        );
    }

    #[test]
    fn surviving_pins_stop_at_an_empty_history_window() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let log = root.join("_delta_log");
        let checkpoint = include_bytes!(
            "../../tests/fixtures/checkpoint/00000000000000000003.checkpoint.parquet"
        );

        // The commits are contiguous around the later checkpoint, so timestamp lookup can still
        // select the first one. Rename after writing to give them small, distinct timestamps.
        const PIN: i64 = 4_989_960;
        for (version, contents) in [
            (
                1,
                include_str!("../../tests/fixtures/checkpoint/00000000000000000002.jsonl"),
            ),
            (
                2,
                include_str!("../../tests/fixtures/checkpoint/00000000000000000003.jsonl"),
            ),
            (
                3,
                include_str!("../../tests/fixtures/checkpoint/00000000000000000004.jsonl"),
            ),
        ] {
            write_commit(root, version, contents);
            let new_version = PIN - 1 + version as i64;
            fs::rename(
                log.join(format!("{version:020}.json")),
                log.join(format!("{new_version:020}.json")),
            )
            .unwrap();
        }
        fs::write(
            log.join(format!("{:020}.checkpoint.parquet", PIN + 1)),
            checkpoint,
        )
        .unwrap();

        // A checkpoint-only replay base before the gap still makes it an interior gap.
        let older_checkpoint = log.join("00000000000000000003.checkpoint.parquet");
        fs::write(&older_checkpoint, checkpoint).unwrap();
        for kind in [FfiErrorKind::NOT_FOUND, FfiErrorKind::INVALID_INPUT] {
            for (version, timestamp_ms) in [(Some(PIN), None), (None, Some(2_000_000))] {
                const LIMIT: usize = 8;
                let host = TestHost::with_listing_limit(LIMIT);
                let error = schema_at(
                    host.host(),
                    &Request {
                        table_uri: uri(root),
                        version,
                        timestamp_ms,
                        ..Default::default()
                    },
                )
                .unwrap_err();
                assert_eq!(error.kind(), kind, "{error:?}");
                assert!(host.listings() <= LIMIT, "listings: {}", host.listings());
            }
            // A zero-byte checkpoint cannot provide a replay base.
            fs::write(&older_checkpoint, "").unwrap();
        }
    }

    #[test]
    fn a_historical_pin_can_span_several_listing_windows() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let log = root.join("_delta_log");
        fs::create_dir(&log).unwrap();
        // No checkpoint hint, and no JSON commit at the checkpoint version.
        fs::write(
            log.join("00000000000000000003.checkpoint.parquet"),
            include_bytes!(
                "../../tests/fixtures/checkpoint/00000000000000000003.checkpoint.parquet"
            ),
        )
        .unwrap();
        const PIN: u64 = 2004;
        for version in 4..=PIN {
            write_commit(root, version, r#"{"commitInfo":{"operation":"WRITE"}}"#);
        }
        write_commit(
            root,
            PIN + 1,
            r#"{"protocol":{"minReaderVersion":3,"minWriterVersion":7,"readerFeatures":["futureFeature"],"writerFeatures":["futureFeature"]}}"#,
        );
        let host = TestHost::with_listing_limit(4);
        let (header, _) = schema_at(
            host.host(),
            &Request {
                table_uri: uri(root),
                version: Some(PIN as i64),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(header.version, PIN as i64);
        assert_eq!(host.listings(), 4);
    }

    #[test]
    fn column_mapping_must_be_visible_in_the_reader_protocol() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mapped_part = r#"{\"name\":\"part\",\"type\":\"string\",\"nullable\":true,\"metadata\":{\"delta.columnMapping.id\":1,\"delta.columnMapping.physicalName\":\"col-1\"}}"#;
        let mapped = metadata(
            mapped_part,
            r#""delta.columnMapping.mode":"name","delta.columnMapping.maxColumnId":"1""#,
        );
        let implicit_v2 = r#"{"protocol":{"minReaderVersion":2,"minWriterVersion":5}}"#;
        let protocol_v3 = |reader_features| {
            format!(
                r#"{{"protocol":{{"minReaderVersion":3,"minWriterVersion":7,"readerFeatures":[{reader_features}],"writerFeatures":["columnMapping"]}}}}"#
            )
        };

        write_commit(root, 0, &format!("{implicit_v2}\n{mapped}\n"));
        let header = resolve(root, None, None).unwrap().0;
        assert_eq!(header.min_reader_version, 2);
        assert_eq!(header.reader_features, None);

        let v3 = protocol_v3(r#""columnMapping""#);
        write_commit(root, 1, &v3);
        let header = resolve(root, None, None).unwrap().0;
        assert_eq!(header.min_reader_version, 3);
        assert_eq!(header.reader_features.unwrap(), ["columnMapping"]);

        write_commit(root, 2, &protocol_v3(""));
        let error = resolve(root, None, None).unwrap_err();
        assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
        assert!(error.message().contains("columnMapping"), "{error:?}");
    }

    #[test]
    fn checkpoint_cannot_replace_the_history_of_an_older_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // These log files come from a deltalake 1.6.6 table with five one-row appends and a
        // checkpoint at version 3. The data files are unnecessary for schema resolution.
        let v0 = include_str!("../../tests/fixtures/checkpoint/00000000000000000000.jsonl");
        write_commit(root, 0, v0);
        write_commit(
            root,
            1,
            include_str!("../../tests/fixtures/checkpoint/00000000000000000001.jsonl"),
        );
        let v2 = include_str!("../../tests/fixtures/checkpoint/00000000000000000002.jsonl");
        // Repeat protocol and metadata at version 2, so the log still yields a header
        // after commit 0 is pruned, even though the first added file has been lost.
        let actions: Vec<_> = v0
            .lines()
            .filter(|line| line.starts_with("{\"protocol\"") || line.starts_with("{\"metaData\""))
            .collect();
        write_commit(
            root,
            2,
            &format!("{}\n{}\n", v2.trim_end(), actions.join("\n")),
        );
        write_commit(
            root,
            3,
            include_str!("../../tests/fixtures/checkpoint/00000000000000000003.jsonl"),
        );
        write_commit(
            root,
            4,
            include_str!("../../tests/fixtures/checkpoint/00000000000000000004.jsonl"),
        );

        let log = root.join("_delta_log");
        fs::write(
            log.join("00000000000000000003.checkpoint.parquet"),
            include_bytes!(
                "../../tests/fixtures/checkpoint/00000000000000000003.checkpoint.parquet"
            ),
        )
        .unwrap();
        fs::write(
            log.join("_last_checkpoint"),
            include_bytes!("../../tests/fixtures/checkpoint/_last_checkpoint"),
        )
        .unwrap();

        assert_eq!(resolve(root, Some(2), None).unwrap().0.version, 2);
        fs::remove_file(log.join("00000000000000000000.json")).unwrap();

        let (latest, schema) = resolve(root, None, None).unwrap();
        assert_eq!(latest.version, 4);
        assert_eq!(schema.field(1).name(), "payload");
        for timestamp in [2_000_000, 3_000_000] {
            let error = resolve(root, None, Some(timestamp)).unwrap_err();
            assert_eq!(error.kind(), FfiErrorKind::INVALID_INPUT, "{error:?}");
        }

        // Version 3 can be opened using only the checkpoint at that version.
        fs::remove_file(log.join("00000000000000000003.json")).unwrap();
        assert_eq!(resolve(root, Some(3), None).unwrap().0.version, 3);
        for version in [2, 1, 0] {
            let error = resolve(root, Some(version), None).unwrap_err();
            assert_eq!(error.kind(), FfiErrorKind::INVALID_INPUT, "{error:?}");
        }
        // Cleanup may leave the checkpoint as the last published version.
        fs::remove_file(log.join("00000000000000000004.json")).unwrap();
        assert_eq!(resolve(root, None, None).unwrap().0.version, 3);
        let error = resolve(root, Some(0), None).unwrap_err();
        assert_eq!(error.kind(), FfiErrorKind::INVALID_INPUT, "{error:?}");
    }

    #[test]
    fn local_snapshot_pins_accept_an_empty_path_segment() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("table");
        write_table(&root, "");
        let table_uri = format!("{}//table/", uri(dir.path()));
        let host = local_host(&table_uri);
        for (version, timestamp_ms, expected) in [
            (None, None, 1),
            (Some(0), None, 0),
            (None, Some(1_000_000), 0),
        ] {
            let (header, _) = unsafe {
                plan_schema(
                    &host.host(),
                    &Request {
                        table_uri: table_uri.clone(),
                        version,
                        timestamp_ms,
                        ..Default::default()
                    },
                )
            }
            .unwrap();
            assert_eq!(header.version, expected);
        }
    }

    #[test]
    fn schema_header_matches_the_requested_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("table");
        write_table(&root, "");
        let resolve = |version, timestamp_ms| resolve(&root, version, timestamp_ms);
        let (latest, schema) = resolve(None, None).unwrap();
        assert_eq!(latest.table_id, "5fba94ed-9794-4965-ba6e-6ee3c0d22af9");
        assert_eq!(latest.version, 1);
        assert_eq!(latest.min_reader_version, 1);
        assert_eq!(latest.reader_features, None);
        assert_eq!(latest.partition_columns, ["part"]);
        assert_eq!(schema.field(0).name(), "part");
        assert_eq!(schema.field(1).name(), "payload");

        let (v0, schema) = resolve(Some(0), None).unwrap();
        assert_eq!(v0.version, 0);
        assert_eq!(v0.table_id, latest.table_id);
        assert_eq!(schema.fields().len(), 1);

        assert_eq!(resolve(None, Some(1_999_999)).unwrap().0.version, 0);
        assert_eq!(resolve(None, Some(2_000_000)).unwrap().0.version, 1);
        assert_eq!(
            resolve(None, Some(999_999)).unwrap_err().kind(),
            FfiErrorKind::NOT_IMPLEMENTED,
        );
        assert_eq!(
            resolve(Some(99), None).unwrap_err().kind(),
            FfiErrorKind::INVALID_INPUT,
        );
        assert_eq!(
            resolve(Some(-1), None).unwrap_err().kind(),
            FfiErrorKind::INVALID_INPUT,
        );
    }

    #[test]
    fn checksum_read_refusal_is_terminal() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use polars_io_ext_ffi::common::{
            FfiBuf, FfiError, FfiFuture, FfiResult, FfiStr, FutureExt,
        };
        use polars_io_ext_ffi::delta_v2::StorageHandle;

        use crate::delta::test_host::storage_get;

        static CHECKSUM_READS: AtomicUsize = AtomicUsize::new(0);
        const CHECKSUM: &str = "00000000000000000000.crc";

        unsafe fn fail_checksum(
            handle: StorageHandle,
            url: FfiStr,
            kind: FfiErrorKind,
        ) -> FfiFuture<FfiResult<FfiBuf>> {
            if url.as_str().unwrap().ends_with(CHECKSUM) {
                CHECKSUM_READS.fetch_add(1, Ordering::Relaxed);
                std::future::ready(FfiResult::Err(FfiError::new(kind, "checksum read failed")))
                    .into_ffi()
            } else {
                unsafe { storage_get(handle, url) }
            }
        }

        unsafe extern "C" fn io_error(
            handle: StorageHandle,
            url: FfiStr,
        ) -> FfiFuture<FfiResult<FfiBuf>> {
            unsafe { fail_checksum(handle, url, FfiErrorKind::IO) }
        }

        unsafe extern "C" fn refuse(
            handle: StorageHandle,
            url: FfiStr,
        ) -> FfiFuture<FfiResult<FfiBuf>> {
            unsafe { fail_checksum(handle, url, FfiErrorKind::INVALID_ARGUMENT) }
        }

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let v0 = metadata(PART, "");
        write_commit(root, 0, &format!("{PROTOCOL}\n{v0}\n"));
        // Kernel sees the checksum in the listing. The callback fails before it reads the contents.
        fs::write(root.join("_delta_log").join(CHECKSUM), "{}").unwrap();
        let host = TestHost::new();
        let request = Request {
            table_uri: uri(root),
            ..Default::default()
        };
        let resolve = |storage_get| {
            let vtable = delta_v2::Host {
                storage_get,
                ..host.vtable()
            };
            let before = CHECKSUM_READS.load(Ordering::Relaxed);
            let result = request
                .with_ffi(|request| unsafe { (PLUGIN_V2.open)(&vtable, request) })
                .into_result()
                .map(|output| OutputHeader::from_ffi(&output.header));
            assert!(CHECKSUM_READS.load(Ordering::Relaxed) > before);
            result
        };

        assert_eq!(resolve(io_error).unwrap().version, 0);
        let error = resolve(refuse).unwrap_err();
        assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
        assert!(error.message().contains("checksum read failed"));
    }

    #[test]
    fn catalog_managed_snapshot_requires_a_catalog_version() {
        use delta_kernel::Snapshot;
        use futures::executor::block_on;

        use super::engine::HostEngine;

        let dir = tempfile::tempdir().unwrap();
        write_commit(
            dir.path(),
            0,
            include_str!("../../tests/fixtures/catalog-managed.jsonl"),
        );
        let root = Url::from_directory_path(dir.path()).unwrap();
        let host = local_host(root.as_str());
        let vtable = host.host();
        let storage =
            block_on(unsafe { Host::from_raw(&vtable).unwrap() }.get_storage(root.as_str()))
                .unwrap();
        let engine = HostEngine::new(storage, &root);
        let snapshot = Snapshot::builder_for(root.as_str())
            .with_max_catalog_version(0)
            .build(&engine)
            .unwrap();
        assert_eq!(snapshot.version(), 0);
        assert!(snapshot.table_configuration().is_catalog_managed());

        for (version, timestamp_ms) in [
            (None, None),
            (Some(0), None),
            (Some(1), None),
            (Some(99), None),
            (None, Some(1_000_000)),
        ] {
            let request = Request {
                table_uri: root.as_str().to_owned(),
                version,
                timestamp_ms,
                ..Default::default()
            };
            let error = request
                .with_ffi(|request| unsafe { (PLUGIN_V2.open)(&vtable, request) })
                .into_result()
                .err()
                .unwrap();
            assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
            assert!(error.message().contains("Max catalog version is required"));
        }
        let request = PlanRequest {
            table_uri: root.into(),
            version: 0,
            statistics_columns: None,
            verbose: false,
        };
        let error = request
            .with_ffi(|request| unsafe { (PLUGIN_V2.plan)(&vtable, request) })
            .into_result()
            .err()
            .unwrap();
        assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
        assert!(error.message().contains("Max catalog version is required"));
    }

    #[test]
    fn distinguishes_missing_malformed_and_unsupported_tables() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        assert_eq!(
            resolve(&missing, None, None).unwrap_err().kind(),
            FfiErrorKind::NOT_FOUND
        );

        let malformed = dir.path().join("malformed");
        write_commit(&malformed, 0, PROTOCOL);
        assert_eq!(
            resolve(&malformed, None, None).unwrap_err().kind(),
            FfiErrorKind::INVALID_ARGUMENT
        );

        let bad_json = dir.path().join("bad-json");
        write_commit(&bad_json, 0, "{");
        assert_eq!(
            resolve(&bad_json, None, None).unwrap_err().kind(),
            FfiErrorKind::INVALID_ARGUMENT,
        );

        let future_type = dir.path().join("future-type");
        let data = metadata(&PART.replace("string", "time(6)"), "");
        write_commit(&future_type, 0, &format!("{PROTOCOL}\n{data}\n"));
        assert_eq!(
            resolve(&future_type, None, None).unwrap_err().kind(),
            FfiErrorKind::NOT_IMPLEMENTED
        );

        let ict = dir.path().join("ict");
        write_table(&ict, r#""delta.enableInCommitTimestamps":"true""#);
        assert_eq!(
            resolve(&ict, None, Some(2_000_000)).unwrap_err().kind(),
            FfiErrorKind::NOT_IMPLEMENTED
        );
    }

    #[test]
    fn a_gap_before_a_present_version_is_a_missing_log_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_table(root, "");
        let log = root.join("_delta_log");
        fs::rename(
            log.join("00000000000000000001.json"),
            log.join("00000000000000000002.json"),
        )
        .unwrap();
        for version in [None, Some(1), Some(2)] {
            let error = resolve(root, version, None).unwrap_err();
            assert_eq!(error.kind(), FfiErrorKind::NOT_FOUND);
            assert!(error.message().contains("version 1"), "{}", error.message());
        }
    }

    #[test]
    fn keeps_table_paths_with_url_escapes_distinct() {
        let dir = tempfile::tempdir().unwrap();
        for (encoded, decoded) in [
            ("t%20x", "t x"),
            ("%C3%A9", "é"),
            #[cfg(unix)]
            ("a%5Cb", "a\\b"),
        ] {
            let encoded = dir.path().join(encoded);
            let decoded = dir.path().join(decoded);
            write_table(&encoded, "");
            write_table(&decoded, "");
            fs::remove_file(decoded.join("_delta_log/00000000000000000001.json")).unwrap();
            let (latest, schema) = resolve(&encoded, None, None).unwrap();
            assert_eq!(latest.version, 1, "{encoded:?}");
            assert_eq!(schema.field(1).name(), "payload", "{encoded:?}");
            let (pinned, schema) = resolve(&encoded, Some(0), None).unwrap();
            assert_eq!(pinned.version, 0, "{encoded:?}");
            assert_eq!(schema.fields().len(), 1, "{encoded:?}");
            assert_eq!(schema.field(0).name(), "part", "{encoded:?}");
            let (sibling, schema) = resolve(&decoded, None, None).unwrap();
            assert_eq!(sibling.version, 0, "{decoded:?}");
            assert_eq!(schema.fields().len(), 1, "{decoded:?}");
        }
    }
}
