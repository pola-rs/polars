//! Delta Lake snapshot planning over host storage, for `polars.io_plugin.delta.v1`.
use delta_kernel::arrow::datatypes::Schema;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use polars_io_ext_ffi::delta_v1::{self, OutputHeader, Request};

use self::error::from_kernel;
use self::host::{Host, PluginResult};

mod engine;
mod error;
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
/// after this call returns, as required by `delta.v1`.
pub unsafe fn plan_schema(
    host: &delta_v1::Host,
    request: &Request,
) -> PluginResult<(OutputHeader, Schema)> {
    let host = unsafe { Host::from_raw(host)? };
    schema_at(host, request)
}

fn schema_at(host: Host<'_>, request: &Request) -> PluginResult<(OutputHeader, Schema)> {
    let snapshot = snapshot::open(host, request)?;
    let header = snapshot::header(&snapshot)?;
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
    use std::time::{Duration, UNIX_EPOCH};

    use polars_io_ext_ffi::common::FfiErrorKind;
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

    #[test]
    fn schema_header_matches_the_requested_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("table");
        write_table(&root, "");
        let host = TestHost::new();

        let resolve = |version, timestamp_ms| {
            schema_at(
                host.host(),
                &Request {
                    table_uri: uri(&root),
                    version,
                    timestamp_ms,
                    verbose: true,
                },
            )
        };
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
            FfiErrorKind::INVALID_OPERATION,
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
    fn distinguishes_missing_malformed_and_unsupported_tables() {
        let dir = tempfile::tempdir().unwrap();
        let host = TestHost::new();
        let resolve = |root: &Path, timestamp_ms| {
            schema_at(
                host.host(),
                &Request {
                    table_uri: uri(root),
                    timestamp_ms,
                    ..Default::default()
                },
            )
        };
        let missing = dir.path().join("missing");
        assert_eq!(
            resolve(&missing, None).unwrap_err().kind(),
            FfiErrorKind::NOT_FOUND
        );

        let malformed = dir.path().join("malformed");
        write_commit(&malformed, 0, PROTOCOL);
        assert_eq!(
            resolve(&malformed, None).unwrap_err().kind(),
            FfiErrorKind::INVALID_ARGUMENT
        );

        let bad_json = dir.path().join("bad-json");
        write_commit(&bad_json, 0, "{");
        assert_eq!(
            resolve(&bad_json, None).unwrap_err().kind(),
            FfiErrorKind::INVALID_ARGUMENT,
        );

        let ict = dir.path().join("ict");
        write_table(&ict, r#""delta.enableInCommitTimestamps":"true""#);
        assert_eq!(
            resolve(&ict, Some(2_000_000)).unwrap_err().kind(),
            FfiErrorKind::INVALID_OPERATION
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
        let host = TestHost::new();
        for version in [None, Some(2)] {
            let error = schema_at(
                host.host(),
                &Request {
                    table_uri: uri(root),
                    version,
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert_eq!(error.kind(), FfiErrorKind::NOT_FOUND);
            assert!(error.message().contains("version 1"), "{}", error.message());
        }
    }

    #[test]
    fn keeps_table_paths_with_url_escapes_distinct() {
        let dir = tempfile::tempdir().unwrap();
        let host = TestHost::new();
        let resolve = |root: &Path| {
            schema_at(
                host.host(),
                &Request {
                    table_uri: uri(root),
                    ..Default::default()
                },
            )
            .unwrap()
            .0
            .version
        };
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
            assert_eq!(resolve(&encoded), 1, "{encoded:?}");
            assert_eq!(resolve(&decoded), 0, "{decoded:?}");
        }
    }
}
