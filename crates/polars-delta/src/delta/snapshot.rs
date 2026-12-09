//! Kernel's snapshot of the requested table version over host storage.
use std::sync::{Arc, OnceLock};

use delta_kernel::KernelError;
use delta_kernel::arrow::datatypes::Schema as ArrowSchemaRs;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::history_manager::{HistoryCommitType, latest_version_as_of};
use delta_kernel::snapshot::SnapshotRef;
use delta_kernel_default_engine::executor::tokio::TokioBackgroundExecutor;
use delta_kernel_default_engine::{DefaultEngine, DefaultEngineBuilder};
use futures::executor::block_on;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::OutputHeader;
use url::Url;

use crate::delta::error::{from_kernel, invalid_input};
use crate::delta::host::{Host, PluginResult};
use crate::delta::store::HostStore;

pub type Engine = DefaultEngine<TokioBackgroundExecutor>;

/// The one background executor (a thread) of every engine in the process: a snapshot keeps its
/// own storage and version, but not a thread of its own.
fn executor() -> Arc<TokioBackgroundExecutor> {
    static EXECUTOR: OnceLock<Arc<TokioBackgroundExecutor>> = OnceLock::new();
    EXECUTOR
        .get_or_init(|| Arc::new(TokioBackgroundExecutor::new()))
        .clone()
}

/// A table opened at one version. The engine reads only through host storage.
pub struct Table {
    pub engine: Arc<Engine>,
    #[allow(dead_code, reason = "the contract export calls it")]
    store: HostStore,
    pub snapshot: SnapshotRef,
}

impl Table {
    /// Kernel's snapshot at `version` (the latest if `None`). No file replay.
    #[cfg(test)]
    pub fn open(
        host: Host<'_>,
        table_uri: &str,
        version: Option<i64>,
        storage_options: &[(String, String)],
    ) -> PluginResult<Self> {
        Self::open_at(host, table_uri, version, None, storage_options)
    }

    /// Kernel's snapshot at `version`, or at the latest version committed at or before
    /// `timestamp_ms` (milliseconds since the epoch, by the commit files' modification times), or
    /// the latest if neither is given. A time before the first commit, and a table with
    /// in-commit timestamps, are `INVALID_OPERATION`: the host's other route resolves them.
    pub fn open_at(
        host: Host<'_>,
        table_uri: &str,
        version: Option<i64>,
        timestamp_ms: Option<i64>,
        storage_options: &[(String, String)],
    ) -> PluginResult<Self> {
        if version.is_some() && timestamp_ms.is_some() {
            return Err(FfiError::new(
                FfiErrorKind::INVALID_ARGUMENT,
                "a request names a version or a timestamp, not both",
            ));
        }
        let mut root = Url::parse(table_uri)
            .map_err(|e| invalid_input(format!("table URI {table_uri:?}: {e}")))?;
        // A table root is a folder: Kernel resolves `_delta_log` relative to a final slash.
        if !root.path().ends_with('/') {
            root.set_path(&format!("{}/", root.path()));
        }
        let storage = block_on(host.get_storage(root.as_str(), storage_options))?;
        let store = HostStore::new(storage, &root);
        let engine = Arc::new(
            DefaultEngineBuilder::new(Arc::new(store.clone()))
                .with_task_executor(executor())
                .build(),
        );

        let snapshot_at = |version: Option<u64>| {
            let mut builder = delta_kernel::Snapshot::builder_for(root.as_str());
            if let Some(v) = version {
                builder = builder.at_version(v);
            }
            builder
                .build(engine.as_ref())
                .map_err(|e| from_kernel("cannot open the snapshot", e))
        };
        let mut snapshot = match version {
            Some(v) => snapshot_at(Some(
                u64::try_from(v).map_err(|_| invalid_input(format!("invalid version {v}")))?,
            ))?,
            None => snapshot_at(None)?,
        };
        if let Some(ts) = timestamp_ms {
            let refuse = |what: String| FfiError::new(FfiErrorKind::INVALID_OPERATION, what);
            if snapshot.table_properties().enable_in_commit_timestamps == Some(true) {
                return Err(refuse(
                    "delta: a table with in-commit timestamps is not resolved by time here".into(),
                ));
            }
            let commit =
                latest_version_as_of(&snapshot, engine.as_ref(), ts, HistoryCommitType::Published)
                    .map_err(|e| refuse(format!("delta: no version as of {ts} ms: {e}")))?;
            if commit.version != snapshot.version() {
                snapshot = snapshot_at(Some(commit.version))?;
            }
        }
        Ok(Self {
            engine,
            store,
            snapshot,
        })
    }

    /// An engine that reads each object once (see [`HostStore::caching`]).
    #[allow(dead_code, reason = "the contract export calls it")]
    pub fn caching_engine(&self) -> (Arc<Engine>, Arc<crate::delta::store::ObjectCache>) {
        let store = self.store.caching();
        let cache = store.cache().expect("a caching store");
        (
            Arc::new(
                DefaultEngineBuilder::new(Arc::new(store))
                    .with_task_executor(executor())
                    .build(),
            ),
            cache,
        )
    }

    pub fn header(&self) -> OutputHeader {
        let config = self.snapshot.table_configuration();
        let protocol = config.protocol();
        OutputHeader {
            version: self.snapshot.version() as i64,
            min_reader_version: i64::from(protocol.min_reader_version()),
            reader_features: (protocol.reader_features())
                .map(|fs| fs.iter().map(|f| f.to_string()).collect()),
            partition_columns: config.logical_partition_columns().to_vec(),
        }
    }

    /// The logical schema, as Arrow.
    pub fn arrow_schema(&self) -> Result<ArrowSchemaRs, FfiError> {
        let schema = self.snapshot.schema();
        schema
            .as_ref()
            .try_into_arrow()
            .map_err(|e| from_kernel("cannot convert the schema to Arrow", KernelError::Arrow(e)))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::delta::test_host::TestHost;

    pub(crate) fn fixture(name: &str) -> String {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(name);
        Url::from_directory_path(p.canonicalize().unwrap())
            .unwrap()
            .into()
    }

    #[test]
    fn header_and_schema_at_a_version() {
        let host = TestHost::new();
        let uri = fixture("spark-delta-table");

        let latest = Table::open(host.host(), &uri, None, &[]).unwrap();
        assert_eq!(latest.header().version, 1);
        let h = latest.header();
        assert_eq!(
            (h.min_reader_version, h.reader_features, h.partition_columns),
            (1, None, vec![])
        );
        let names: Vec<_> = latest
            .arrow_schema()
            .unwrap()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, ["name", "age", "test"]);

        let v0 = Table::open(host.host(), &uri, Some(0), &[]).unwrap();
        assert_eq!(v0.header().version, 0);
        assert_eq!(v0.arrow_schema().unwrap().fields().len(), 2);
    }

    #[test]
    fn tables_share_one_executor() {
        let host = TestHost::new();
        let uri = fixture("spark-delta-table");
        let a = Table::open(host.host(), &uri, None, &[]).unwrap();
        let b = Table::open(host.host(), &uri, Some(0), &[]).unwrap();
        // The static and one reference per live engine; each engine would otherwise own one.
        let _ = (&a, &b);
        assert!(Arc::strong_count(&executor()) >= 3);
    }

    #[test]
    fn errors_have_the_contracts_kinds() {
        use polars_io_ext_ffi::common::FfiErrorKind;
        let host = TestHost::new();
        let uri = fixture("spark-delta-table");
        let err = |r: PluginResult<Table>| r.err().unwrap().kind();
        assert_eq!(
            err(Table::open(host.host(), &uri, Some(99), &[])),
            FfiErrorKind::INVALID_INPUT
        );
        assert_eq!(
            err(Table::open(host.host(), &uri, Some(-1), &[])),
            FfiErrorKind::INVALID_INPUT
        );
        let empty = tempfile::tempdir().unwrap();
        let uri = Url::from_directory_path(empty.path().canonicalize().unwrap()).unwrap();
        assert_eq!(
            err(Table::open(host.host(), uri.as_str(), None, &[])),
            FfiErrorKind::NOT_FOUND
        );
    }
}
