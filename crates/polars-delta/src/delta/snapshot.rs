//! Resolve one Kernel snapshot over the host's storage.
use delta_kernel::history_manager::{HistoryCommitType, latest_version_as_of};
use delta_kernel::snapshot::SnapshotRef;
use delta_kernel::{KernelError, Snapshot};
use futures::executor::block_on;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::{OutputHeader, Request};
use url::Url;

use super::engine::{HostEngine, check_url};
use super::error::{
    catalog_required_or_read_refused, from_kernel, missing_version, with_read_refusal,
};
use super::host::{Host, PluginResult};

pub(super) fn open(host: Host<'_>, request: &Request) -> PluginResult<SnapshotRef> {
    if request.version.is_some() && request.timestamp_ms.is_some() {
        return Err(FfiError::new(
            FfiErrorKind::OTHER,
            "a snapshot request may specify only one of version and timestamp",
        ));
    }
    let version = request
        .version
        .map(|v| {
            u64::try_from(v).map_err(|_| {
                FfiError::new(FfiErrorKind::INVALID_INPUT, format!("invalid version {v}"))
            })
        })
        .transpose()?;

    let mut root = Url::parse(&request.table_uri).map_err(|error| {
        FfiError::new(
            FfiErrorKind::INVALID_INPUT,
            format!("invalid table URI: {error}"),
        )
    })?;
    check_url(&root).map_err(|error| {
        from_kernel("cannot open the snapshot", KernelError::generic_err(error))
    })?;
    if root.cannot_be_a_base() || root.query().is_some() || root.fragment().is_some() {
        return Err(FfiError::new(
            FfiErrorKind::INVALID_INPUT,
            "invalid Delta table root URI",
        ));
    }
    // Kernel resolves _delta_log relative to the table root directory.
    if !root.path().ends_with('/') {
        root.set_path(&format!("{}/", root.path()));
    }
    let storage = block_on(host.get_storage(root.as_str()))?;
    let engine = HostEngine::new(storage.clone(), &root);

    let start = std::time::Instant::now();
    let snapshot_at = |version| {
        let mut builder = Snapshot::builder_for(root.as_str());
        if let Some(version) = version {
            builder = builder.at_version(version);
        }
        with_read_refusal(builder.build(&engine), storage.refusal())
    };
    let mut snapshot = snapshot_at(version).map_err(|error| {
        if let (Some(requested), Some(missing)) = (version, missing_version(&error)) {
            // Kernel reports the first unavailable version. An earlier gap can mean the
            // request is past the end of the log or that part of the table history is missing.
            let unavailable = if requested == missing {
                true
            } else if missing < requested {
                match snapshot_at(None) {
                    Ok(latest) => latest.version() < requested,
                    Err(error) if catalog_required_or_read_refused(&error) => {
                        return from_kernel("cannot open the latest snapshot", error);
                    },
                    Err(_) => false,
                }
            } else {
                false
            };
            if unavailable {
                return FfiError::new(
                    FfiErrorKind::INVALID_INPUT,
                    format!("Delta version {requested} does not exist"),
                );
            }
        }
        from_kernel("cannot open the snapshot", error)
    })?;
    if let Some(timestamp) = request.timestamp_ms {
        if snapshot.table_properties().enable_in_commit_timestamps == Some(true) {
            return Err(FfiError::new(
                FfiErrorKind::INVALID_OPERATION,
                "Delta timestamp travel with in-commit timestamps is unsupported",
            ));
        }
        let commit = with_read_refusal(
            latest_version_as_of(&snapshot, &engine, timestamp, HistoryCommitType::Published),
            storage.refusal(),
        )
        .map_err(|error| from_kernel("cannot resolve the snapshot timestamp", error))?;
        if commit.version != snapshot.version() {
            snapshot = snapshot_at(Some(commit.version))
                .map_err(|error| from_kernel("cannot open the snapshot", error))?;
        }
    }
    if request.verbose {
        host.log(&format!(
            "delta: snapshot at version {} built in {:.1} ms",
            snapshot.version(),
            start.elapsed().as_secs_f64() * 1e3,
        ));
    }
    Ok(snapshot)
}

pub(super) fn header(snapshot: &Snapshot) -> PluginResult<OutputHeader> {
    let config = snapshot.table_configuration();
    let protocol = config.protocol();
    let version = i64::try_from(snapshot.version()).map_err(|_| {
        FfiError::new(
            FfiErrorKind::INVALID_OPERATION,
            "Delta version exceeds the supported range",
        )
    })?;
    Ok(OutputHeader {
        table_id: config.metadata().id().to_owned(),
        version,
        min_reader_version: i64::from(protocol.min_reader_version()),
        reader_features: protocol
            .reader_features()
            .map(|features| features.iter().map(ToString::to_string).collect()),
        partition_columns: config.logical_partition_columns().to_vec(),
    })
}
