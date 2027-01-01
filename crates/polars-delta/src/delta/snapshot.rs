//! Resolve one Kernel snapshot over the host's storage.
use delta_kernel::history_manager::{HistoryCommitType, get_earliest_commit, latest_version_as_of};
use delta_kernel::log_segment_files::{
    group_checkpoint_parts, list_delta_log_from_storage, should_process_log_file,
};
use delta_kernel::path::{CheckpointInstance, LogPathFileType};
use delta_kernel::snapshot::SnapshotRef;
use delta_kernel::table_features::{ColumnMappingMode, TableFeature};
use delta_kernel::utils::try_parse_uri;
use delta_kernel::{Engine, KernelError, KernelResult, Snapshot};
use futures::executor::block_on;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v2::{OutputHeader, Request};
use url::Url;

use super::engine::{HostEngine, check_url};
use super::error::{
    catalog_required_or_read_refused, from_kernel, missing_protocol_or_metadata,
    no_recreatable_commit, with_read_refusal,
};
use super::host::{Host, PluginResult, Storage};

pub(super) struct OpenedSnapshot {
    pub snapshot: SnapshotRef,
    pub engine: HostEngine,
    pub storage: Storage,
}

pub(super) fn open(host: Host<'_>, request: &Request) -> PluginResult<OpenedSnapshot> {
    open_snapshot(host, request, false)
}

pub(super) fn replay(host: Host<'_>, request: &Request) -> PluginResult<OpenedSnapshot> {
    open_snapshot(host, request, true)
}

fn open_snapshot(host: Host<'_>, request: &Request, replay: bool) -> PluginResult<OpenedSnapshot> {
    let history_kind = if replay {
        FfiErrorKind::SNAPSHOT_UNAVAILABLE
    } else {
        FfiErrorKind::INVALID_INPUT
    };
    let unavailable = |version| {
        FfiError::new(
            FfiErrorKind::SNAPSHOT_UNAVAILABLE,
            format!("Delta version {version} is no longer available"),
        )
    };
    let missing_history = |version| {
        FfiError::new(
            history_kind,
            format!(
                "Delta version {version} has no complete history from commit 0 or a checkpoint"
            ),
        )
    };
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
    let latest_snapshot = || {
        with_read_refusal(
            Snapshot::builder_for(root.as_str()).build(&engine),
            storage.refusal(),
        )
    };
    let open_error = |error| from_kernel("cannot open the snapshot", error);
    // Resolve the same local path as the builder, after the host authorizes the request.
    // Keep the original URL for the storage handle's origin checks.
    let log_root =
        if root.scheme() == "file" && (version.is_some() || request.timestamp_ms.is_some()) {
            try_parse_uri(root.as_str()).map_err(|error| {
                // Kernel's path check also fails on inaccessible directories. Confirm
                // absence before reporting that a previously opened snapshot is gone.
                if replay
                    && let Some(version) = version
                    && root.to_file_path().is_ok_and(|path| {
                        std::fs::metadata(path)
                            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
                    })
                {
                    return unavailable(version);
                }
                open_error(error)
            })?
        } else {
            root.clone()
        }
        .join("_delta_log/")
        .expect("validated table root");
    let missing_base = |end| {
        with_read_refusal(has_replay_base(&engine, &log_root, end), storage.refusal())
            .map(|found| !found)
    };
    let pin_error = |version, error, absent, later_checkpoint: Option<u64>| {
        if absent || missing_protocol_or_metadata(&error) {
            // A surviving JSON commit may lack protocol and metadata after log cleanup.
            // Distinguish that case from a malformed table or an interior gap.
            if replay {
                return match missing_base(version) {
                    Ok(true) => missing_history(version),
                    Ok(false) => open_error(error),
                    Err(error) => open_error(error),
                };
            }
            let earliest = with_read_refusal(
                get_earliest_commit(&engine, &log_root, None, HistoryCommitType::Recreatable),
                storage.refusal(),
            );
            match earliest {
                Ok(earliest) if version < earliest => return missing_history(version),
                // The history query needs at least one commit after a checkpoint to
                // recognize it. The latest snapshot can be anchored by the checkpoint alone.
                Err(error)
                    if no_recreatable_commit(&error)
                        && later_checkpoint.is_some_and(|checkpoint| version < checkpoint) =>
                {
                    return missing_history(version);
                },
                Err(error) if catalog_required_or_read_refused(&error) => {
                    return open_error(error);
                },
                _ => {},
            }
        }
        open_error(error)
    };
    let open_pin = |version| {
        let pinned = engine.for_pin(&log_root);
        let result = with_read_refusal(
            Snapshot::builder_for(root.as_str())
                .at_version(version)
                .build(&pinned),
            storage.refusal(),
        );
        result.map_err(|error| {
            if !catalog_required_or_read_refused(&error)
                && let Some(gap) = pinned.pin_gap()
                && missing_version(&error, gap)
            {
                // Only diagnose the replay base after detecting a gap. Healthy pins avoid a
                // second listing of their history.
                let Some(end) = gap.checked_sub(1) else {
                    return missing_history(version);
                };
                return match missing_base(end) {
                    Ok(true) => missing_history(version),
                    Ok(false) => open_error(error),
                    Err(error) => open_error(error),
                };
            }
            if replay && missing_version(&error, version) {
                // The exact version may have disappeared between listing and replay.
                match with_read_refusal(
                    contains_version(&engine, &log_root, version),
                    storage.refusal(),
                ) {
                    Ok(false) => return unavailable(version),
                    Ok(true) => {},
                    Err(error) => return open_error(error),
                }
            }
            pin_error(version, error, false, None)
        })
    };
    let mut snapshot = if let Some(requested) = version {
        // Kernel searches backward in fixed-size windows when opening a version without a
        // usable checkpoint hint. Avoid that search when the requested version is absent.
        let present = with_read_refusal(
            contains_version(&engine, &log_root, requested),
            storage.refusal(),
        )
        .map_err(open_error)?;
        if present {
            open_pin(requested)?
        } else if replay {
            return Err(unavailable(requested));
        } else {
            // Resolve the latest snapshot only on a miss. An unsupported protocol upgrade
            // must not affect an otherwise readable historical pin.
            let latest = latest_snapshot()
                .map_err(|error| from_kernel("cannot open the latest snapshot", error))?;
            match requested.cmp(&latest.version()) {
                std::cmp::Ordering::Equal => latest,
                std::cmp::Ordering::Greater => {
                    return Err(FfiError::new(
                        FfiErrorKind::INVALID_INPUT,
                        format!("Delta version {requested} does not exist"),
                    ));
                },
                std::cmp::Ordering::Less => {
                    return Err(pin_error(
                        requested,
                        KernelError::MissingVersion(requested),
                        true,
                        latest.log_segment().checkpoint_version,
                    ));
                },
            }
        }
    } else {
        latest_snapshot().map_err(open_error)?
    };
    if let Some(timestamp) = request.timestamp_ms {
        if snapshot.table_properties().enable_in_commit_timestamps == Some(true) {
            return Err(FfiError::new(
                FfiErrorKind::NOT_IMPLEMENTED,
                "Delta timestamp travel with in-commit timestamps is unsupported",
            ));
        }
        let commit = with_read_refusal(
            latest_version_as_of(&snapshot, &engine, timestamp, HistoryCommitType::Published),
            storage.refusal(),
        )
        .map_err(|error| from_kernel("cannot resolve the snapshot timestamp", error))?;
        if commit.version != snapshot.version() {
            snapshot = open_pin(commit.version)?;
        }
    }
    let segment = snapshot.log_segment();
    if segment.checkpoint_version.is_none()
        && !segment
            .listed
            .ascending_commit_files
            .first()
            .is_some_and(|file| file.version == 0)
    {
        return Err(missing_history(snapshot.version()));
    }

    if request.verbose {
        host.log(&format!(
            "delta: snapshot at version {} built in {:.1} ms",
            snapshot.version(),
            start.elapsed().as_secs_f64() * 1e3,
        ));
    }
    Ok(OpenedSnapshot {
        snapshot,
        engine,
        storage,
    })
}

fn missing_version(error: &KernelError, version: u64) -> bool {
    match error {
        KernelError::Backtraced { source, .. } => missing_version(source, version),
        KernelError::MissingVersion(missing) => *missing == version,
        _ => false,
    }
}

fn contains_version(engine: &HostEngine, log_root: &Url, version: u64) -> KernelResult<bool> {
    let storage = engine.storage_handler();
    for file in list_delta_log_from_storage(storage.as_ref(), log_root, version, version, None)? {
        let file = file?;
        if file.is_commit() || file.is_checkpoint() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn has_replay_base(engine: &HostEngine, log_root: &Url, end: u64) -> KernelResult<bool> {
    let storage = engine.storage_handler();
    let mut files =
        list_delta_log_from_storage(storage.as_ref(), log_root, 0, end, None)?.peekable();
    while let Some(file) = files.next() {
        let file = file?;
        if file.version == 0 && file.file_type == LogPathFileType::Commit {
            return Ok(true);
        }
        if file.is_checkpoint() && should_process_log_file(&file) {
            let version = file.version;
            let mut parts = vec![file];
            while files
                .peek()
                .is_some_and(|file| file.as_ref().is_ok_and(|file| file.version == version))
            {
                let file = files.next().unwrap()?;
                if file.is_checkpoint() && should_process_log_file(&file) {
                    parts.push(file);
                }
            }
            if group_checkpoint_parts(parts)
                .iter()
                .any(|(instance, parts)| {
                    let expected = match instance {
                        CheckpointInstance::MultiPart { num_parts } => *num_parts as usize,
                        _ => 1,
                    };
                    parts.len() == expected
                })
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(super) fn header(snapshot: &Snapshot) -> PluginResult<OutputHeader> {
    let config = snapshot.table_configuration();
    let protocol = config.protocol();
    if protocol.min_reader_version() == 3
        && config.column_mapping_mode() != ColumnMappingMode::None
        && !protocol
            .reader_features()
            .is_some_and(|features| features.contains(&TableFeature::ColumnMapping))
    {
        return Err(FfiError::new(
            FfiErrorKind::INVALID_ARGUMENT,
            "Delta column mapping requires columnMapping in the reader features",
        ));
    }
    let version = i64::try_from(snapshot.version()).map_err(|_| {
        FfiError::new(
            FfiErrorKind::NOT_IMPLEMENTED,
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
