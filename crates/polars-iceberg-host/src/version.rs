//! The snapshot that a version of a table reads, chosen as `_time_travel.py` chooses it for
//! tables that PyIceberg loads.
use bytes::Bytes;
use polars_error::PolarsError;
use polars_plan::dsl::TableVersion;
use serde::Deserialize;

use crate::name_mapping::{TableMetadata, parse_json};
use crate::{HostError, HostResult};

/// A snapshot and the schema it is read with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pin {
    /// `None`: the current one.
    pub snapshot_id: Option<i64>,
    /// `None`: the snapshot's own.
    pub schema_id: Option<i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct SchemaId {
    pub(crate) schema_id: Option<i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct SnapshotEntry {
    snapshot_id: i64,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct Ref {
    snapshot_id: i64,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct MetadataLogEntry {
    metadata_file: String,
    timestamp_ms: i64,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct SnapshotLogEntry {
    snapshot_id: i64,
}

impl TableMetadata {
    fn v1_schema_id(&self) -> Option<i32> {
        let schema = self.schema.as_ref()?;
        let SchemaId { schema_id } = serde_json::from_str(schema.get()).ok()?;
        schema_id
    }

    fn current_snapshot_id(&self) -> Option<i64> {
        self.current_snapshot_id.filter(|id| *id != -1)
    }

    fn has_snapshot(&self, id: i64) -> bool {
        self.snapshots.iter().flatten().any(|s| s.snapshot_id == id)
    }

    /// Whether this metadata file was current at `stamp`: the log's time, schemas, and its current
    /// snapshot listed.
    fn is_logged_as(&self, table: &TableMetadata, stamp: i64) -> bool {
        let uuid = |h: &TableMetadata| {
            (h.table_uuid.as_deref()).and_then(|u| uuid::Uuid::parse_str(u).ok())
        };
        let has_schemas = self.schemas.as_ref().is_some_and(|s| !s.is_empty())
            || (self.format_version == Some(1) && self.schema.is_some());
        matches!(self.format_version, Some(1..=3))
            && has_schemas
            && self.location.is_some()
            && uuid(table).is_some()
            && uuid(self) == uuid(table)
            && self.last_updated_ms == Some(stamp)
            && self
                .current_snapshot_id()
                .is_none_or(|id| self.has_snapshot(id))
    }

    /// As PyIceberg: a table with a current snapshot has a `main` branch.
    fn find_ref(&self, name: &str) -> Option<(i64, bool)> {
        match self.refs.as_ref().and_then(|refs| refs.get(name)) {
            Some(r) => Some((r.snapshot_id, r.kind == "branch")),
            None if name == "main" => self.current_snapshot_id().map(|id| (id, true)),
            None => None,
        }
    }
}

/// The snapshot and schema that `version` reads in the table of the metadata file at `location`.
/// `read` reads an older metadata file of the table, for a time.
pub(crate) fn pin(
    history: &TableMetadata,
    location: &str,
    version: &TableVersion,
    read: impl FnOnce(&str) -> HostResult<Bytes>,
) -> HostResult<Pin> {
    let snapshot_id = match version {
        TableVersion::Snapshot(id) => *id,
        TableVersion::Ref(name) => {
            let Some((snapshot_id, is_branch)) = history.find_ref(name) else {
                return invalid(format!("iceberg branch or tag not found: '{name}'"));
            };
            // A branch is read with the table's current schema, the one writes to it use.
            let schema_id = is_branch.then(|| {
                (history.current_schema_id)
                    .or_else(|| history.v1_schema_id())
                    .unwrap_or(0)
            });
            return Ok(Pin {
                snapshot_id: Some(snapshot_id),
                schema_id,
            });
        },
        TableVersion::Timestamp(micros) => as_of(history, location, *micros, read)?,
    };
    if !history.has_snapshot(snapshot_id) {
        let mut msg = format!("iceberg snapshot ID not found: {snapshot_id}");
        let logged = history.snapshot_log.iter().flatten();
        if logged.into_iter().any(|e| e.snapshot_id == snapshot_id) {
            msg.push_str(" (it expired)");
        }
        return invalid(msg);
    }
    Ok(Pin {
        snapshot_id: Some(snapshot_id),
        schema_id: None,
    })
}

/// The snapshot current on the main branch at `micros`: that of the newest metadata file in the
/// log at or before then. Earlier times are refused.
fn as_of(
    history: &TableMetadata,
    location: &str,
    micros: i64,
    read: impl FnOnce(&str) -> HostResult<Bytes>,
) -> HostResult<i64> {
    if history.snapshots.as_ref().is_none_or(|s| s.is_empty()) {
        return invalid("iceberg table has no snapshots".to_owned());
    }
    let mut files: Vec<(&str, i64)> = (history.metadata_log.iter().flatten())
        .map(|e| (e.metadata_file.as_str(), e.timestamp_ms))
        .collect();
    files.push((location, history.last_updated_ms.unwrap_or(i64::MIN)));
    let at_or_before = |ms: i64| (ms as i128) * 1000 <= micros as i128;
    let unavailable = format!("iceberg table history at {} is not available", at(micros));
    let Some(found) = files.iter().rposition(|(_, ms)| at_or_before(*ms)) else {
        return invalid(format!(
            "{unavailable}: its oldest recorded metadata file is from {} (see the table property \
            `write.metadata.previous-versions-max`)",
            at(files[0].1.saturating_mul(1000))
        ));
    };
    if files[..found].iter().any(|(_, ms)| !at_or_before(*ms)) {
        return invalid(format!(
            "{unavailable}: the commit times in its metadata log are out of order"
        ));
    }

    let (file, stamp) = files[found];
    let snapshot_id = if found + 1 == files.len() {
        history.current_snapshot_id()
    } else {
        let shown = without_query(file);
        if polars_config::config().verbose() {
            eprintln!(
                "iceberg: the table at {} is read from an older metadata file: {shown}",
                at(micros)
            );
        }
        let then: TableMetadata = read(file)
            .and_then(|bytes| Ok(parse_json(&bytes)?))
            .map_err(|e| {
                let reason = match e.into_polars() {
                    e if shown == file => e.to_string(),
                    // The text of the storage error has the whole URL.
                    PolarsError::IO { error, .. } => error.kind().to_string(),
                    _ => "invalid file or address".to_owned(),
                };
                HostError::InvalidInput(format!(
                    "{unavailable}: metadata file {shown} could not be read ({reason})"
                ))
            })?;
        // A table without a UUID can't tell its files from those of another table.
        if !then.is_logged_as(history, stamp) {
            return invalid(format!(
                "{unavailable}: metadata file {shown} does not match its log entry"
            ));
        }
        then.current_snapshot_id()
    };
    let Some(snapshot_id) = snapshot_id else {
        return invalid(format!(
            "iceberg table has no snapshot at or before {}",
            at(micros)
        ));
    };
    if !history.has_snapshot(snapshot_id) {
        return invalid(format!(
            "{unavailable}: snapshot {snapshot_id}, current then, has expired"
        ));
    }
    Ok(snapshot_id)
}

/// An HTTP(S) URL without its query and fragment, which may hold a signature. Another location is
/// unchanged: its path can contain `?`.
fn without_query(location: &str) -> &str {
    let is_http = (location.split_once("://"))
        .is_some_and(|(s, _)| s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https"));
    match location.find(['?', '#']) {
        Some(end) if is_http => &location[..end],
        _ => location,
    }
}

fn invalid<T>(msg: String) -> HostResult<T> {
    Err(HostError::InvalidInput(msg))
}

/// As Python prints an aware `datetime` in UTC.
fn at(micros: i64) -> String {
    match chrono::DateTime::from_timestamp_micros(micros) {
        Some(t) if micros % 1_000_000 == 0 => t.format("%Y-%m-%d %H:%M:%S+00:00").to_string(),
        Some(t) => t.format("%Y-%m-%d %H:%M:%S%.6f+00:00").to_string(),
        None => format!("{micros} microseconds since the epoch"),
    }
}
