//! The snapshot that a version of a table reads, chosen as `_time_travel.py` chooses it for
//! tables that PyIceberg loads.
use bytes::Bytes;
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_err};
use polars_plan::dsl::TableVersion;
use polars_utils::aliases::PlHashMap;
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
    parent_snapshot_id: Option<i64>,
    timestamp_ms: Option<i64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct Ref {
    pub(crate) snapshot_id: i64,
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) max_ref_age_ms: Option<i64>,
    pub(crate) min_snapshots_to_keep: Option<i32>,
    pub(crate) max_snapshot_age_ms: Option<i64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct MetadataLogEntry {
    pub(crate) metadata_file: String,
    pub(crate) timestamp_ms: i64,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct SnapshotLogEntry {
    pub(crate) snapshot_id: i64,
    pub(crate) timestamp_ms: i64,
}

impl Ref {
    pub(crate) fn branch(snapshot_id: i64) -> Self {
        Self {
            snapshot_id,
            kind: "branch".to_owned(),
            max_ref_age_ms: None,
            min_snapshots_to_keep: None,
            max_snapshot_age_ms: None,
        }
    }
}

impl TableMetadata {
    fn v1_schema_id(&self) -> Option<i32> {
        let schema = self.schema.as_ref()?;
        let SchemaId { schema_id } = serde_json::from_str(schema.get()).ok()?;
        schema_id
    }

    pub(crate) fn current_snapshot_id(&self) -> Option<i64> {
        self.current_snapshot_id.filter(|id| *id != -1)
    }

    fn has_snapshot(&self, id: i64) -> bool {
        self.snapshots.iter().flatten().any(|s| s.snapshot_id == id)
    }

    /// An error without a supported format version, or without a required field that the host reads.
    pub(crate) fn check_required(&self) -> PolarsResult<()> {
        if let Some(version) = self.format_version.filter(|v| !matches!(v, 1..=3)) {
            polars_bail!(ComputeError: "unsupported Iceberg table format version {version}");
        }
        let has_schemas = self.schemas.as_ref().is_some_and(|s| !s.is_empty())
            || (self.format_version == Some(1) && self.schema.is_some());
        let fields = [
            ("format-version", self.format_version.is_some()),
            ("location", self.location.is_some()),
            ("last-updated-ms", self.last_updated_ms.is_some()),
            ("last-column-id", self.last_column_id.is_some()),
            ("schemas", has_schemas),
        ];
        match fields.iter().find(|(_, is_present)| !is_present) {
            None => Ok(()),
            Some((name, _)) => Err(
                polars_err!(ComputeError: "invalid Iceberg table metadata: missing field `{name}`"),
            ),
        }
    }

    /// Whether this metadata file was current at `stamp`: the log's time, the required fields, and
    /// its current snapshot listed.
    fn is_logged_as(&self, table: &TableMetadata, stamp: i64) -> bool {
        let uuid = |h: &TableMetadata| {
            (h.table_uuid.as_deref()).and_then(|u| uuid::Uuid::parse_str(u).ok())
        };
        self.check_required().is_ok()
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
/// `read` reads an older metadata file of the table, which a time can need.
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

/// The snapshot current on the main branch at `micros`, by the snapshot log. Where entries may be
/// missing, the log of the metadata file current at that time is compared.
fn as_of(
    history: &TableMetadata,
    location: &str,
    micros: i64,
    read: impl FnOnce(&str) -> HostResult<Bytes>,
) -> HostResult<i64> {
    let snapshots: PlHashMap<i64, &SnapshotEntry> = (history.snapshots.iter().flatten())
        .map(|s| (s.snapshot_id, s))
        .collect();
    if snapshots.is_empty() {
        return invalid("iceberg table has no snapshots".to_owned());
    }
    let at_or_before = |ms: i64| (ms as i128) * 1000 <= micros as i128;
    let unavailable = format!("iceberg table history at {} is not available", at(micros));
    let expired = |id: i64| {
        invalid(format!(
            "{unavailable}: snapshot {id}, current then, has expired"
        ))
    };

    let log = history.snapshot_log.as_deref().unwrap_or_default();
    if log.is_empty() {
        return invalid(format!("{unavailable}: the table has no snapshot log"));
    }
    let Some(i) = log.iter().rposition(|e| at_or_before(e.timestamp_ms)) else {
        return invalid(format!(
            "iceberg table has no snapshot at or before {} in its snapshot log",
            at(micros)
        ));
    };
    let found = &log[i];
    if !snapshots.contains_key(&found.snapshot_id) {
        return expired(found.snapshot_id);
    }
    let Some(next) = log.get(i + 1) else {
        if history.current_snapshot_id() != Some(found.snapshot_id) {
            return invalid(format!(
                "{unavailable}: the last entry of its snapshot log is not the current snapshot"
            ));
        }
        return Ok(found.snapshot_id);
    };
    // An expiry can leave a gap in the log (apache/iceberg-python#4185). There is none if the next
    // snapshot was made current when it was made, on top of `found`.
    let next_snapshot = (snapshots.get(&next.snapshot_id).copied())
        .filter(|s| s.timestamp_ms == Some(next.timestamp_ms));
    let ancestors = std::iter::successors(next_snapshot, |s| {
        snapshots.get(&s.parent_snapshot_id?).copied()
    });
    if (ancestors.skip(1).take(snapshots.len())).any(|s| s.snapshot_id == found.snapshot_id) {
        return Ok(found.snapshot_id);
    }

    let mut files: Vec<(&str, i64)> = (history.metadata_log.iter().flatten())
        .map(|e| (e.metadata_file.as_str(), e.timestamp_ms))
        .collect();
    files.push((location, history.last_updated_ms.unwrap_or(i64::MIN)));
    let Some(i) = files.iter().rposition(|(_, ms)| at_or_before(*ms)) else {
        return invalid(format!(
            "{unavailable}: its oldest recorded metadata file is from {} (see the table property \
            `write.metadata.previous-versions-max`)",
            at(files[0].1.saturating_mul(1000))
        ));
    };
    if files[..i].iter().any(|(_, ms)| !at_or_before(*ms)) {
        return invalid(format!(
            "{unavailable}: the commit times in its metadata log are out of order"
        ));
    }

    let (file, stamp) = files[i];
    let older;
    let then = if i + 1 == files.len() {
        history
    } else {
        let shown = without_query(file);
        if polars_config::config().verbose() {
            eprintln!(
                "iceberg: the table history at {} is checked in an older metadata file: {shown}",
                at(micros)
            );
        }
        older = read(file)
            .and_then(|bytes| Ok(parse_json::<TableMetadata>(&bytes)?))
            .map_err(|e| {
                let e = e.into_polars();
                let is_io = matches!(e, PolarsError::IO { .. });
                let reason = match e {
                    e if shown == file => e.to_string(),
                    // The text of the storage error has the whole URL.
                    PolarsError::IO { error, .. } => error.kind().to_string(),
                    _ => "invalid file or address".to_owned(),
                };
                let msg =
                    format!("{unavailable}: metadata file {shown} could not be read ({reason})");
                match is_io {
                    true => HostError::UnreadableVersion(msg),
                    false => HostError::InvalidInput(msg),
                }
            })?;
        // A table without a UUID can't tell its files from those of another table.
        if !older.is_logged_as(history, stamp) {
            return invalid(format!(
                "{unavailable}: metadata file {shown} does not match its log entry"
            ));
        }
        &older
    };
    let log = then.snapshot_log.as_deref().unwrap_or_default();
    match log.iter().rfind(|e| at_or_before(e.timestamp_ms)) {
        // The file is older than `found`: a server can stamp files later than snapshots.
        _ if !log.contains(found) => Ok(found.snapshot_id),
        Some(last) if last != found => expired(last.snapshot_id),
        _ if then.current_snapshot_id().is_none() => {
            invalid(format!("{unavailable}: the table was empty then"))
        },
        _ => Ok(found.snapshot_id),
    }
}

/// An HTTP(S) URL without its query and fragment, which may hold a signature. Another location is
/// unchanged: its path can contain `?`.
pub(crate) fn without_query(location: &str) -> &str {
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
