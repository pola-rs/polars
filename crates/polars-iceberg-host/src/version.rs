//! The snapshot that a version of a table reads, chosen as `_time_travel.py` chooses it for
//! tables that PyIceberg loads.
use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_plan::dsl::TableVersion;
use serde::Deserialize;

use crate::name_mapping::TableMetadata;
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

#[derive(Deserialize)]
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

    /// An error if the current snapshot or a reference is not valid, as in a read of the table.
    pub(crate) fn check_refs(&self) -> PolarsResult<()> {
        let current = self.current_snapshot_id();
        let refs = || self.refs.iter().flatten();
        if let Some(id) = current.filter(|id| !self.has_snapshot(*id)) {
            polars_bail!(ComputeError: "invalid Iceberg table metadata: current snapshot {id} not found");
        }
        if let Some((_, main)) = refs().find(|(name, _)| *name == "main")
            && Some(main.snapshot_id) != current
        {
            polars_bail!(
                ComputeError: "invalid Iceberg table metadata: snapshot {} of branch main is not the current snapshot",
                main.snapshot_id
            );
        }
        if let Some((name, _)) = refs().find(|(_, r)| !matches!(r.kind.as_str(), "branch" | "tag"))
        {
            polars_bail!(ComputeError: "invalid Iceberg table metadata: '{name}' is not a branch or tag");
        }
        Ok(())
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

/// The snapshot and schema that `version` reads.
pub(crate) fn pin(history: &TableMetadata, version: &TableVersion) -> HostResult<Pin> {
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
        TableVersion::Timestamp(micros) => as_of(history, *micros)?,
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

/// The snapshot current on the main branch at `micros`: that of the last entry of the snapshot log
/// at or before then.
fn as_of(history: &TableMetadata, micros: i64) -> HostResult<i64> {
    if history.snapshots.iter().flatten().next().is_none() {
        return invalid("iceberg table has no snapshots".to_owned());
    }
    let unavailable = format!("iceberg table history at {} is not available", at(micros));
    let log = history.snapshot_log.as_deref().unwrap_or_default();
    if log.is_empty() {
        return invalid(format!("{unavailable}: the table has no snapshot log"));
    }
    let Some(entry) = (log.iter()).rfind(|e| (e.timestamp_ms as i128) * 1000 <= micros as i128)
    else {
        return invalid(format!(
            "iceberg table has no snapshot at or before {} in its snapshot log",
            at(micros)
        ));
    };
    let id = entry.snapshot_id;
    if !history.has_snapshot(id) {
        return invalid(format!(
            "{unavailable}: snapshot {id}, current then, has expired"
        ));
    }
    Ok(id)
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
