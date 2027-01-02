//! The metadata tables that need only the metadata file. The columns are those of registered
//! catalogs.
use polars_arrow::array::{MapArray, StructArray, Utf8ViewArray};
use polars_arrow::datatypes::{ArrowDataType, Field as ArrowField};
use polars_arrow::offset::OffsetsBuffer;
use polars_catalog::PinnedTable;
use polars_core::prelude::*;
use polars_error::{PolarsResult, polars_err};
use polars_io::cloud::vended::without_secrets;
use polars_utils::aliases::{PlHashMap, PlHashSet};
use serde::Deserialize;
use serde_json::Value;

use crate::MetadataFile;
use crate::name_mapping::{TableMetadata, parse_json};
use crate::table::OnScanFn;
use crate::version::Ref;

#[derive(Default, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct Snapshots {
    snapshots: Option<Vec<Snapshot>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct Snapshot {
    snapshot_id: i64,
    parent_snapshot_id: Option<i64>,
    /// 0 if absent.
    #[serde(default = "initial_sequence_number")]
    sequence_number: Option<i64>,
    timestamp_ms: i64,
    manifest_list: Option<String>,
    schema_id: Option<i32>,
    summary: Option<serde_json::Map<String, Value>>,
}

fn initial_sequence_number() -> Option<i64> {
    Some(0)
}

impl Snapshots {
    fn by_id(&self) -> PlHashMap<i64, &Snapshot> {
        (self.snapshots.iter().flatten())
            .map(|s| (s.snapshot_id, s))
            .collect()
    }
}

/// `None` if `name` is not one of these tables.
pub fn metadata_table_schema(name: &str) -> Option<Schema> {
    let table: TableMetadata = serde_json::from_str("{}").ok()?;
    let frame = build(name, &table, &Snapshots::default(), None).ok()??;
    Some(frame.schema().as_ref().clone())
}

/// As [`metadata_table_schema`]. The metadata of `table` must be loaded.
pub fn metadata_table(
    table: &PinnedTable,
    name: &str,
    on_scan: OnScanFn,
) -> PolarsResult<Option<DataFrame>> {
    let PinnedTable::Iceberg {
        metadata_location,
        metadata,
        has_location,
        ..
    } = table;
    let bytes = metadata
        .get()
        .ok_or_else(|| polars_err!(ComputeError: "the metadata of the table is not loaded"))?;
    let file = MetadataFile::with_bytes(metadata_location.to_string(), metadata.clone());
    let history = TableMetadata::read(&file)?;
    (history.check_required())
        .and_then(|()| history.check_refs())
        .map_err(|e| e.wrap_msg(|msg| format!("{msg}: {metadata_location}")))?;
    let snapshots: Snapshots = parse_json(bytes)?;
    let location = has_location.then_some(metadata_location.as_str());
    if polars_config::config().verbose() {
        eprintln!(
            "iceberg: {metadata_location}: metadata table: {name}, load: catalog, read: host"
        );
    }
    if let Some(table_uuid) = &history.table_uuid {
        on_scan(table_uuid)?;
    }
    build(name, &history, &snapshots, location)
}

fn build(
    name: &str,
    history: &TableMetadata,
    snapshots: &Snapshots,
    location: Option<&str>,
) -> PolarsResult<Option<DataFrame>> {
    Ok(Some(match name {
        "snapshots" => snapshots_table(snapshots)?,
        "history" => history_table(history, snapshots)?,
        "refs" => refs_table(history)?,
        "metadata_log_entries" => metadata_log_table(history, snapshots, location)?,
        _ => return Ok(None),
    }))
}

fn time_ms(name: &str, values: Vec<Option<i64>>) -> PolarsResult<Column> {
    let ca = Int64Chunked::from_iter_options(name.into(), values.into_iter());
    Ok(ca.into_datetime(TimeUnit::Milliseconds, None).into_column())
}

fn snapshots_table(snapshots: &Snapshots) -> PolarsResult<DataFrame> {
    let rows: Vec<&Snapshot> = snapshots.snapshots.iter().flatten().collect();
    let text = |v: &Value| match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        v => Some(v.to_string()),
    };
    let operation: Vec<Option<String>> = (rows.iter())
        .map(|s| s.summary.as_ref()?.get("operation").and_then(text))
        .collect();
    let summary: Vec<Option<StringEntries>> = (rows.iter())
        .map(|s| {
            let summary = s.summary.as_ref()?;
            let entries = summary.iter().filter(|(k, _)| *k != "operation");
            Some(entries.map(|(k, v)| (k.clone(), text(v))).collect())
        })
        .collect();
    let columns = vec![
        time_ms(
            "committed_at",
            rows.iter().map(|s| Some(s.timestamp_ms)).collect(),
        )?,
        Column::new(
            "snapshot_id".into(),
            rows.iter().map(|s| s.snapshot_id).collect::<Vec<_>>(),
        ),
        Column::new(
            "parent_id".into(),
            rows.iter()
                .map(|s| s.parent_snapshot_id)
                .collect::<Vec<_>>(),
        ),
        Column::new("operation".into(), operation),
        Column::new(
            "manifest_list".into(),
            rows.iter()
                .map(|s| s.manifest_list.as_deref().map(without_secrets))
                .collect::<Vec<_>>(),
        ),
        string_map("summary", &summary)?,
    ];
    DataFrame::new(rows.len(), columns)
}

type StringEntries = Vec<(String, Option<String>)>;

/// `List(Struct)` in a build without maps, as Arrow imports.
fn string_map(name: &str, rows: &[Option<StringEntries>]) -> PolarsResult<Column> {
    let entries = rows.iter().flatten().flatten();
    let keys =
        Utf8ViewArray::from_slice_values(entries.clone().map(|(k, _)| k).collect::<Vec<_>>());
    let values = Utf8ViewArray::from_slice(entries.map(|(_, v)| v.as_deref()).collect::<Vec<_>>());
    let fields = vec![
        ArrowField::new("key".into(), ArrowDataType::Utf8View, false),
        ArrowField::new("value".into(), ArrowDataType::Utf8View, true),
    ];
    let length = keys.len();
    let struct_dtype = ArrowDataType::Struct(fields);
    let entries = StructArray::new(
        struct_dtype.clone(),
        length,
        vec![keys.boxed(), values.boxed()],
        None,
    );
    let mut offsets = vec![0i32];
    for row in rows {
        let last = *offsets.last().unwrap();
        offsets.push(last + row.as_ref().map_or(0, |r| r.len() as i32));
    }
    let validity = rows.iter().map(Option::is_some).collect();
    let dtype = ArrowDataType::Map(
        Box::new(ArrowField::new("entries".into(), struct_dtype, false)),
        false,
    );
    let array = MapArray::new(
        dtype,
        OffsetsBuffer::try_from(offsets)?,
        entries.boxed(),
        Some(validity),
    );
    Ok(Series::from_arrow(name.into(), array.boxed())?.into_column())
}

fn history_table(history: &TableMetadata, snapshots: &Snapshots) -> PolarsResult<DataFrame> {
    let snapshots = snapshots.by_id();
    let mut ancestors = PlHashSet::new();
    let mut next = history.current_snapshot_id();
    // A cycle of parents ends at a repeated snapshot.
    while let Some(snapshot) = next.and_then(|id| snapshots.get(&id))
        && ancestors.insert(snapshot.snapshot_id)
    {
        next = snapshot.parent_snapshot_id;
    }
    let rows: Vec<_> = history.snapshot_log.iter().flatten().collect();
    let parent = |id| snapshots.get(&id).and_then(|s| s.parent_snapshot_id);
    let columns = vec![
        time_ms(
            "made_current_at",
            rows.iter().map(|e| Some(e.timestamp_ms)).collect(),
        )?,
        Column::new(
            "snapshot_id".into(),
            rows.iter().map(|e| e.snapshot_id).collect::<Vec<_>>(),
        ),
        Column::new(
            "parent_id".into(),
            rows.iter()
                .map(|e| parent(e.snapshot_id))
                .collect::<Vec<_>>(),
        ),
        Column::new(
            "is_current_ancestor".into(),
            rows.iter()
                .map(|e| ancestors.contains(&e.snapshot_id))
                .collect::<Vec<_>>(),
        ),
    ];
    DataFrame::new(rows.len(), columns)
}

fn refs_table(history: &TableMetadata) -> PolarsResult<DataFrame> {
    let mut rows: Vec<(&str, &Ref)> = (history.refs.iter().flatten())
        .map(|(name, r)| (name.as_str(), r))
        .collect();
    // `refs` is optional: the current snapshot is that of `main`.
    let main;
    if let Some(snapshot_id) = history.current_snapshot_id()
        && !rows.iter().any(|(name, _)| *name == "main")
    {
        main = Ref::branch(snapshot_id);
        rows.push(("main", &main));
    }
    let kinds: Vec<String> = rows.iter().map(|(_, r)| r.kind.to_uppercase()).collect();
    let kind =
        Series::new("type".into(), kinds).cast(&DataType::from_categories(Categories::global()))?;
    let column = |name: &str, values: Vec<Option<i64>>| Column::new(name.into(), values);
    let columns = vec![
        Column::new(
            "name".into(),
            rows.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        ),
        kind.into_column(),
        Column::new(
            "snapshot_id".into(),
            rows.iter().map(|(_, r)| r.snapshot_id).collect::<Vec<_>>(),
        ),
        column(
            "max_reference_age_in_ms",
            rows.iter().map(|(_, r)| r.max_ref_age_ms).collect(),
        ),
        Column::new(
            "min_snapshots_to_keep".into(),
            rows.iter()
                .map(|(_, r)| r.min_snapshots_to_keep)
                .collect::<Vec<_>>(),
        ),
        column(
            "max_snapshot_age_in_ms",
            rows.iter().map(|(_, r)| r.max_snapshot_age_ms).collect(),
        ),
    ];
    DataFrame::new(rows.len(), columns)
}

/// `location` is `None` if the catalog does not name the metadata file.
fn metadata_log_table(
    history: &TableMetadata,
    snapshots: &Snapshots,
    location: Option<&str>,
) -> PolarsResult<DataFrame> {
    let snapshots = snapshots.by_id();
    let get = |id: i64| snapshots.get(&id).copied();
    let log = history.snapshot_log.as_deref().unwrap_or_default();
    let snapshot_at = |ms: i64| {
        let entry = log.iter().rfind(|e| e.timestamp_ms <= ms)?;
        get(entry.snapshot_id)
    };
    let older = history.metadata_log.iter().flatten();
    let mut rows: Vec<_> = (older.clone())
        .map(|e| {
            (
                Some(e.timestamp_ms),
                Some(without_secrets(&e.metadata_file)),
            )
        })
        .collect();
    let mut latest: Vec<_> = older.map(|e| snapshot_at(e.timestamp_ms)).collect();
    rows.push((history.last_updated_ms, location.map(str::to_string)));
    latest.push(history.current_snapshot_id().and_then(get));
    let columns = vec![
        time_ms("timestamp", rows.iter().map(|r| r.0).collect())?,
        Column::new(
            "file".into(),
            rows.iter().map(|r| r.1.as_deref()).collect::<Vec<_>>(),
        ),
        Column::new(
            "latest_snapshot_id".into(),
            latest
                .iter()
                .map(|s| s.map(|s| s.snapshot_id))
                .collect::<Vec<_>>(),
        ),
        Column::new(
            "latest_schema_id".into(),
            latest
                .iter()
                .map(|s| s.and_then(|s| s.schema_id))
                .collect::<Vec<_>>(),
        ),
        Column::new(
            "latest_sequence_number".into(),
            latest
                .iter()
                .map(|s| s.and_then(|s| s.sequence_number))
                .collect::<Vec<_>>(),
        ),
    ];
    DataFrame::new(rows.len(), columns)
}
