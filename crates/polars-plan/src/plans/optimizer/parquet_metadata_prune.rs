//! Prune `FileScanIR::Parquet`'s pre-decoded `metadata_per_source` to
//! projected + predicate columns.
//!
//! Runs at the end of the optimizer pipeline, after projection and predicate
//! pushdown have resolved each scan's projection / predicate. Walks the IR
//! arena and replaces each entry via `FileMetadata::pruned`.
//!
//! Gated on `POLARS_PRUNE_PARQUET_METADATA=1` (default off; single-node
//! execution gets no benefit since metadata never crosses a wire).

#[cfg(feature = "parquet")]
use std::sync::Arc;

#[cfg(feature = "parquet")]
use polars_io::parquet::metadata::FileMetadataRef;
#[cfg(feature = "parquet")]
use polars_utils::aliases::{PlIndexMap, PlIndexSet};
use polars_utils::arena::{Arena, Node};
#[cfg(feature = "parquet")]
use polars_utils::pl_str::PlSmallStr;
#[cfg(feature = "parquet")]
use polars_utils::unitvec;

#[cfg(feature = "parquet")]
use crate::dsl::deletion::DeletionFilesList;
use crate::dsl::{ColumnMapping, ExtraColumnsPolicy, FileScanIR};
#[cfg(feature = "parquet")]
use crate::plans::AExpr;
use crate::plans::IR;
#[cfg(feature = "parquet")]
use crate::utils::aexpr_to_leaf_names_iter;

#[cfg(feature = "parquet")]
pub(super) fn prune_parquet_metadata(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
) {
    // Gate on env var; default off (single-node has no benefit).
    if !polars_config::config().prune_parquet_metadata() {
        return;
    }

    let mut stack = unitvec![root];

    while let Some(node) = stack.pop() {
        ir_arena.get(node).copy_inputs(&mut stack);

        let IR::Scan {
            scan_type,
            unified_scan_args,
            predicate,
            ..
        } = ir_arena.get_mut(node)
        else {
            continue;
        };

        // Variant check first: skip the projection/predicate work entirely
        // for non-Parquet scans (CSV, IPC, NDJson, Python, Anonymous).
        let FileScanIR::Parquet {
            metadata_per_source,
            ..
        } = scan_type.as_mut()
        else {
            continue;
        };

        // Mapped scans with extra_columns='raise' need the full schema.
        if unified_scan_args.column_mapping.is_some()
            && unified_scan_args.extra_columns_policy == ExtraColumnsPolicy::Raise
        {
            continue;
        }

        let Some(projection) = unified_scan_args.projection.clone() else {
            continue;
        };

        // Predicate cols are a subset of the projection by this point:
        // projection pushdown adds predicate-referenced cols to the scan
        // (else the pushed-down predicate would `ColumnNotFound` at execute).
        let predicate_cols: Vec<PlSmallStr> = predicate
            .as_ref()
            .map(|pred_ir| {
                aexpr_to_leaf_names_iter(pred_ir.node(), expr_arena)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        // Renamed columns have different file names: prune by Iceberg field ID instead.
        let field_ids = match &unified_scan_args.column_mapping {
            None => None,
            Some(ColumnMapping::Iceberg { schema, .. }) => {
                let name_to_id: PlIndexMap<&str, u32> = schema
                    .iter()
                    .map(|(id, c)| (c.name.as_str(), *id))
                    .collect();
                let resolve = |names: &[PlSmallStr]| -> PlIndexSet<u32> {
                    names
                        .iter()
                        .filter_map(|n| name_to_id.get(n.as_str()).copied())
                        .collect()
                };
                let mut keep_ids = resolve(&projection);
                // The reader also reads the equality delete keys.
                if let Some(DeletionFilesList::Iceberg(deletes)) = &unified_scan_args.deletion_files
                {
                    keep_ids.extend(
                        deletes
                            .equality_groups
                            .iter()
                            .flat_map(|g| g.key_schema.iter().map(|(id, _)| *id)),
                    );
                }
                Some((keep_ids, resolve(&predicate_cols)))
            },
        };

        // Pruning failure (chunks-vs-leaves desync inside `from_compact`) is
        // recoverable; fall back to unpruned metadata so the query still runs.
        // The wire form just stays larger for this entry. Swap-only-if-smaller
        // (leaf count) avoids allocating a new inner Arc when nothing changed.
        let prune_one = |m: &FileMetadataRef| -> FileMetadataRef {
            let pruned = match &field_ids {
                None if keeps_every_field(&m.schema_descr, &projection) => return m.clone(),
                None => m.pruned(&projection, &predicate_cols),
                Some((keep_ids, predicate_ids)) => {
                    // No field IDs (e.g. `add_files`): leave unpruned.
                    let Some((keep, predicate_names)) =
                        names_for_field_ids(&m.schema_descr, keep_ids, predicate_ids)
                    else {
                        return m.clone();
                    };
                    if keeps_every_field(&m.schema_descr, &keep) {
                        return m.clone();
                    }
                    m.pruned(&keep, &predicate_names)
                },
            };

            pruned
                .ok()
                .filter(|p| p.schema_descr.columns().len() < m.schema_descr.columns().len())
                .map(Arc::new)
                .unwrap_or_else(|| m.clone())
        };

        *metadata_per_source = metadata_per_source.map_footers(prune_one);
    }
}

/// Whether `names` holds every top-level field, so pruning would keep all columns.
#[cfg(feature = "parquet")]
fn keeps_every_field(
    schema_descr: &polars_parquet::parquet::metadata::SchemaDescriptor,
    names: &[PlSmallStr],
) -> bool {
    let fields = schema_descr.fields();
    names.len() >= fields.len() && {
        let names: PlIndexSet<&str> = names.iter().map(|n| n.as_str()).collect();
        fields
            .iter()
            .all(|f| names.contains(f.get_field_info().name.as_str()))
    }
}

/// Top-level column names of `keep_ids` and `predicate_ids`.
/// `None` if a top-level field has no field ID.
#[cfg(feature = "parquet")]
fn names_for_field_ids(
    schema_descr: &polars_parquet::parquet::metadata::SchemaDescriptor,
    keep_ids: &PlIndexSet<u32>,
    predicate_ids: &PlIndexSet<u32>,
) -> Option<(Vec<PlSmallStr>, Vec<PlSmallStr>)> {
    let (mut keep, mut predicate) = (vec![], vec![]);
    for f in schema_descr.fields() {
        let info = f.get_field_info();
        let Ok(id) = u32::try_from(info.id?) else {
            continue;
        };
        if keep_ids.contains(&id) {
            keep.push(info.name.clone());
        }
        if predicate_ids.contains(&id) {
            predicate.push(info.name.clone());
        }
    }
    Some((keep, predicate))
}

#[cfg(all(test, feature = "parquet"))]
mod tests {
    use polars_parquet::parquet::metadata::SchemaDescriptor;
    use polars_parquet::parquet::schema::Repetition;
    use polars_parquet::parquet::schema::types::{ParquetType, PhysicalType};
    use polars_utils::aliases::PlIndexSet;

    use super::names_for_field_ids;

    fn leaf(name: &str, id: Option<i32>) -> ParquetType {
        ParquetType::try_from_primitive(
            name.into(),
            PhysicalType::Int32,
            Repetition::Optional,
            None,
            None,
            id,
        )
        .unwrap()
    }

    fn schema(ids: &[Option<i32>]) -> SchemaDescriptor {
        let fields = ["a", "b", "c"]
            .into_iter()
            .zip(ids)
            .map(|(n, id)| leaf(n, *id))
            .collect();
        SchemaDescriptor::new("root".into(), fields)
    }

    fn ids(ids: &[u32]) -> PlIndexSet<u32> {
        ids.iter().copied().collect()
    }

    #[test]
    fn test_names_for_field_ids() {
        let s = schema(&[Some(1), Some(2), Some(3)]);
        let (keep, predicate) = names_for_field_ids(&s, &ids(&[3, 1]), &ids(&[2])).unwrap();
        assert_eq!(keep, ["a", "c"]);
        assert_eq!(predicate, ["b"]);
        // IDs not in the file are dropped.
        let (keep, predicate) = names_for_field_ids(&s, &ids(&[1, 4]), &ids(&[5])).unwrap();
        assert_eq!(keep, ["a"]);
        assert!(predicate.is_empty());
    }

    #[test]
    fn test_names_for_field_ids_missing_ids() {
        let none = ids(&[]);
        assert_eq!(
            names_for_field_ids(&schema(&[None; 3]), &ids(&[1]), &none),
            None
        );
        let s = schema(&[Some(1), None, Some(3)]);
        assert_eq!(names_for_field_ids(&s, &ids(&[1]), &none), None);
    }
}

#[cfg(not(feature = "parquet"))]
pub(super) fn prune_parquet_metadata(
    _root: Node,
    _ir_arena: &mut Arena<IR>,
    _expr_arena: &Arena<crate::plans::AExpr>,
) {
    // No-op when parquet feature is disabled.
}
