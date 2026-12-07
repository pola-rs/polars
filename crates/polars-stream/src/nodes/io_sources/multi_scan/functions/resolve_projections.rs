use std::sync::Arc;

use polars_core::schema::{Schema, SchemaRef};
use polars_plan::dsl::ScanFieldSelection;
use polars_plan::plans::hive::HivePartitionsDf;

/// Returns the schema containing columns to project from the file.
///
/// Note: This is used by `lower_ir.rs`.
///
/// # Returns
/// `(ProjectionBuilder, FullFileSchema)`, where `ProjectionBuilder` holds information on
/// the columns to be projected from the file.
pub fn resolve_projections(
    // Final output schema of the MultiScan. Includes e.g. row index, missing columns etc, and the
    // projection is applied.
    final_output_schema: &Schema,
    // Full schema inferred for the file
    file_schema: &SchemaRef,
    // Struct fields selected by projection pushdown. These columns are read with their pruned
    // dtypes from the final output schema.
    field_selection: Option<&ScanFieldSelection>,
    // Hive parts
    hive_parts: &mut Option<HivePartitionsDf>,

    // TODO: One day update IR conversion to avoid attaching these to the file schema :')
    row_index_name: Option<&str>,
    include_file_paths: Option<&str>,
    // Columns the scan computes per file.
    derived_columns: &[&str],
) -> (SchemaRef, SchemaRef) {
    if let Some(hive_parts) = hive_parts.as_mut() {
        *hive_parts = hive_parts.filter_columns(final_output_schema)
    }

    let hive_schema = hive_parts.as_ref().map(|x| x.schema().as_ref());

    // We will assume that aside from hive, there are no duplicate column names with other column
    // adding functions (e.g. row index, include file paths).

    let projected_file_schema: Schema = file_schema
        .iter()
        .filter_map(|(name, dtype)| {
            let in_final = final_output_schema.contains(name);
            let in_hive = hive_schema.is_some_and(|x| x.contains(name));
            let is_row_index_col = row_index_name.is_some_and(|x| name == x);
            let is_file_path_col = include_file_paths.is_some_and(|x| name == x);
            let is_derived_col = derived_columns.contains(&name.as_str());
            (in_final && !(in_hive || is_file_path_col || is_row_index_col || is_derived_col)).then(
                || {
                    let dtype = match field_selection {
                        Some(field_selection) if field_selection.0.contains_key(name) => {
                            final_output_schema.get(name).unwrap()
                        },
                        _ => dtype,
                    };
                    (name.clone(), dtype.clone())
                },
            )
        })
        .collect();

    // Resolve full file schema.
    // TODO: Update IR conversion to avoid attaching row index / file path
    let mut full_file_schema = file_schema.clone();

    if row_index_name.is_some_and(|x| full_file_schema.contains(x)) {
        Arc::make_mut(&mut full_file_schema).shift_remove(row_index_name.unwrap());
    }

    if include_file_paths.is_some_and(|x| full_file_schema.contains(x)) {
        Arc::make_mut(&mut full_file_schema).shift_remove(include_file_paths.unwrap());
    }

    for name in derived_columns {
        if full_file_schema.contains(name) {
            Arc::make_mut(&mut full_file_schema).shift_remove(name);
        }
    }

    (Arc::new(projected_file_schema), full_file_schema)
}
