use std::borrow::Cow;

use polars_core::prelude::{ArrowSchema, Column, DataFrame, DataType, IDX_DTYPE, Series};
use polars_core::schema::{SchemaExt, SchemaNamesAndDtypes};
use polars_error::{PolarsResult, polars_bail};
use polars_schema::Schema;

use crate::RowIndex;
use crate::hive::materialize_hive_partitions;
use crate::utils::apply_projection;

pub fn materialize_empty_df(
    projection: Option<&[usize]>,
    reader_schema: &ArrowSchema,
    hive_partition_columns: Option<&[Series]>,
    row_index: Option<&RowIndex>,
) -> PolarsResult<DataFrame> {
    let schema = if let Some(projection) = projection {
        Cow::Owned(apply_projection(reader_schema, projection)?)
    } else {
        Cow::Borrowed(reader_schema)
    };
    let mut df = DataFrame::empty_with_schema(&Schema::from_arrow_schema(&schema)?);

    if let Some(row_index) = row_index {
        df.insert_column(0, Column::new_empty(row_index.name.clone(), &IDX_DTYPE))
            .unwrap();
    }

    materialize_hive_partitions(&mut df, reader_schema, hive_partition_columns);

    Ok(df)
}

pub(super) fn projected_arrow_schema_to_projection_indices(
    schema: &ArrowSchema,
    projected_arrow_schema: &ArrowSchema,
) -> PolarsResult<Option<Vec<usize>>> {
    let mut projection_indices = Vec::with_capacity(projected_arrow_schema.len());
    let mut is_full_ordered_projection = projected_arrow_schema.len() == schema.len();

    for (i, field) in projected_arrow_schema.iter_values().enumerate() {
        let dtype = {
            let Some((idx, _, field)) = schema.get_full(&field.name) else {
                polars_bail!(ColumnNotFound: "did not find column in file: {}", field.name)
            };

            projection_indices.push(idx);
            is_full_ordered_projection &= idx == i;

            DataType::from_arrow_field(field)?
        };
        let expected_dtype = DataType::from_arrow_field(field)?;

        if dtype.clone() != expected_dtype {
            polars_bail!(
                mismatch,
                col = &field.name,
                expected = expected_dtype,
                found = dtype
            );
        }
    }

    Ok((!is_full_ordered_projection).then_some(projection_indices))
}

/// Utility to ensure the dtype of the column in `current_schema` matches the dtype in `schema` if
/// that column exists in `schema`.
pub fn ensure_matching_dtypes_if_found(
    schema: &ArrowSchema,
    current_schema: &ArrowSchema,
) -> PolarsResult<()> {
    current_schema
        .iter_names_and_dtypes()
        .try_for_each(|(name, dtype)| {
            if let Some(field) = schema.get(name) {
                if dtype != &field.dtype {
                    // Check again with timezone normalization
                    // TODO: Add an ArrowDtype eq wrapper?
                    let lhs = DataType::from_arrow_dtype(dtype)?;
                    let rhs = DataType::from_arrow_field(field)?;

                    if lhs != rhs {
                        polars_bail!(
                            SchemaMismatch:
                            "dtypes differ for column {}: {:?} != {:?}"
                            , name, dtype, &field.dtype
                        );
                    }
                }
            }
            Ok(())
        })
}

/// Resolve duplicate keys in every `Map` nested inside a decoded parquet column.
///
/// The parquet spec allows a `MAP` to contain duplicate keys, but the Polars `Map` dtype does not,
/// so each reader has to canonicalize.
pub fn canonicalize_parquet_maps(series: &mut Series) -> PolarsResult<()> {
    if let Some(canonicalized) = series.canonicalize_maps()? {
        *series = canonicalized;
    }
    Ok(())
}
