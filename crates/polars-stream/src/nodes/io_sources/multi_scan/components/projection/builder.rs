use std::sync::Arc;

use polars_arrow::bitmap::MutableBitmap;
use polars_arrow::datatypes::ArrowSchema;
use polars_core::prelude::{InitHashMaps, PlHashMap, PlHashSet};
use polars_core::scalar::Scalar;
use polars_core::schema::iceberg::{
    IcebergColumn, IcebergColumnType, IcebergSchema, IcebergSchemaRef,
};
use polars_core::schema::{Schema, SchemaRef};
use polars_error::{PolarsResult, polars_err};
use polars_plan::dsl::default_values::IcebergDefaultFieldValues;
use polars_plan::dsl::{
    CastColumnsPolicy, ColumnMapping, FieldSelection, MissingColumnsPolicy, ScanFieldSelection,
};
use polars_utils::format_pl_smallstr;
use polars_utils::pl_str::PlSmallStr;

use crate::nodes::io_sources::multi_scan::components::column_selector::ColumnSelector;
use crate::nodes::io_sources::multi_scan::components::column_selector::builder::{
    ColumnSelectorBuilder, build_iceberg_default_value, collect_partitioned_structs,
};
use crate::nodes::io_sources::multi_scan::components::default_field_values::IcebergDefaultValueProviderRef;
use crate::nodes::io_sources::multi_scan::components::projection::{
    Projection, ProjectionTransform,
};

/// Provides projections for columns that are sourced from the file.
#[derive(Debug, Clone)]
pub enum ProjectionBuilder {
    Plain(SchemaRef),
    Iceberg {
        /// `(output_name, output_dtype)`
        projected_schema: SchemaRef,
        /// `(physical_id, iceberg_column)`
        projected_iceberg_schema: IcebergSchemaRef,
        /// All the table's columns, which the file's fields are mapped against: a field of a
        /// column that is not projected is still the table's, not an extra one.
        full_iceberg_schema: IcebergSchemaRef,
        /// Whether the table has a name mapping, for data files without field IDs. This cannot
        /// be derived from the mapped names in `projected_iceberg_schema`: the mapping may name
        /// none of the projected columns (e.g. only fields dropped from the schema).
        table_has_name_mapping: bool,
        force_name_mapping: bool,
        strict_ids: bool,
        /// Used for filling missing fields.
        default_values: Option<Arc<IcebergDefaultFieldValues>>,
        /// The struct fields read of each projected column, indexed like `projected_schema`;
        /// `None` if every column is read whole. The output dtypes in `projected_schema` are
        /// pruned to them, the columns in `projected_iceberg_schema` are not.
        field_selections: Option<Arc<[FieldSelection]>>,
    },
}

impl ProjectionBuilder {
    /// Returns the full projected schema, keyed by the output name.
    fn projected_schema(&self) -> &SchemaRef {
        match self {
            ProjectionBuilder::Plain(schema) => schema,
            ProjectionBuilder::Iceberg {
                projected_schema, ..
            } => projected_schema,
        }
    }

    /// The IDs of the fields of a file with `file_arrow_schema`, if this reads a table with a
    /// column mapping. They are mapped against all the table's columns, not just the projected
    /// ones: a field of a column that is not projected is not an extra field.
    pub fn file_iceberg_schema(
        &self,
        file_arrow_schema: &ArrowSchema,
    ) -> PolarsResult<Option<IcebergSchema>> {
        let ProjectionBuilder::Iceberg {
            full_iceberg_schema,
            table_has_name_mapping,
            force_name_mapping,
            strict_ids,
            ..
        } = self
        else {
            return Ok(None);
        };

        Ok(Some(if *strict_ids {
            IcebergSchema::from_arrow_schema_with_strict_ids(
                file_arrow_schema,
                full_iceberg_schema,
            )?
        } else if *force_name_mapping {
            IcebergSchema::from_arrow_schema_with_physical_names(
                file_arrow_schema,
                full_iceberg_schema,
            )?
        } else {
            IcebergSchema::from_arrow_schema_with_name_mapping(
                file_arrow_schema,
                full_iceberg_schema,
                *table_has_name_mapping,
            )?
        }))
    }

    /// `field_selection`: the struct fields read of the columns not read whole (see
    /// [`ScanFieldSelection`]), keyed by output name; `projected_schema` has their pruned dtypes.
    pub fn new(
        projected_schema: SchemaRef,
        column_mapping: Option<&ColumnMapping>,
        default_values: Option<Arc<IcebergDefaultFieldValues>>,
        field_selection: Option<&ScanFieldSelection>,
    ) -> Self {
        let (schema, has_name_mapping, force_name_mapping, strict_ids) = match column_mapping {
            Some(ColumnMapping::Delta { schema, by_name }) => {
                (schema, *by_name, *by_name, !*by_name)
            },
            Some(ColumnMapping::Iceberg {
                schema,
                has_name_mapping,
            }) => (schema, *has_name_mapping, false, false),
            None => return ProjectionBuilder::Plain(projected_schema),
        };
        let iceberg_schema = schema;
        let full_iceberg_schema = schema.clone();
        // Note: `projected_schema` is derived from `iceberg_schema` during IR resolution.
        // Many of the assertions below are based on this invariant.
        assert!(projected_schema.len() <= iceberg_schema.len());

        let projected_physical_ids_lookup: PlHashMap<PlSmallStr, u32> = iceberg_schema
            .iter()
            .filter(|(_, col)| projected_schema.contains(&col.name))
            .map(|(key, col)| (col.name.clone(), *key))
            .collect();

        assert_eq!(projected_physical_ids_lookup.len(), projected_schema.len());

        let projected_iceberg_schema: IcebergSchemaRef = Arc::new(
            projected_schema
                .iter()
                .map(|(output_name, output_dtype)| {
                    let physical_id = projected_physical_ids_lookup
                        .get(output_name.as_str())
                        .unwrap();

                    let column = iceberg_schema.get(physical_id).unwrap();

                    let selection =
                        field_selection.map_or(&FieldSelection::All, |s| s.get(output_name));
                    assert_eq!(
                        &selection.prune_dtype(&column.type_.to_polars_dtype()),
                        output_dtype
                    );

                    (*physical_id, column.clone())
                })
                .collect(),
        );

        assert_eq!(projected_iceberg_schema.len(), projected_schema.len());

        let field_selections = field_selection
            .filter(|s| projected_schema.iter_names().any(|n| !s.get(n).is_all()))
            .map(|s| {
                projected_schema
                    .iter_names()
                    .map(|n| s.get(n).clone())
                    .collect()
            });

        Self::Iceberg {
            projected_schema,
            projected_iceberg_schema,
            full_iceberg_schema,
            table_has_name_mapping: has_name_mapping,
            force_name_mapping,
            strict_ids,
            default_values,
            field_selections,
        }
    }

    /// Builds a potentially mapped `Projection` (i.e. one containing renames/casting).
    ///
    /// # Returns
    /// Returns a `Plain` variant if `self` is a `Plain` variant and the `file_schema` is `None`.
    ///
    /// # Panics
    /// * If `self` is the `Iceberg` variant and `file_iceberg_schema` is `None` or `scan_source_idx` is `usize::MAX`.
    pub fn build_projection(
        &self,
        file_schema: Option<&Schema>,
        file_iceberg_schema: Option<&IcebergSchema>,
        cast_columns_policy: CastColumnsPolicy,
        scan_source_idx: usize,
    ) -> PolarsResult<Projection> {
        let selector_builder = ColumnSelectorBuilder {
            cast_columns_policy,
            // This should not be used by `attach_transforms()`.
            missing_columns_policy: MissingColumnsPolicy::Raise,
        };

        Ok(match self {
            Self::Plain(projected_schema) => {
                let Some(file_schema) = file_schema else {
                    return Ok(Projection::Plain(projected_schema.clone()));
                };

                let mut mapping: Option<PlHashMap<usize, ProjectionTransform>> = None;
                let mut missing_columns_mask: Option<MutableBitmap> = None;

                for (index, (projected_name, projected_dtype)) in
                    projected_schema.iter().enumerate()
                {
                    let Some(incoming_dtype) = file_schema.get(projected_name) else {
                        missing_columns_mask
                            .get_or_insert_with(|| {
                                MutableBitmap::from_len_zeroed(projected_schema.len())
                            })
                            .set(index, true);

                        continue;
                    };

                    match selector_builder.attach_transforms(
                        ColumnSelector::Position(0),
                        incoming_dtype,
                        projected_dtype,
                        projected_name,
                    )? {
                        ColumnSelector::Position(0) => {},
                        selector => {
                            mapping
                                .get_or_insert_with(|| {
                                    PlHashMap::with_capacity(projected_schema.len())
                                })
                                .insert(
                                    index,
                                    ProjectionTransform {
                                        source_name: projected_name.clone(),
                                        source_dtype: incoming_dtype.clone(),
                                        transform: selector,
                                    },
                                );
                        },
                    }
                }

                if mapping.is_none() && missing_columns_mask.is_none() {
                    return Ok(Projection::Plain(projected_schema.clone()));
                }

                Projection::Mapped {
                    projected_schema: projected_schema.clone(),
                    mapping: mapping.map(Arc::new),
                    missing_columns_mask: missing_columns_mask.map(|x| x.freeze()),
                    missing_column_defaults: None,
                }
            },

            Self::Iceberg {
                projected_schema,
                projected_iceberg_schema,
                full_iceberg_schema: _,
                table_has_name_mapping: _,
                force_name_mapping: _,
                strict_ids: _,
                default_values,
                field_selections,
            } => (|| {
                let file_iceberg_schema = file_iceberg_schema.ok_or_else(|| {
                    polars_err!(
                        ComputeError:
                        "reader file_arrow_schema() returned None"
                    )
                })?;

                // usize::MAX is used as None.
                assert_ne!(scan_source_idx, usize::MAX);

                let mut mapping: Option<PlHashMap<usize, ProjectionTransform>> = None;
                let mut missing_columns_mask: Option<MutableBitmap> = None;
                let mut missing_column_defaults: Option<PlHashMap<usize, Scalar>> = None;
                let mut partitioned_structs = PlHashSet::new();
                let iceberg_default_value_provider = default_values.as_deref().map(|x| {
                    let provider = IcebergDefaultValueProviderRef::new(x, scan_source_idx);
                    if field_selections.is_none() {
                        return provider;
                    }
                    // Defaults are built for pruned columns: whether a missing struct is valid
                    // depends on partition values of fields that may be pruned away.
                    for column in projected_iceberg_schema.values() {
                        collect_partitioned_structs(provider, column, &mut partitioned_structs);
                    }
                    provider.with_partitioned_structs(&partitioned_structs)
                });

                for (index, (physical_id, output_iceberg_column)) in
                    projected_iceberg_schema.iter().enumerate()
                {
                    let Some(incoming_iceberg_column) = file_iceberg_schema.get(physical_id) else {
                        missing_columns_mask
                            .get_or_insert_with(|| {
                                MutableBitmap::from_len_zeroed(projected_iceberg_schema.len())
                            })
                            .set(index, true);

                        if let Some(iceberg_default_value_provider) = iceberg_default_value_provider
                        {
                            // Of the output dtype: only the selected struct fields.
                            let pruned;
                            let output_column = match field_selections.as_deref() {
                                Some(s) => {
                                    pruned = prune_iceberg_column(output_iceberg_column, &s[index]);
                                    &pruned
                                },
                                None => output_iceberg_column,
                            };
                            if let Some(default) = build_iceberg_default_value(
                                iceberg_default_value_provider,
                                output_column,
                            )? {
                                missing_column_defaults
                                    .get_or_insert_with(|| {
                                        PlHashMap::with_capacity(projected_iceberg_schema.len())
                                    })
                                    .insert(index, default);
                            }
                        }

                        continue;
                    };

                    if let Some(selection) = field_selections
                        .as_deref()
                        .map(|s| &s[index])
                        .filter(|s| !s.is_all())
                    {
                        // The cast policies are checked on the whole column, so that they raise
                        // as when it is read whole.
                        selector_builder.attach_iceberg_transforms(
                            ColumnSelector::Position(0),
                            incoming_iceberg_column,
                            output_iceberg_column,
                            iceberg_default_value_provider,
                        )?;

                        // Only the selected fields are read: map them to the fields of the file
                        // by physical ID, so that each is read once whatever its name.
                        let output_column = prune_iceberg_column(output_iceberg_column, selection);
                        let incoming_column =
                            prune_iceberg_column_by_id(incoming_iceberg_column, &output_column);

                        let transform = selector_builder.attach_iceberg_transforms(
                            ColumnSelector::Position(0),
                            &incoming_column,
                            &output_column,
                            iceberg_default_value_provider,
                        )?;

                        mapping
                            .get_or_insert_with(|| {
                                PlHashMap::with_capacity(projected_iceberg_schema.len())
                            })
                            .insert(
                                index,
                                ProjectionTransform {
                                    source_name: incoming_column.name.clone(),
                                    source_dtype: incoming_column.type_.to_polars_dtype(),
                                    transform,
                                },
                            );
                        continue;
                    }

                    match selector_builder.attach_iceberg_transforms(
                        ColumnSelector::Position(0),
                        incoming_iceberg_column,
                        output_iceberg_column,
                        iceberg_default_value_provider,
                    )? {
                        ColumnSelector::Position(0) => {
                            assert_eq!(incoming_iceberg_column.name, output_iceberg_column.name);
                        },
                        selector => {
                            mapping
                                .get_or_insert_with(|| {
                                    PlHashMap::with_capacity(projected_iceberg_schema.len())
                                })
                                .insert(
                                    index,
                                    ProjectionTransform {
                                        source_name: incoming_iceberg_column.name.clone(),
                                        source_dtype: incoming_iceberg_column
                                            .type_
                                            .to_polars_dtype(),
                                        transform: selector,
                                    },
                                );
                        },
                    }
                }

                PolarsResult::Ok(Projection::Mapped {
                    projected_schema: projected_schema.clone(),
                    mapping: mapping.map(Arc::new),
                    missing_columns_mask: missing_columns_mask.map(|x| x.freeze()),
                    missing_column_defaults: missing_column_defaults.map(Arc::new),
                })
            })()
            .map_err(|e| {
                e.wrap_msg(|msg| format!("failed to resolve Iceberg column mapping: {msg}"))
            })?,
        })
    }

    /// Also projects the `keys` that `self` does not, under names not in `used_names`. Returns the
    /// builder, the name of each key column, and the added columns, or why they cannot be added.
    pub fn with_key_columns(
        &self,
        keys: &IcebergSchema,
        used_names: &PlHashSet<PlSmallStr>,
    ) -> Result<(Self, Vec<PlSmallStr>, SchemaRef), &'static str> {
        let Self::Iceberg {
            projected_schema,
            projected_iceberg_schema,
            full_iceberg_schema,
            table_has_name_mapping,
            force_name_mapping,
            strict_ids,
            default_values,
            field_selections,
        } = self
        else {
            return Err("no iceberg column mapping");
        };

        let mut schema = projected_schema.as_ref().clone();
        let mut iceberg_schema = projected_iceberg_schema.as_ref().clone();
        // A file's fields map against all table columns, so a key the table no longer has
        // is added there too, to get its ID from a data file without field IDs.
        let mut full_schema = full_iceberg_schema.as_ref().clone();
        let mut hidden = Schema::default();
        let mut key_names = Vec::with_capacity(keys.len());

        for (id, key) in keys.iter() {
            if let Some(column) = projected_iceberg_schema.get(id) {
                if column.type_ != key.type_ {
                    return Err("key projected with another type");
                }
                if column.mapped_names != key.mapped_names {
                    return Err("key projected with other mapped names");
                }
                key_names.push(column.name.clone());
                continue;
            }

            let mut name = format_pl_smallstr!("__polars_equality_key_{id}");
            while used_names.contains(&name) || schema.contains(&name) {
                name = format_pl_smallstr!("{name}_");
            }
            let dtype = key.type_.to_polars_dtype();
            schema.insert(name.clone(), dtype.clone());
            hidden.insert(name.clone(), dtype);
            let hidden_column = IcebergColumn {
                name: name.clone(),
                ..key.clone()
            };
            if !full_schema.contains_key(id) {
                full_schema.insert(*id, hidden_column.clone());
            }
            iceberg_schema.insert(*id, hidden_column);
            key_names.push(name);
        }

        if *table_has_name_mapping {
            for (id, key) in keys.iter() {
                if full_schema.iter().any(|(other_id, column)| {
                    other_id != id
                        && column
                            .mapped_names
                            .iter()
                            .any(|n| key.mapped_names.contains(n))
                }) {
                    return Err("key name shared under name mapping");
                }
            }
        }

        let field_selections = field_selections.as_ref().map(|s| {
            s.iter()
                .cloned()
                .chain(hidden.iter_names().map(|_| FieldSelection::All))
                .collect()
        });

        Ok((
            Self::Iceberg {
                projected_schema: Arc::new(schema),
                projected_iceberg_schema: Arc::new(iceberg_schema),
                full_iceberg_schema: Arc::new(full_schema),
                table_has_name_mapping: *table_has_name_mapping,
                force_name_mapping: *force_name_mapping,
                strict_ids: *strict_ids,
                default_values: default_values.clone(),
                field_selections,
            },
            key_names,
            Arc::new(hidden),
        ))
    }

    pub fn num_projections(&self) -> usize {
        self.projected_schema().len()
    }

    pub fn projected_names(&self) -> impl Iterator<Item = &PlSmallStr> {
        self.projected_schema().iter_names()
    }
}

/// `column` with only the struct fields in `selection` (by name).
fn prune_iceberg_column(column: &IcebergColumn, selection: &FieldSelection) -> IcebergColumn {
    use IcebergColumnType as ICT;

    let type_ = match (&column.type_, selection) {
        (ICT::Struct(fields), FieldSelection::Fields(selected)) => ICT::Struct(
            fields
                .iter()
                .filter_map(|(id, field)| {
                    let selection = selected.get(&field.name)?;
                    Some((*id, prune_iceberg_column(field, selection)))
                })
                .collect(),
        ),
        (ICT::List(inner), FieldSelection::Element(element)) => {
            ICT::List(Box::new(prune_iceberg_column(inner, element)))
        },
        (ICT::FixedSizeList(inner, width), FieldSelection::Element(element)) => {
            ICT::FixedSizeList(Box::new(prune_iceberg_column(inner, element)), *width)
        },
        (type_, _) => type_.clone(),
    };

    IcebergColumn {
        type_,
        ..column.clone()
    }
}

/// `incoming` (a column of the file) with only the struct fields `target` (a pruned column of the
/// table) has, matched by physical ID.
fn prune_iceberg_column_by_id(incoming: &IcebergColumn, target: &IcebergColumn) -> IcebergColumn {
    use IcebergColumnType as ICT;

    let type_ = match (&incoming.type_, &target.type_) {
        (ICT::Struct(fields), ICT::Struct(target_fields)) => ICT::Struct(
            fields
                .iter()
                .filter_map(|(id, field)| {
                    let target = target_fields.get(id)?;
                    Some((*id, prune_iceberg_column_by_id(field, target)))
                })
                .collect(),
        ),
        (ICT::List(inner), ICT::List(target)) => {
            ICT::List(Box::new(prune_iceberg_column_by_id(inner, target)))
        },
        (ICT::FixedSizeList(inner, width), ICT::FixedSizeList(target, _)) => {
            ICT::FixedSizeList(Box::new(prune_iceberg_column_by_id(inner, target)), *width)
        },
        (type_, _) => type_.clone(),
    };

    IcebergColumn {
        type_,
        ..incoming.clone()
    }
}

#[cfg(test)]
mod tests {
    use polars_arrow::datatypes::{ArrowDataType as ADT, ArrowSchema, Field as ArrowField};
    use polars_core::prelude::{Column, DataType, Field, IntoColumn, NamedFrom, Series};
    use polars_core::schema::iceberg::IcebergSchema;
    use polars_plan::dsl::CastColumnsPolicy;

    use super::*;

    fn field(name: &str, dtype: ADT, id: u32) -> ArrowField {
        ArrowField::new(name.into(), dtype, true).with_metadata(
            [("PARQUET:field_id".into(), id.to_string().into())]
                .into_iter()
                .collect(),
        )
    }

    fn arrow_schema(fields: Vec<ArrowField>) -> ArrowSchema {
        fields.into_iter().map(|f| (f.name.clone(), f)).collect()
    }

    fn table(fields: Vec<ArrowField>, names: &[(u32, &str)]) -> IcebergSchemaRef {
        let mut schema = IcebergSchema::from_arrow_schema(&arrow_schema(fields)).unwrap();
        schema.apply_name_mapping(
            &names
                .iter()
                .map(|(id, name)| (*id, vec![(*name).into()]))
                .collect(),
        );
        Arc::new(schema)
    }

    fn build(
        table: &IcebergSchemaRef,
        by_name: bool,
        file: &ArrowSchema,
        policy: CastColumnsPolicy,
    ) -> PolarsResult<Projection> {
        let projected_schema: SchemaRef = Arc::new(
            table
                .values()
                .map(|c| Field::new(c.name.clone(), c.type_.to_polars_dtype()))
                .collect(),
        );
        let mapping = ColumnMapping::Delta {
            schema: table.clone(),
            by_name,
        };
        let file_schema = if by_name {
            IcebergSchema::from_arrow_schema_with_physical_names(file, table)?
        } else {
            IcebergSchema::from_arrow_schema_with_strict_ids(file, table)?
        };
        ProjectionBuilder::new(projected_schema, Some(&mapping), None, None).build_projection(
            None,
            Some(&file_schema),
            policy,
            0,
        )
    }

    /// `(source_name, output column)` of the transform at `index`, applied to `input`.
    fn apply(projection: &Projection, index: usize, input: Column) -> (String, Column) {
        let Projection::Mapped {
            mapping: Some(mapping),
            ..
        } = projection
        else {
            panic!("expected a mapped projection");
        };
        let t = &mapping[&index];
        let out = t.transform.select_from_columns(&[input], 2).unwrap();
        (t.source_name.to_string(), out)
    }

    fn two_columns() -> IcebergSchemaRef {
        table(
            vec![field("a", ADT::Int32, 1), field("b", ADT::Int64, 2)],
            &[(1, "phys_a"), (2, "phys_b")],
        )
    }

    #[test]
    fn delta_id_mode_matches_ids_and_ignores_names() {
        let table = two_columns();
        // Names that match the *mapped* names, but with swapped IDs: id mode must go by ID.
        let file = arrow_schema(vec![
            field("phys_a", ADT::Int64, 2),
            field("phys_b", ADT::Int32, 1),
        ]);
        let p = build(&table, false, &file, CastColumnsPolicy::ERROR_ON_MISMATCH).unwrap();

        let a = Series::new("phys_b".into(), [1i32, 2]).into_column();
        let (source, out) = apply(&p, 0, a);
        assert_eq!((source.as_str(), out.name().as_str()), ("phys_b", "a"));
        let b = Series::new("phys_a".into(), [3i64, 4]).into_column();
        let (source, out) = apply(&p, 1, b);
        assert_eq!((source.as_str(), out.name().as_str()), ("phys_a", "b"));
    }

    #[test]
    fn delta_name_mode_maps_unprojected_file_fields_to_table_columns() {
        use crate::nodes::io_sources::multi_scan::components::forbid_extra_columns::ForbidExtraColumns;

        let table = two_columns();
        let file = arrow_schema(vec![
            field("phys_a", ADT::Int32, 1),
            field("phys_b", ADT::Int64, 2),
        ]);
        let mapping = ColumnMapping::Delta {
            schema: table.clone(),
            by_name: true,
        };
        let forbid_extra = ForbidExtraColumns::Iceberg(table.clone());
        for projected in [&["a"][..], &["b"], &["a", "b"]] {
            let projected_schema: SchemaRef = Arc::new(
                table
                    .values()
                    .filter(|c| projected.contains(&c.name.as_str()))
                    .map(|c| Field::new(c.name.clone(), c.type_.to_polars_dtype()))
                    .collect(),
            );
            let builder = ProjectionBuilder::new(projected_schema, Some(&mapping), None, None);
            let file_schema = builder.file_iceberg_schema(&file).unwrap().unwrap();
            // The default extra column policy checks the footer against the whole table.
            forbid_extra
                .check_file_schema(&Schema::default(), Some(&file_schema), "f.parquet")
                .unwrap_or_else(|e| panic!("projection {projected:?}: {e}"));
        }
    }

    #[test]
    fn delta_name_mode_ignores_ids() {
        let table = two_columns();
        // Same IDs as the table, but on the other column: name mode must go by physical name.
        let file = arrow_schema(vec![
            field("phys_b", ADT::Int64, 1),
            field("phys_a", ADT::Int32, 2),
        ]);
        let p = build(&table, true, &file, CastColumnsPolicy::ERROR_ON_MISMATCH).unwrap();

        let a = Series::new("phys_a".into(), [1i32, 2]).into_column();
        let (source, out) = apply(&p, 0, a);
        assert_eq!((source.as_str(), out.name().as_str()), ("phys_a", "a"));
        let b = Series::new("phys_b".into(), [3i64, 4]).into_column();
        let (source, out) = apply(&p, 1, b);
        assert_eq!((source.as_str(), out.name().as_str()), ("phys_b", "b"));
    }

    #[test]
    fn delta_id_mode_absent_id_is_missing() {
        let table = two_columns();
        let file = arrow_schema(vec![field("phys_a", ADT::Int32, 1)]);
        let p = build(&table, false, &file, CastColumnsPolicy::ERROR_ON_MISMATCH).unwrap();
        let Projection::Mapped {
            missing_columns_mask: Some(mask),
            ..
        } = p
        else {
            panic!("expected a missing column");
        };
        assert!(!mask.get_bit(0) && mask.get_bit(1));
    }

    #[test]
    fn delta_type_widening_needs_the_policy() {
        let table = table(vec![field("a", ADT::Float64, 1)], &[(1, "a")]);
        let file = arrow_schema(vec![field("a", ADT::Int32, 1)]);

        build(&table, false, &file, CastColumnsPolicy::ERROR_ON_MISMATCH)
            .expect_err("widening without the policy is a mismatch");

        let policy = CastColumnsPolicy {
            delta_type_widening: true,
            ..CastColumnsPolicy::ERROR_ON_MISMATCH
        };
        let p = build(&table, false, &file, policy).unwrap();
        let input = Series::new("a".into(), [1i32, 2]).into_column();
        let (_, out) = apply(&p, 0, input);
        assert_eq!(out.dtype(), &DataType::Float64);
    }

    #[cfg(feature = "dtype-map")]
    #[test]
    fn delta_map_struct_keys_are_remapped() {
        use polars_core::prelude::{IntoSeries, MapChunked, StructChunked, pack_map_entries};

        let map_dtype = |key: Vec<ArrowField>| {
            let entries = ADT::Struct(vec![
                field("key", ADT::Struct(key), 11),
                field("value", ADT::Int64, 12),
            ]);
            ADT::Map(
                Box::new(ArrowField::new("entries".into(), entries, false)),
                false,
            )
        };
        let table = table(
            vec![field(
                "m",
                map_dtype(vec![
                    field("k1", ADT::Int32, 21),
                    field("k2", ADT::Int32, 22),
                ]),
                10,
            )],
            &[],
        );
        // The key fields renamed and swapped, as column mapping may do to a file.
        let file = arrow_schema(vec![field(
            "m",
            map_dtype(vec![
                field("p2", ADT::Int32, 22),
                field("p1", ADT::Int32, 21),
            ]),
            10,
        )]);
        let p = build(&table, false, &file, CastColumnsPolicy::ERROR_ON_MISMATCH).unwrap();

        let p2 = Series::new("p2".into(), [1i32, 3]);
        let p1 = Series::new("p1".into(), [2i32, 4]);
        let keys = StructChunked::from_series("key".into(), 2, [p2, p1].iter())
            .unwrap()
            .into_series();
        let values = Series::new("value".into(), [10i64, 30]);
        let storage = pack_map_entries(&keys, &values)
            .implode()
            .unwrap()
            .into_series();
        let dtype = DataType::Map(Box::new(keys.dtype().clone()), Box::new(DataType::Int64));
        let map = MapChunked::try_from_storage(dtype, storage)
            .unwrap()
            .into_series()
            .with_name("m".into())
            .into_column();

        let (_, out) = apply(&p, 0, map);
        let keys = out.as_materialized_series().map().unwrap().keys();
        let keys = keys.struct_().unwrap();
        let names: Vec<_> = keys
            .struct_fields()
            .iter()
            .map(|f| f.name().to_string())
            .collect();
        assert_eq!(names, ["k1", "k2"]);
        let k1 = keys.field_by_name("k1").unwrap();
        let k2 = keys.field_by_name("k2").unwrap();
        assert_eq!(k1.i32().unwrap().get(0), Some(2));
        assert_eq!(k2.i32().unwrap().get(0), Some(1));
    }
}
