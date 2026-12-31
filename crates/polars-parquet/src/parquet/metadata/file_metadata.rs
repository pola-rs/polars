use std::cell::LazyCell;
use std::sync::Arc;

use polars_arrow::datatypes::{ArrowSchema, Metadata};
use polars_buffer::Buffer;
use polars_parquet_format::SortingColumn;
use polars_utils::aliases::{InitHashMaps, PlHashMap};
use polars_utils::pl_str::PlSmallStr;

use super::RowGroupMetadata;
use super::column_order::{ColumnOrder, ColumnOrderTag};
use super::compact::{CompactColumnChunk, CompactFileMetaData, CompactRowGroup};
use super::schema_descriptor::SchemaDescriptor;
use crate::arrow::ARROW_SCHEMA_META_KEY;
use crate::arrow::read::schema::read_schema_from_metadata;
use crate::arrow::write::schema_to_metadata_key;
use crate::parquet::encryption::decrypt::{FileDecryptor, decrypt_column_metadata};
use crate::parquet::error::ParquetResult;
use crate::parquet::metadata::get_sort_order;
use crate::parquet::schema::types::{ParquetType, PrimitiveLogicalType};
pub use crate::parquet::thrift_format::KeyValue;

/// Metadata for a Parquet file.
//
// Polars-side representation of a parsed Parquet file footer. Wraps the
// schema descriptor (with column descriptors needed for page deserialisation),
// per-row-group structures, and the footer buffer that backs lazily-resolved
// column-chunk statistics. Built from `CompactFileMetaData` (the hand-written
// decoder's output) via `Self::from_compact`.
//
// Custom `Serialize`/`Deserialize` (in `file_metadata_serde`) emit a pruned
// wire form: schema without `leaves`, stats materialised to owned bytes,
// `footer_buf` reconstructed on deserialize. Cheap enough to ship in IR
// plans for distributed execution.
#[derive(Debug, Clone)]
pub struct FileMetadata {
    /// version of this file.
    pub version: i32,
    /// number of rows in the file.
    pub num_rows: usize,
    /// Max row group height, useful for sharing column materializations.
    pub max_row_group_height: usize,
    /// String message for application that wrote this file.
    ///
    /// This should have the following format:
    /// `<application> version <application version> (build <application build hash>)`.
    ///
    /// ```shell
    /// parquet-mr version 1.8.0 (build 0fda28af84b9746396014ad6a415b90592a98b3b)
    /// ```
    pub created_by: Option<String>,
    /// The row groups of this file
    pub row_groups: Vec<RowGroupMetadata>,
    /// key_value_metadata of this file.
    pub key_value_metadata: Option<Vec<KeyValue>>,
    /// schema descriptor.
    pub schema_descr: SchemaDescriptor,
    /// Column (sort) order used for `min_value` and `max_value` of each leaf column in
    /// this file, one per leaf of `schema_descr` in the same order.
    ///
    /// `None` when the file has no column orders, or not one per leaf; each column then
    /// has the undefined (legacy) column order.
    pub column_orders: Option<Vec<ColumnOrder>>,
    /// Footer bytes that back this file's column-chunk statistics. Stats
    /// `min_value` / `max_value` are stored as `(offset, len)` ranges into
    /// this buffer; pass `&self.footer_buf` to
    /// [`super::ColumnChunkMetadata::statistics`] to materialise them.
    pub footer_buf: Buffer<u8>,
    /// Decryptor to use for files encrypted with Parquet modular encryption
    ///
    /// Not serialized, so is always `None` after deserializing.
    pub(crate) decryptor: Option<Arc<FileDecryptor>>,
}

impl FileMetadata {
    /// Returns the [`SchemaDescriptor`] that describes the schema of this file.
    pub fn schema(&self) -> &SchemaDescriptor {
        &self.schema_descr
    }

    /// Returns the file-level key-value metadata, if present.
    pub fn key_value_metadata(&self) -> &Option<Vec<KeyValue>> {
        &self.key_value_metadata
    }

    /// Returns column order for the `i`th leaf column in this file.
    /// If column orders are not available, returns undefined (legacy) column order.
    pub fn column_order(&self, i: usize) -> ColumnOrder {
        self.column_orders
            .as_ref()
            .and_then(|data| data.get(i).copied())
            .unwrap_or(ColumnOrder::Undefined)
    }

    /// Prune to projected columns, keeping statistics only for predicate
    /// columns.
    ///
    /// Returns a new [`FileMetadata`] containing only:
    /// - top-level schema fields whose name is in `keep_top_level_names`,
    /// - row-group chunks corresponding to those fields' leaves,
    /// - statistics on chunks whose column is in `predicate_top_level_names`.
    ///
    /// `predicate_top_level_names` is treated as a subset of
    /// `keep_top_level_names`; pass `&[]` to drop all stats. `created_by` and
    /// `key_value_metadata` are also dropped (not needed by the read hot
    /// path), except the `ARROW:schema` type hints of the remaining fields;
    /// `column_orders` is kept for the remaining leaves. Sorting columns
    /// are renumbered to the remaining leaves and cut at the first pruned one.
    ///
    /// Metadata for encrypted files is returned unpruned, as decrypting column
    /// chunks relies on each column's position in the full file schema.
    ///
    /// Returns `Err` only when [`RowGroupMetadata::from_compact`] rejects
    /// the rebuilt row group (chunks-vs-leaves desync). Callers can fall
    /// back to unpruned metadata; the unpruned form is always valid.
    ///
    /// TODO: a planner-side pass could pre-evaluate static predicates
    /// against stats and drop fully-skipped row groups, removing stats
    /// from the wire for those cases.
    pub fn pruned(
        &self,
        keep_top_level_names: &[polars_utils::pl_str::PlSmallStr],
        predicate_top_level_names: &[polars_utils::pl_str::PlSmallStr],
    ) -> ParquetResult<Self> {
        if self.decryptor.is_some() {
            return Ok(self.clone());
        }

        // Column name → keep-stats flag. Names not in the map are pruned
        // entirely. O(1) lookup per chunk keeps this scalable to
        // wide-column workloads (10k+ columns × many row groups).
        let mut keep: PlHashMap<&str, bool> = PlHashMap::with_capacity(keep_top_level_names.len());
        keep.extend(keep_top_level_names.iter().map(|n| (n.as_str(), false)));
        // Promotes from false to true if already present.
        keep.extend(predicate_top_level_names.iter().map(|n| (n.as_str(), true)));

        // 1. Filter top-level fields, preserving order from the source schema.
        let pruned_fields: Vec<ParquetType> = self
            .schema_descr
            .fields()
            .iter()
            .filter(|f| keep.contains_key(f.get_field_info().name.as_str()))
            .cloned()
            .collect();

        // 2. Build the pruned SchemaDescriptor (DFS derives leaves Arc).
        let pruned_schema = SchemaDescriptor::new(self.schema_descr.name().into(), pruned_fields);

        // Leaves keep their relative order, so the kept leaves' orders are those of
        // the source leaves under a kept field.
        let column_orders = self.column_orders.as_ref().map(|orders| {
            self.schema_descr
                .columns()
                .iter()
                .zip(orders)
                .filter(|(column, _)| keep.contains_key(column.path_in_schema[0].as_str()))
                .map(|(_, order)| *order)
                .collect::<Vec<_>>()
        });
        debug_assert!(
            column_orders
                .as_ref()
                .is_none_or(|o| o.len() == pruned_schema.columns().len())
        );

        // Sorting columns index the source leaves: map each to its index among the
        // kept leaves, or `None` if pruned. Built only if a row group has any.
        let kept_leaf_idx = LazyCell::new(|| {
            let mut num_kept = 0;
            self.schema_descr
                .columns()
                .iter()
                .map(|column| {
                    keep.contains_key(column.path_in_schema[0].as_str())
                        .then(|| {
                            num_kept += 1;
                            num_kept - 1
                        })
                })
                .collect::<Vec<Option<i32>>>()
        });

        // 3. Per row group: pick chunks whose top-level field is in `keep`, drop
        //    stats from non-predicate columns, and renumber the sorting columns.
        let mut max_row_group_height = 0;
        let row_groups: Vec<RowGroupMetadata> = self
            .row_groups
            .iter()
            .map(|rg| {
                let kept_chunks: Vec<CompactColumnChunk> = rg
                    .parquet_columns()
                    .iter()
                    .filter_map(|c| {
                        let keep_stats = *keep.get(c.descriptor().path_in_schema[0].as_str())?;
                        let mut chunk = c.compact_column_chunk().clone();
                        if !keep_stats && let Some(meta_data) = &mut chunk.meta_data {
                            meta_data.statistics = None;
                        }
                        Some(chunk)
                    })
                    .collect();

                let compact_rg = CompactRowGroup {
                    columns: kept_chunks,
                    total_byte_size: rg.total_byte_size() as i64,
                    num_rows: rg.num_rows() as i64,
                    // Later sorting columns only order the ties of earlier ones, so the
                    // list stops before the first pruned (or out-of-range) one.
                    sorting_columns: rg.sorting_columns().map(|sorting_columns| {
                        sorting_columns
                            .iter()
                            .map_while(|s| {
                                let column_idx = (*kept_leaf_idx.get(s.column_idx as usize)?)?;
                                Some(SortingColumn {
                                    column_idx,
                                    ..s.clone()
                                })
                            })
                            .collect()
                    }),
                };

                let md = RowGroupMetadata::from_compact(&pruned_schema, compact_rg, None)?;
                max_row_group_height = max_row_group_height.max(md.num_rows());
                Ok(md)
            })
            .collect::<ParquetResult<_>>()?;

        Ok(FileMetadata {
            version: self.version,
            num_rows: self.num_rows,
            max_row_group_height,
            created_by: None,
            row_groups,
            key_value_metadata: self.pruned_arrow_schema_hint(&keep),
            schema_descr: pruned_schema,
            column_orders,
            footer_buf: self.footer_buf.clone(),
            decryptor: self.decryptor.clone(),
        })
    }

    /// The `ARROW:schema` entry, cut to the top-level fields in `keep`. Kept whole if it
    /// does not decode.
    fn pruned_arrow_schema_hint(&self, keep: &PlHashMap<&str, bool>) -> Option<Vec<KeyValue>> {
        let entry = (self.key_value_metadata.as_ref()?.iter())
            .find(|kv| kv.key == ARROW_SCHEMA_META_KEY)?;
        let mut metadata = Metadata::from([(
            PlSmallStr::from_static(ARROW_SCHEMA_META_KEY),
            PlSmallStr::from(entry.value.as_deref()?),
        )]);
        let Ok(Some(schema)) = read_schema_from_metadata(&mut metadata) else {
            return Some(vec![entry.clone()]);
        };
        let schema: ArrowSchema = (schema.into_iter())
            .filter(|(name, _)| keep.contains_key(name.as_str()))
            .collect();
        Some(vec![schema_to_metadata_key(&schema)])
    }

    /// Build a `FileMetadata` from a [`CompactFileMetaData`], the output of
    /// the hand-written Thrift decoder. Parses the schema, attaches each
    /// row group's chunks to the schema's descriptors, and stores the
    /// footer buffer at the file level for stats resolution.
    /// If a [`FileDecryptor`] is provided, will also decrypt any encrypted
    /// column chunks.
    ///
    /// Crate-internal: external callers go through
    /// [`crate::parquet::read::deserialize_metadata`] which combines the
    /// hand-written decoder with this constructor.
    pub(crate) fn from_compact(
        compact: CompactFileMetaData,
        decryptor: Option<Arc<FileDecryptor>>,
    ) -> ParquetResult<Self> {
        let CompactFileMetaData {
            version,
            schema,
            unrecognized,
            num_rows,
            mut row_groups,
            key_value_metadata,
            created_by,
            column_orders,
            // Only needed to create the decryptor.
            encryption_algorithm: _,
            footer_signing_key_metadata: _,
            mut footer_buf,
        } = compact;

        let schema_descr = SchemaDescriptor::try_from_thrift(&schema, &unrecognized)?;

        if let Some(decryptor) = &decryptor
            && let Some(buf) =
                decrypt_column_metadata(&mut row_groups, &footer_buf, &schema_descr, decryptor)?
        {
            // Replace footer buffer with one that has had decrypted column metadata appended.
            // All referenced byte ranges point into this new buffer.
            footer_buf = buf;
        }

        if !unrecognized.is_empty() {
            ignore_unrecognized_bounds(&mut row_groups, &schema_descr);
        }

        let mut max_row_group_height = 0;
        let row_groups = row_groups
            .into_iter()
            .enumerate()
            .map(|(row_group_idx, rg)| {
                let decryption = decryptor.as_ref().map(|d| (d, row_group_idx));
                let md = RowGroupMetadata::from_compact(&schema_descr, rg, decryption)?;
                max_row_group_height = max_row_group_height.max(md.num_rows());
                Ok(md)
            })
            .collect::<ParquetResult<_>>()?;

        let column_orders = column_orders.and_then(|o| parse_column_orders(&o, &schema_descr));

        Ok(FileMetadata {
            version,
            num_rows: num_rows.try_into()?,
            max_row_group_height,
            created_by,
            row_groups,
            key_value_metadata,
            schema_descr,
            column_orders,
            footer_buf,
            decryptor,
        })
    }
}

/// Drops the min/max statistics of the leaves whose logical type this reader doesn't
/// recognise, and truncates each row group's sorting columns at the first such leaf: they
/// need not hold for the values it reads, which are only those of the physical type.
fn ignore_unrecognized_bounds(row_groups: &mut [CompactRowGroup], schema_descr: &SchemaDescriptor) {
    let is_unrecognized = |leaf: usize| {
        schema_descr.columns().get(leaf).is_some_and(|column| {
            column.descriptor.primitive_type.logical_type
                == Some(PrimitiveLogicalType::Unrecognized)
        })
    };
    for rg in row_groups {
        for (leaf, chunk) in rg.columns.iter_mut().enumerate() {
            if is_unrecognized(leaf)
                && let Some(stats) = chunk.meta_data.as_mut().and_then(|m| m.statistics.as_mut())
            {
                stats.min_value = None;
                stats.max_value = None;
            }
        }
        // later sorting columns only order the ties of an earlier one
        if let Some(sorting_columns) = &mut rg.sorting_columns
            && let Some(end) = sorting_columns
                .iter()
                .position(|sorting| is_unrecognized(sorting.column_idx as usize))
        {
            sorting_columns.truncate(end);
        }
    }
}

/// Parses [`ColumnOrder`] from Thrift definition. The list must hold one order
/// per leaf column; any other length says nothing about the leaves.
fn parse_column_orders(
    orders: &[ColumnOrderTag],
    schema_descr: &SchemaDescriptor,
) -> Option<Vec<ColumnOrder>> {
    if orders.len() != schema_descr.columns().len() {
        return None;
    }
    Some(
        schema_descr
            .columns()
            .iter()
            .zip(orders.iter())
            .map(|(column, order)| match order {
                ColumnOrderTag::TypeDefined => {
                    let sort_order = get_sort_order(
                        &column.descriptor.primitive_type.logical_type,
                        &column.descriptor.primitive_type.converted_type,
                        &column.descriptor.primitive_type.physical_type,
                    );
                    ColumnOrder::TypeDefinedOrder(sort_order)
                },
                ColumnOrderTag::IEEE754TotalOrder => ColumnOrder::IEEE754TotalOrder,
                ColumnOrderTag::Unsupported => ColumnOrder::Unsupported,
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parquet::compression::Compression;
    use crate::parquet::metadata::SortOrder;
    use crate::parquet::metadata::compact::{CompactColumnMetaData, CompactStatistics};
    use crate::parquet::schema::Repetition;
    use crate::parquet::schema::types::{PhysicalType, PrimitiveLogicalType};

    fn leaf(
        name: &str,
        physical: PhysicalType,
        logical: Option<PrimitiveLogicalType>,
    ) -> ParquetType {
        ParquetType::try_from_primitive(
            name.into(),
            physical,
            Repetition::Optional,
            None,
            logical,
            None,
        )
        .unwrap()
    }

    /// `a: INT32, s: {x: INT32, y: BYTE_ARRAY (String)}, b: INT64`: four leaves.
    fn schema() -> SchemaDescriptor {
        SchemaDescriptor::new(
            "root".into(),
            vec![
                leaf("a", PhysicalType::Int32, None),
                ParquetType::from_group(
                    "s".into(),
                    Repetition::Optional,
                    None,
                    None,
                    vec![
                        leaf("x", PhysicalType::Int32, None),
                        leaf(
                            "y",
                            PhysicalType::ByteArray,
                            Some(PrimitiveLogicalType::String),
                        ),
                    ],
                    None,
                ),
                leaf("b", PhysicalType::Int64, None),
            ],
        )
    }

    fn chunk(statistics: Option<CompactStatistics>) -> CompactColumnChunk {
        CompactColumnChunk {
            meta_data: Some(CompactColumnMetaData {
                codec: Compression::Uncompressed,
                num_values: 3,
                total_uncompressed_size: 0,
                total_compressed_size: 0,
                data_page_offset: 0,
                index_page_offset: None,
                dictionary_page_offset: None,
                statistics,
                bloom_filter_offset: None,
                bloom_filter_length: None,
                dictionary_fallback: None,
                unencoded_byte_array_data_bytes: None,
            }),
            offset_index_offset: None,
            offset_index_length: None,
            column_index_offset: None,
            column_index_length: None,
            crypto: None,
        }
    }

    const ORDERS: [ColumnOrderTag; 4] = [
        ColumnOrderTag::TypeDefined,
        ColumnOrderTag::IEEE754TotalOrder,
        ColumnOrderTag::Unsupported,
        ColumnOrderTag::TypeDefined,
    ];

    /// One row group whose first leaf has a min of `1i32` that is not exact and an
    /// exact max of `2i32`; the other leaves have no statistics.
    fn metadata(orders: Option<&[ColumnOrderTag]>) -> FileMetadata {
        let schema_descr = schema();
        let footer_buf = Buffer::from_vec(
            1i32.to_le_bytes()
                .into_iter()
                .chain(2i32.to_le_bytes())
                .collect(),
        );
        let stats = CompactStatistics {
            null_count: Some(1),
            nan_count: None,
            distinct_count: None,
            max_value: Some(super::super::compact::ByteRange { offset: 4, len: 4 }),
            min_value: Some(super::super::compact::ByteRange { offset: 0, len: 4 }),
            is_max_value_exact: Some(true),
            is_min_value_exact: Some(false),
        };
        let rg = CompactRowGroup {
            columns: vec![chunk(Some(stats)), chunk(None), chunk(None), chunk(None)],
            total_byte_size: 0,
            num_rows: 3,
            sorting_columns: None,
        };
        let row_groups = vec![RowGroupMetadata::from_compact(&schema_descr, rg, None).unwrap()];
        FileMetadata {
            version: 2,
            num_rows: 3,
            max_row_group_height: 3,
            created_by: None,
            row_groups,
            key_value_metadata: None,
            column_orders: orders.and_then(|o| parse_column_orders(o, &schema_descr)),
            schema_descr,
            footer_buf,
            decryptor: None,
        }
    }

    #[test]
    fn column_orders_are_resolved_per_leaf() {
        let md = metadata(Some(&ORDERS));
        assert_eq!(
            md.column_orders.as_deref(),
            Some(
                [
                    ColumnOrder::TypeDefinedOrder(SortOrder::Signed),
                    ColumnOrder::IEEE754TotalOrder,
                    ColumnOrder::Unsupported,
                    ColumnOrder::TypeDefinedOrder(SortOrder::Signed),
                ]
                .as_slice()
            )
        );
        assert_eq!(
            md.column_order(3),
            ColumnOrder::TypeDefinedOrder(SortOrder::Signed)
        );
        assert_eq!(md.column_order(4), ColumnOrder::Undefined);
    }

    #[test]
    fn column_orders_need_one_per_leaf() {
        assert!(metadata(None).column_orders.is_none());
        assert!(metadata(Some(&ORDERS[..3])).column_orders.is_none());
        assert_eq!(
            metadata(Some(&ORDERS[..3])).column_order(0),
            ColumnOrder::Undefined
        );
    }

    #[test]
    fn pruning_keeps_the_orders_of_the_kept_leaves() {
        let md = metadata(Some(&ORDERS));
        let pruned = md.pruned(&["s".into(), "b".into()], &["b".into()]).unwrap();
        let names: Vec<_> = pruned
            .schema_descr
            .columns()
            .iter()
            .map(|c| c.path_in_schema.join("."))
            .collect();
        assert_eq!(names, ["s.x", "s.y", "b"]);
        assert_eq!(
            pruned.column_orders.as_deref(),
            Some(
                [
                    ColumnOrder::IEEE754TotalOrder,
                    ColumnOrder::Unsupported,
                    ColumnOrder::TypeDefinedOrder(SortOrder::Signed),
                ]
                .as_slice()
            )
        );
        assert!(
            md.pruned(&["a".into()], &[])
                .unwrap()
                .column_orders
                .is_some()
        );
        assert!(
            metadata(None)
                .pruned(&["a".into()], &[])
                .unwrap()
                .column_orders
                .is_none()
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serialization_keeps_orders_and_exactness() {
        use crate::parquet::statistics::Statistics;

        let md = metadata(Some(&ORDERS));
        let pruned = md.pruned(&["a".into(), "b".into()], &["a".into()]).unwrap();
        let bytes = polars_utils::pl_serialize::serialize_to_bytes::<_, false>(&pruned).unwrap();
        let back: FileMetadata =
            polars_utils::pl_serialize::deserialize_from_reader::<_, _, false>(bytes.as_slice())
                .unwrap();

        assert_eq!(back.column_orders, pruned.column_orders);
        let chunk = &back.row_groups[0].parquet_columns()[0];
        let Statistics::Int32(stats) = chunk.statistics(&back.footer_buf).unwrap().unwrap() else {
            panic!()
        };
        assert_eq!(stats.null_count, Some(1));
        assert_eq!(stats.min_value, None);
        assert_eq!(stats.max_value, Some(2));
    }
}
