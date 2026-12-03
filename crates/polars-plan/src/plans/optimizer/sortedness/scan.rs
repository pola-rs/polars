//! The facts of a scan about the order of its rows: those a single Parquet file states in its
//! footer (see `polars_io::parquet::sortedness`).
//!
//! Multi-file scans and scans with hive partitions give no facts: the order across files is not
//! known from one footer. That is the place to extend (file order following a key, partition
//! columns constant per file).

#[cfg(feature = "parquet")]
use polars_core::prelude::DataType;
#[cfg(feature = "parquet")]
use polars_core::schema::{Schema, SchemaExt};
#[cfg(feature = "parquet")]
use polars_parquet::parquet::metadata::StatOrder;
use polars_utils::pl_str::PlSmallStr;

use super::{ColOrder, Constant, IRSorted, OrderKind};
use crate::dsl::{FileScanIR, ScanSources, UnifiedScanArgs};
use crate::plans::FileInfo;

/// The facts of an `IR::Scan`, all inferred (the user didn't state them).
///
/// Only a scan that keeps its rows in the order of the file has order facts: when `maintain_order`
/// is cleared the scan may read row groups or files out of order, and any fact about the order
/// would be wrong. Constants don't depend on the order, so they hold in any case.
pub(super) fn scan_sortedness(
    sources: &ScanSources,
    file_info: &FileInfo,
    hive_parts: bool,
    output_schema: Option<&polars_core::schema::SchemaRef>,
    scan_type: &FileScanIR,
    unified_scan_args: &UnifiedScanArgs,
    maintain_order: bool,
) -> Option<IRSorted> {
    #[cfg(feature = "parquet")]
    {
        let FileScanIR::Parquet {
            metadata_per_source,
            options,
            ..
        } = scan_type
        else {
            return None;
        };
        // One file, no hive partitions, no renamed columns.
        if sources.len() != 1 || hive_parts || unified_scan_args.column_mapping.is_some() {
            return None;
        }
        let md = metadata_per_source.first_metadata()?;
        // The footer is pruned (and then states nothing) once the plan is final: don't use facts
        // that lowering won't find.
        if polars_config::config().prune_parquet_metadata() {
            return None;
        }
        let footer_facts = polars_io::parquet::sortedness::footer_sortedness(md)?;
        let facts = &footer_facts.sortedness;

        let schema = output_schema.unwrap_or(&file_info.schema);
        let present = |c: &str| schema.contains(c);

        // A schema given by the user can read a column as another dtype than the file's (a
        // downcast merges values, runs and ties). The footer's facts about order and runs hold for
        // the file's own values: only for columns read as the file has them.
        let file_schema = match &options.schema {
            Some(_) => Some(Schema::from_arrow_schema(
                &polars_parquet::read::infer_schema(md).ok()?,
            )),
            None => None,
        };
        let as_in_file = |c: &str| {
            file_schema
                .as_ref()
                .is_none_or(|file| file.get(c).is_some() && file.get(c) == schema.get(c))
        };

        let mut list = Vec::new();
        if maintain_order {
            for (i, s) in facts.sorted.iter().enumerate() {
                // The keys after the first that is not as in the file are only ordered within
                // runs of it.
                if !present(&s.column) || !as_in_file(&s.column) {
                    break;
                }
                // Statistics order the physical values: the column read must order as they do.
                if let Some(orders) = &footer_facts.orders {
                    let ordered = schema
                        .get(&s.column)
                        .zip(orders.get(i))
                        .is_some_and(|(dtype, order)| read_dtype_follows(dtype, *order));
                    if !ordered {
                        break;
                    }
                }
                let kind = if s.descending {
                    OrderKind::Desc
                } else {
                    OrderKind::Asc
                };
                list.push(
                    ColOrder::new(
                        PlSmallStr::from(s.column.as_str()),
                        kind,
                        Some(!s.nulls_first),
                    )
                    .inferred(),
                );
            }
        }
        let mut sorted = IRSorted::from_list(list).with_constants(
            facts
                .constant
                .iter()
                .filter(|c| present(c))
                .map(|c| Constant::new(PlSmallStr::from(c.as_str()), false)),
        );
        // A run of equal keys may cross a row group: it is only contiguous if the rows are read
        // in the order of the file.
        if maintain_order {
            for set in &facts.parted {
                if set.iter().all(|c| present(c) && as_in_file(c)) {
                    sorted = sorted.with_parted_set(
                        set.iter().map(|c| PlSmallStr::from(c.as_str())).collect(),
                        false,
                    );
                }
            }
        }
        sorted.non_empty()
    }
    #[cfg(not(feature = "parquet"))]
    {
        let _ = (
            sources,
            file_info,
            hive_parts,
            output_schema,
            scan_type,
            unified_scan_args,
            maintain_order,
        );
        None
    }
}

/// Does a column of this dtype order as the values whose statistics ordered them? Not so for an
/// `Enum` (it orders by category index), for an unsigned dtype read from signed values, or for
/// any dtype not listed.
#[cfg(feature = "parquet")]
fn read_dtype_follows(dtype: &DataType, order: StatOrder) -> bool {
    match order {
        StatOrder::Signed => dtype.is_signed_integer() || dtype.is_temporal() || dtype.is_decimal(),
        StatOrder::Unsigned => dtype.is_unsigned_integer(),
        StatOrder::Boolean => dtype.is_bool(),
        StatOrder::Bytes => dtype.is_string() || dtype.is_binary() || dtype.is_categorical(),
    }
}
