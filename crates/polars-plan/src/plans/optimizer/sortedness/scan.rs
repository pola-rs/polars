//! The facts of a scan about the order of its rows: those a single Parquet file states in its
//! footer (see `polars_io::parquet::sortedness`).
//!
//! Multi-file scans and scans with hive partitions give no facts: the order across files is not
//! known from one footer. That is the place to extend (file order following a key, partition
//! columns constant per file).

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
        let facts = &polars_io::parquet::sortedness::footer_sortedness(md)?.sortedness;

        let schema = output_schema.unwrap_or(&file_info.schema);
        let present = |c: &str| schema.contains(c);

        let mut list = Vec::new();
        if maintain_order {
            for s in &facts.sorted {
                if !present(&s.column) {
                    break;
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
                if set.iter().all(|c| present(c)) {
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
