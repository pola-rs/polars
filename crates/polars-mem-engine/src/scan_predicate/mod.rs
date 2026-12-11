pub mod functions;
pub mod skip_files_mask;
mod table_statistics;
use core::fmt;
use std::sync::Arc;

pub use functions::{create_scan_predicate, initialize_scan_predicate};
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_buffer::Buffer;
use polars_core::frame::DataFrame;
use polars_core::prelude::{Column, PlHashSet, PlIndexMap, PlIndexSet};
use polars_core::schema::Schema;
use polars_error::PolarsResult;
use polars_expr::prelude::{PhysicalExpr, phys_expr_to_io_expr};
use polars_io::predicates::{
    ColumnPredicate, DynamicColumnPredicate, DynamicPredicateSource, RuntimeRangeHint,
    ScanIOPredicate, SkipBatchPredicate, SpecializedColumnPredicate, StagedScanIOPredicate,
};
use polars_plan::plans::expr_ir::ExprIR;
use polars_utils::calc_morsel_split::PartSizesIter;
use polars_utils::pl_str::PlSmallStr;

/// [`ScanPredicate::predicate`] split per column, see [`StagedScanIOPredicate`].
#[derive(Clone)]
pub struct StagedScanPredicate {
    pub column_predicates: PlIndexMap<PlSmallStr, PhysicalColumnPredicate>,
    pub rest: Option<Arc<dyn PhysicalExpr>>,
    /// The columns `rest` reads.
    pub rest_columns: Arc<PlHashSet<PlSmallStr>>,
}

#[derive(Clone)]
pub struct PhysicalColumnPredicate {
    pub predicate: Option<Arc<dyn PhysicalExpr>>,
    pub specialized: Option<SpecializedColumnPredicate>,
    /// Whether `predicate` can raise on some value, e.g. a strict cast.
    pub fallible: bool,
    pub dynamic: Vec<(Arc<dyn PhysicalExpr>, Arc<dyn DynamicPredicateSource>)>,
}

impl StagedScanPredicate {
    fn to_io(&self) -> StagedScanIOPredicate {
        StagedScanIOPredicate {
            column_predicates: Arc::new(
                self.column_predicates
                    .iter()
                    .map(|(name, p)| {
                        (
                            name.clone(),
                            ColumnPredicate {
                                predicate: p.predicate.clone().map(phys_expr_to_io_expr),
                                specialized: p.specialized.clone(),
                                fallible: p.fallible,
                                dynamic: p
                                    .dynamic
                                    .iter()
                                    .map(|(predicate, source)| DynamicColumnPredicate {
                                        predicate: phys_expr_to_io_expr(predicate.clone()),
                                        source: source.clone(),
                                    })
                                    .collect(),
                            },
                        )
                    })
                    .collect(),
            ),
            rest: self.rest.clone().map(phys_expr_to_io_expr),
            rest_columns: self.rest_columns.clone(),
        }
    }
}

/// All the expressions and metadata used to filter out rows using predicates.
#[derive(Clone)]
pub struct ScanPredicate {
    pub predicate: Arc<dyn PhysicalExpr>,

    /// `predicate` split for readers that filter while decoding.
    pub predicate_minterm_eirs: Option<Buffer<ExprIR>>,

    pub staged: Option<StagedScanPredicate>,

    /// Whether `predicate` filters rows at all. False when the scan only has
    /// runtime ranges to skip batches by.
    pub filters_rows: bool,

    /// Column names that are used in the predicate.
    pub live_columns: Arc<PlIndexSet<PlSmallStr>>,

    /// A predicate expression used to skip record batches based on its statistics.
    ///
    /// This expression will be given a batch size along with a `min`, `max` and `null count` for
    /// each live column (set to `null` when it is not known) and the expression evaluates to
    /// `true` if the whole batch can for sure be skipped. This may be conservative and evaluate to
    /// `false` even when the batch could theoretically be skipped.
    pub skip_batch_predicate: Option<Arc<dyn PhysicalExpr>>,

    /// Columns whose batches are skipped by a range published at run time.
    pub runtime_ranges: Vec<RuntimeRangeHint>,

    /// Predicate only referring to file-constant columns (hive columns and the file path column).
    /// It settles whole files.
    pub hive_predicate: Option<Arc<dyn PhysicalExpr>>,
    /// Every part of the predicate is in `hive_predicate`.
    pub hive_predicate_is_full_predicate: bool,
    /// `hive_predicate` reads the file path column.
    pub hive_predicate_reads_file_path: bool,
}

impl fmt::Debug for ScanPredicate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("scan_predicate")
    }
}

/// Helper to implement [`SkipBatchPredicate`].
struct SkipBatchPredicateHelper {
    skip_batch_predicate: Arc<dyn PhysicalExpr>,
    schema: Arc<Schema>,
}

impl ScanPredicate {
    /// Create a predicate to skip batches using statistics.
    pub(crate) fn to_dyn_skip_batch_predicate(
        &self,
        schema: Arc<Schema>,
    ) -> Option<Arc<dyn SkipBatchPredicate>> {
        let skip_batch_predicate = self.skip_batch_predicate.as_ref()?.clone();
        Some(Arc::new(SkipBatchPredicateHelper {
            skip_batch_predicate,
            schema,
        }))
    }

    pub fn to_io(
        &self,
        skip_batch_predicate: Option<&Arc<dyn SkipBatchPredicate>>,
        schema: Arc<Schema>,
    ) -> (ScanIOPredicate, Option<Buffer<ExprIR>>) {
        (
            ScanIOPredicate {
                predicate: phys_expr_to_io_expr(self.predicate.clone()),
                staged: self.staged.as_ref().map(StagedScanPredicate::to_io),
                filters_rows: self.filters_rows,
                live_columns: self.live_columns.clone(),
                skip_batch_predicate: skip_batch_predicate
                    .cloned()
                    .or_else(|| self.to_dyn_skip_batch_predicate(schema)),
                runtime_ranges: self.runtime_ranges.clone(),
                hive_predicate: self.hive_predicate.clone().map(phys_expr_to_io_expr),
                hive_predicate_is_full_predicate: self.hive_predicate_is_full_predicate,
                hive_predicate_reads_file_path: self.hive_predicate_reads_file_path,
            },
            self.predicate_minterm_eirs.clone(),
        )
    }
}

impl SkipBatchPredicate for SkipBatchPredicateHelper {
    fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    fn evaluate_with_stat_df(&self, df: &DataFrame) -> PolarsResult<Bitmap> {
        let height = df.height();
        if height == 0 {
            return Ok(Bitmap::new());
        }

        let evaluate = |df: &DataFrame| self.skip_batch_predicate.evaluate(df, &Default::default());
        match evaluate(df) {
            Ok(column) => return skip_batch_mask(column, height),
            Err(_) if height == 1 => return Ok(Bitmap::new_zeroed(1)),
            Err(_) => {},
        }

        // A predicate may fail on statistics bounds, e.g. truncated strings. Read batches
        // from failed slices and bound retry work even for long file lists.
        const MAX_RETRY_SLICES: usize = 1_280;
        let slice_heights =
            PartSizesIter::new_from_total_size(height as u64, height.min(MAX_RETRY_SLICES));
        let mut mask = BitmapBuilder::with_capacity(height);
        let mut offset = 0;
        for len in slice_heights {
            let len = len as usize;
            match evaluate(&df.slice((offset, len))) {
                Ok(column) => mask.extend_from_bitmap(&skip_batch_mask(column, len)?),
                Err(_) => mask.extend_constant(len, false),
            }
            offset += len;
        }
        Ok(mask.freeze())
    }
}

fn skip_batch_mask(column: Column, height: usize) -> PolarsResult<Bitmap> {
    let array = column.bool()?.rechunk();
    let array = array.downcast_as_array();

    let mask = if let Some(validity) = array.validity() {
        array.values() & validity
    } else {
        array.values().clone()
    };

    // Predicates like `1 == 1` return one value. Broadcast it to the statistics frame height.
    if mask.len() == 1 {
        return Ok(Bitmap::new_with_value(mask.get_bit(0), height));
    }

    assert_eq!(mask.len(), height);
    Ok(mask)
}
