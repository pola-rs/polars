use futures::FutureExt;
use futures::future::BoxFuture;
use polars_arrow::array::builder::ShareStrategy;
use polars_core::frame::builder::DataFrameBuilder;
use polars_expr::groups::Grouper;
use polars_utils::IdxSize;

use super::SemiAntiJoinParams;
use super::build::GroupTableBuilder;
use super::probe::SemiAntiTable;
use crate::hash_shuffle::frame_with_keys::FrameWithKeys;
use crate::hash_shuffle::split::rows_or_all;
use crate::hash_shuffle::store::StoredPartition;
use crate::morsel::get_ideal_morsel_size;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::flush::FlushTable;
use crate::nodes::joins::tuning::BuildStats;

/// The semi/anti-join tables: the keys of a partition's build rows, and for a built left side
/// its rows and the groups the probe keys were found for.
pub(super) struct SemiAntiFlushTable {
    /// An empty grouper of the kind the partitions use.
    pub grouper: Box<dyn Grouper>,
    pub stats: BuildStats,
}

/// The output of one flush task.
pub struct FlushOutput {
    rows: DataFrameBuilder,
    idxs: Vec<IdxSize>,
    all_rows: Vec<IdxSize>,
}

impl FlushTable for SemiAntiFlushTable {
    type Params = SemiAntiJoinParams;
    type Builder = GroupTableBuilder;
    type Table = SemiAntiTable;
    type Output = FlushOutput;

    fn name(&self) -> &'static str {
        "semi-anti-join"
    }

    fn new_output(&self, params: &SemiAntiJoinParams) -> FlushOutput {
        FlushOutput {
            rows: DataFrameBuilder::new(params.output_schema.clone()),
            idxs: Vec::new(),
            all_rows: Vec::new(),
        }
    }

    fn builder(&self, stored: &StoredPartition, params: &SemiAntiJoinParams) -> GroupTableBuilder {
        let schema = params.left_is_build().then(|| params.output_schema.clone());
        let keys = self.stats.keys_in(stored.num_rows(0)) as usize;
        GroupTableBuilder::new(stored.index(), &*self.grouper, schema, keys)
    }

    fn add_build_frame(
        &self,
        builder: &mut GroupTableBuilder,
        frame: &FrameWithKeys,
        _params: &SemiAntiJoinParams,
    ) {
        builder.add_rows(frame, None);
    }

    fn finish(&self, builder: GroupTableBuilder) -> SemiAntiTable {
        builder.finish()
    }

    /// A built left side marks the groups of the right keys. A built right side outputs the left
    /// rows whose key it has, or for an anti join those whose key it doesn't have.
    fn probe<'a>(
        &'a self,
        table: &'a mut SemiAntiTable,
        frame: &'a FrameWithKeys,
        offset: &'a mut usize,
        out: &'a mut FlushOutput,
        params: &'a SemiAntiJoinParams,
        _state: &'a ExecutionState,
    ) -> BoxFuture<'a, PolarsResult<Option<DataFrame>>> {
        let mut output = None;
        let num_rows = frame.keys.len();
        if *offset < num_rows {
            *offset = num_rows;
            let rows = rows_or_all(None, &mut out.all_rows, num_rows);
            unsafe {
                if params.left_is_build() {
                    let keys = &frame.keys;
                    table
                        .grouper
                        .mark_groups_subset(keys, rows, &mut table.marks);
                } else {
                    out.idxs.clear();
                    let keys = &frame.keys;
                    table
                        .grouper
                        .probe_subset(keys, rows, params.is_anti, &mut out.idxs);
                    out.rows
                        .gather_extend(&frame.frame, &out.idxs, ShareStrategy::Always);
                }
            }
            if out.rows.len() >= get_ideal_morsel_size() {
                output = Some(out.rows.freeze_reset());
            }
        }
        async move { Ok(output) }.boxed()
    }

    fn take_output(
        &self,
        out: &mut FlushOutput,
        _params: &SemiAntiJoinParams,
    ) -> Option<DataFrame> {
        (!out.rows.is_empty()).then(|| out.rows.freeze_reset())
    }

    fn emits_table(&self, params: &SemiAntiJoinParams) -> bool {
        params.left_is_build()
    }

    /// The left rows whose group was marked, or for an anti join those whose group wasn't.
    fn emit_table(
        &self,
        table: &mut SemiAntiTable,
        offset: &mut usize,
        out: &mut FlushOutput,
        params: &SemiAntiJoinParams,
    ) -> Option<DataFrame> {
        // Outputting the rows doesn't need the groups.
        if *offset == 0 {
            table.grouper = table.grouper.new_empty();
        }
        let morsel_size = get_ideal_morsel_size().max(1);
        let group_idxs = &table.group_idxs;
        out.idxs.clear();
        while *offset < group_idxs.len() && out.idxs.len() < morsel_size {
            let marked = unsafe {
                let group_idx = *group_idxs.get_unchecked(*offset);
                table.marks.get_unchecked(group_idx as usize)
            };
            if marked != params.is_anti {
                out.idxs.push(*offset as IdxSize);
            }
            *offset += 1;
        }
        if out.idxs.is_empty() {
            return None;
        }
        Some(unsafe { table.rows.take_slice_unchecked_impl(&out.idxs, false) })
    }

    fn emits_lone_rows(&self, build_side: bool, params: &SemiAntiJoinParams) -> bool {
        params.is_anti && build_side == params.left_is_build()
    }

    fn lone_rows_output(
        &self,
        df: DataFrame,
        _build_side: bool,
        _params: &SemiAntiJoinParams,
    ) -> DataFrame {
        df
    }
}
