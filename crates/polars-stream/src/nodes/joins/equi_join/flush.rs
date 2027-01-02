use futures::FutureExt;
use futures::future::BoxFuture;
use polars_expr::idx_table::IdxTable;
use polars_utils::IdxSize;

use super::EquiJoinParams;
use super::build::PartitionBuilder;
use super::probe::{
    ProbeOutput, ProbeTable, output_columns, with_nulls_for_other_side,
    with_nulls_for_other_side_projected,
};
use crate::hash_shuffle::frame_with_keys::FrameWithKeys;
use crate::hash_shuffle::split::rows_or_all;
use crate::hash_shuffle::store::StoredPartition;
use crate::morsel::get_ideal_morsel_size;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::flush::FlushTable;
use crate::nodes::joins::tuning::BuildStats;

/// The equi-join tables: the build rows of a partition by key, with the build rows matched.
pub(super) struct EquiFlushTable {
    /// An empty table of the kind the partitions use.
    pub table: Box<dyn IdxTable>,
    pub stats: BuildStats,
}

/// The output of one flush task.
pub struct FlushOutput {
    probe: ProbeOutput,
    all_rows: Vec<IdxSize>,
    unmarked: Vec<IdxSize>,
}

impl FlushTable for EquiFlushTable {
    type Params = EquiJoinParams;
    type Builder = PartitionBuilder;
    type Table = ProbeTable;
    type Output = FlushOutput;

    fn name(&self) -> &'static str {
        "equi-join"
    }

    fn new_output(&self, params: &EquiJoinParams) -> FlushOutput {
        FlushOutput {
            probe: ProbeOutput::new(params, params.left_is_build.unwrap()),
            all_rows: Vec::new(),
            unmarked: Vec::new(),
        }
    }

    fn builder(&self, stored: &StoredPartition, params: &EquiJoinParams) -> PartitionBuilder {
        let schema = params.payload_schema(params.left_is_build.unwrap()).clone();
        let keys = self.stats.keys_in(stored.num_rows(0)) as usize;
        PartitionBuilder::new(stored.index(), self.table.new_empty(), schema, keys)
    }

    fn add_build_frame(
        &self,
        builder: &mut PartitionBuilder,
        frame: &FrameWithKeys,
        params: &EquiJoinParams,
    ) {
        builder.add_rows(frame, None, params.emit_unmatched_build(), None);
    }

    fn finish(&self, builder: PartitionBuilder) -> ProbeTable {
        builder.finish()
    }

    fn probe<'a>(
        &'a self,
        table: &'a mut ProbeTable,
        frame: &'a FrameWithKeys,
        offset: &'a mut usize,
        out: &'a mut FlushOutput,
        params: &'a EquiJoinParams,
        state: &'a ExecutionState,
    ) -> BoxFuture<'a, PolarsResult<Option<DataFrame>>> {
        async move {
            let FlushOutput {
                probe: out,
                all_rows,
                ..
            } = out;
            let rows = rows_or_all(None, all_rows, frame.keys.len());
            while !out.is_full() {
                if *offset >= rows.len() {
                    out.gather_probe(&frame.frame);
                    return Ok(None);
                }
                out.probe(table, frame, rows, offset, params, state).await?;
            }
            out.gather_probe(&frame.frame);
            Ok(Some(out.take(params)))
        }
        .boxed()
    }

    fn take_output(&self, out: &mut FlushOutput, params: &EquiJoinParams) -> Option<DataFrame> {
        (!out.probe.is_empty()).then(|| out.probe.take(params))
    }

    fn emits_table(&self, params: &EquiJoinParams) -> bool {
        params.emit_unmatched_build()
    }

    /// The build rows without a match.
    fn emit_table(
        &self,
        table: &mut ProbeTable,
        offset: &mut usize,
        out: &mut FlushOutput,
        params: &EquiJoinParams,
    ) -> Option<DataFrame> {
        let morsel_size = get_ideal_morsel_size().max(1);
        *offset += table.hash_table.unmarked_keys(
            &mut out.unmarked,
            *offset as IdxSize,
            morsel_size as IdxSize,
        ) as usize;
        if out.unmarked.is_empty() {
            return None;
        }
        let left_is_build = params.left_is_build.unwrap();
        // Gather only the output columns, not those only a fused predicate reads.
        let payload = output_columns(&table.payload, params.output_idx(left_is_build).as_deref());
        let df = unsafe { payload.take_slice_unchecked_impl(&out.unmarked, false) };
        Some(with_nulls_for_other_side_projected(
            df,
            left_is_build,
            params,
        ))
    }

    fn emits_lone_rows(&self, build_side: bool, params: &EquiJoinParams) -> bool {
        if build_side {
            params.emit_unmatched_build()
        } else {
            params.emit_unmatched_probe()
        }
    }

    fn lone_rows_output(
        &self,
        df: DataFrame,
        build_side: bool,
        params: &EquiJoinParams,
    ) -> DataFrame {
        let left_is_build = params.left_is_build.unwrap();
        with_nulls_for_other_side(df, build_side == left_is_build, params)
    }
}
