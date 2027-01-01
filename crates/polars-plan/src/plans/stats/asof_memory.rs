//! Whether an asof join sorts its inputs, from the memory an in-memory join needs.

use polars_arrow::array::*;
use polars_core::prelude::{Column, DataType, Schema};
use polars_core::runtime::RAYON;
use polars_defs::join::{AsOfOptions, JoinArgs, JoinType};
#[expect(clippy::disallowed_types)] // We don't iterate over it.
use polars_utils::aliases::PlHashMap;
use polars_utils::arena::{Arena, Node};
use polars_utils::pl_str::PlSmallStr;
use recursive::recursive;

use super::node::{NodeStats, distinct_upper_bound, node_stats, sliced};
use crate::plans::{AExpr, ExprIR, FunctionIR, IR, IRFunctionExpr};

/// Peak memory per byte of input, as a lower bound on the estimate.
const PEAK_PER_INPUT_BYTE: f64 = 2.0;

/// Bytes per row of either input to partition the rows on a single numeric `by` column.
const NUMERIC_BY_ROW_BYTES: f64 = 20.0;
/// Bytes per row of either input to partition the rows on any other `by` columns.
const BINARY_BY_ROW_BYTES: f64 = 56.0;

/// Bytes per slot of the hash tables with the right rows of every group.
const GROUP_SLOT_BYTES: f64 = 64.0;
/// The hash tables get a slot for every right row if there are more groups than this fraction of
/// the right rows.
///
/// A table does so at 1/64 of its rows. This is 10% lower, as the groups are not spread evenly
/// over the tables and their number can be an estimate.
const FULL_TABLE_GROUPS_PER_ROW: f64 = 0.9 / 64.0;
/// Bytes per group for the search state each thread keeps of the groups it has seen.
const GROUP_STATE_BYTES: f64 = 48.0;

/// Bytes of the view of a string or binary value, or of the offset and length of a list.
const VIEW_WIDTH: f64 = 16.0;
/// Values in a list of unknown length.
const UNKNOWN_LIST_LEN: f64 = 32.0;

/// Slices of a column to take the width of its values from, and the rows in each.
const WIDTH_SAMPLES: usize = 32;
const WIDTH_SAMPLE_ROWS: usize = 256;

/// Bytes a value takes in memory.
///
/// The width in the source is only used for a dtype without a fixed width. A source may store
/// values in far fewer bytes, for instance dictionary encoded.
fn value_width(
    name: &PlSmallStr,
    dtype: &DataType,
    stats: &NodeStats,
    frame_columns: &FrameColumns,
) -> f64 {
    if let Some(width) = dtype.byte_width() {
        return width;
    }
    if let Some(column) = frame_columns.get(name) {
        return column.width();
    }
    match stats.column(name).and_then(|c| c.avg_byte_width) {
        Some(source_width) => VIEW_WIDTH.max(view_width(dtype)) + f64::from(source_width),
        None => unknown_width(dtype),
    }
}

/// Bytes a value of `dtype` is assumed to take if nothing is known about the values.
fn unknown_width(dtype: &DataType) -> f64 {
    match dtype {
        DataType::List(inner) => VIEW_WIDTH + UNKNOWN_LIST_LEN * unknown_width(inner),
        #[cfg(feature = "dtype-array")]
        DataType::Array(inner, width) => *width as f64 * unknown_width(inner),
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(fields) => fields
            .iter_field_refs()
            .map(|field| unknown_width(field.dtype()))
            .sum(),
        #[cfg(feature = "dtype-map")]
        DataType::Map(key, value) => {
            VIEW_WIDTH + UNKNOWN_LIST_LEN * (unknown_width(key) + unknown_width(value))
        },
        dtype => dtype.byte_width().unwrap_or(VIEW_WIDTH),
    }
}

/// Bytes of the string and binary views in a value of `dtype`, without those in lists.
fn view_width(dtype: &DataType) -> f64 {
    match dtype {
        DataType::String | DataType::Binary => VIEW_WIDTH,
        #[cfg(feature = "dtype-array")]
        DataType::Array(inner, width) => *width as f64 * view_width(inner),
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(fields) => fields
            .iter_field_refs()
            .map(|field| view_width(field.dtype()))
            .sum(),
        _ => 0.0,
    }
}

/// Average bytes per value of `column`, from evenly spaced slices if it is long.
fn sampled_width(column: &Column) -> f64 {
    let len = column.len();
    let width = match column {
        Column::Series(s) if len > WIDTH_SAMPLES * WIDTH_SAMPLE_ROWS => {
            let bytes: usize = (0..WIDTH_SAMPLES)
                .map(|i| {
                    let offset = i * (len - WIDTH_SAMPLE_ROWS) / (WIDTH_SAMPLES - 1);
                    s.slice((offset, WIDTH_SAMPLE_ROWS)).estimated_size()
                })
                .sum();
            bytes as f64 / (WIDTH_SAMPLES * WIDTH_SAMPLE_ROWS) as f64
        },
        column => column.estimated_size(true) as f64 / len.max(1) as f64,
    };
    // The estimated size does not include the views.
    view_width(column.dtype()) + width
}

/// Bytes the longest value of `array` takes in the output of a gather, which only copies the views
/// of strings and binaries.
fn max_gathered_width(dtype: &DataType, array: &dyn Array) -> f64 {
    match dtype {
        DataType::List(inner) => {
            let array = array.as_any().downcast_ref::<ListArray<i64>>().unwrap();
            let max_len = array.offsets().lengths().max().unwrap_or(0);
            VIEW_WIDTH + max_len as f64 * max_gathered_width(inner, array.values().as_ref())
        },
        #[cfg(feature = "dtype-array")]
        DataType::Array(inner, width) => {
            let array = array.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
            *width as f64 * max_gathered_width(inner, array.values().as_ref())
        },
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(fields) => {
            let array = array.as_any().downcast_ref::<StructArray>().unwrap();
            fields
                .iter()
                .zip(array.values())
                .map(|((_, dtype), values)| max_gathered_width(dtype, values.as_ref()))
                .sum()
        },
        #[cfg(feature = "dtype-map")]
        DataType::Map(key, value) => {
            let array = array.as_any().downcast_ref::<ListArray<i64>>().unwrap();
            let max_len = array.offsets().lengths().max().unwrap_or(0);
            let entries = array.values().as_any().downcast_ref::<StructArray>();
            let [keys, values] = entries.unwrap().values() else {
                unreachable!()
            };
            let entry_width =
                max_gathered_width(key, keys.as_ref()) + max_gathered_width(value, values.as_ref());
            VIEW_WIDTH + max_len as f64 * entry_width
        },
        #[cfg(feature = "dtype-union")]
        DataType::Union(fields) => {
            let array = array.as_any().downcast_ref::<LargeUnionArray>().unwrap();
            let widths = fields
                .iter_field_refs()
                .zip(array.fields())
                .map(|(field, values)| max_gathered_width(field.dtype(), values.as_ref()));
            VIEW_WIDTH + widths.fold(0.0, f64::max)
        },
        #[cfg(feature = "dtype-extension")]
        DataType::Extension(_, storage) => max_gathered_width(storage, array),
        dtype => dtype.byte_width().unwrap_or(VIEW_WIDTH),
    }
}

/// A column with values from a frame in memory.
#[derive(Clone)]
struct FrameColumn {
    /// The columns with the values, which can have more rows than this one.
    sources: Vec<Column>,
    /// Whether the column still shares its memory with the frame.
    is_shared: bool,
}

impl FrameColumn {
    /// Average bytes per value.
    fn width(&self) -> f64 {
        let rows: usize = self.sources.iter().map(Column::len).sum();
        let bytes: f64 = self
            .sources
            .iter()
            .map(|source| sampled_width(source) * source.len() as f64)
            .sum();
        bytes / rows.max(1) as f64
    }

    /// Bytes per row of a gather that only takes the longest value.
    fn max_gathered_width(&self) -> f64 {
        self.sources
            .iter()
            .filter(|source| !source.is_empty())
            .flat_map(|source| {
                let values = match source.as_scalar_column() {
                    Some(scalar) => scalar.as_single_value_series(),
                    None => source.as_materialized_series().clone(),
                };
                let widths = values
                    .chunks()
                    .iter()
                    .map(|array| max_gathered_width(values.dtype(), array.as_ref()));
                widths.collect::<Vec<_>>()
            })
            .fold(0.0, f64::max)
    }

    fn distinct_upper_bound(&self) -> Option<f64> {
        self.sources.iter().map(distinct_upper_bound).sum()
    }
}

// We don't iterate over it.
#[expect(clippy::disallowed_types)]
type FrameColumns = PlHashMap<PlSmallStr, FrameColumn>;

/// Whether all output columns of `node` share their memory with a frame.
fn is_frame_in_memory(mut node: Node, ir_arena: &Arena<IR>) -> bool {
    loop {
        match ir_arena.get(node) {
            IR::DataFrameScan { .. } => return true,
            IR::SimpleProjection { input, .. }
            | IR::Slice { input, .. }
            | IR::MapFunction {
                input,
                function: FunctionIR::Hint(_),
            } => node = *input,
            _ => return false,
        }
    }
}

/// The output columns of `node` with values from a frame in memory.
#[recursive]
fn frame_columns(node: Node, ir_arena: &Arena<IR>, expr_arena: &Arena<AExpr>) -> FrameColumns {
    let of_input = |input: &Node| frame_columns(*input, ir_arena, expr_arena);
    match ir_arena.get(node) {
        IR::DataFrameScan {
            df,
            schema,
            output_schema,
        } => output_schema
            .as_ref()
            .unwrap_or(schema)
            .iter_names()
            .filter_map(|name| {
                let column = FrameColumn {
                    sources: vec![df.column(name).ok()?.clone()],
                    is_shared: true,
                };
                Some((name.clone(), column))
            })
            .collect(),
        IR::SimpleProjection { input, .. }
        | IR::Slice { input, .. }
        | IR::MapFunction {
            input,
            function: FunctionIR::Hint(_),
        } => of_input(input),
        IR::MapFunction {
            input,
            function: FunctionIR::RowIndex { name, .. },
        } => {
            let mut columns = of_input(input);
            columns.remove(name);
            columns
        },
        IR::Select { input, expr, .. } => {
            let columns = of_input(input);
            expr.iter()
                .filter_map(|e| {
                    let source = passed_through_column(e, expr_arena)?;
                    Some((e.output_name().clone(), columns.get(source)?.clone()))
                })
                .collect()
        },
        IR::HStack { input, exprs, .. } => {
            let columns = of_input(input);
            let mut out = columns.clone();
            for e in exprs {
                let source = passed_through_column(e, expr_arena);
                match source.and_then(|source| columns.get(source)) {
                    Some(column) => out.insert(e.output_name().clone(), column.clone()),
                    None => out.remove(e.output_name()),
                };
            }
            out
        },
        // These copy the rows they keep.
        IR::Filter { input, .. } | IR::Sort { input, .. } => {
            let mut columns = of_input(input);
            columns.values_mut().for_each(|c| c.is_shared = false);
            columns
        },
        IR::Union { inputs, .. } => {
            let Some((first, rest)) = inputs.split_first() else {
                return FrameColumns::default();
            };
            let mut columns = of_input(first);
            for input in rest {
                let mut other = of_input(input);
                columns.retain(|name, column| {
                    let Some(other) = other.remove(name) else {
                        return false;
                    };
                    column.sources.extend(other.sources);
                    column.is_shared &= other.is_shared;
                    true
                });
            }
            columns
        },
        _ => FrameColumns::default(),
    }
}

/// The input column that `e` outputs without copying it.
fn passed_through_column<'a>(e: &ExprIR, expr_arena: &'a Arena<AExpr>) -> Option<&'a PlSmallStr> {
    let mut node = e.node();
    loop {
        match expr_arena.get(node) {
            AExpr::Column(name) => return Some(name),
            AExpr::Function {
                input,
                function: IRFunctionExpr::SetSortedFlag(_),
                ..
            } => node = input[0].node(),
            _ => return None,
        }
    }
}

/// Estimated bytes of an in-memory asof join.
struct JoinBytes {
    inputs: f64,
    /// The part of the inputs that is a frame in memory already.
    shared: f64,
    /// The right columns of the output.
    gathered: f64,
    /// The peak memory of the join, including all of the above.
    peak: f64,
}

/// Whether an asof join with `by` columns sorts its inputs on those columns, because an in-memory
/// join is expected to exceed the memory budget.
///
/// `collects_output` is whether the output of the join is kept in memory.
#[allow(clippy::too_many_arguments)]
pub fn asof_join_sorts_inputs(
    input_left: Node,
    input_right: Node,
    left_on: &PlSmallStr,
    right_on: &PlSmallStr,
    args: &JoinArgs,
    collects_output: bool,
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> bool {
    let JoinType::AsOf(options) = &args.how else {
        return false;
    };
    // Sorting then only adds copies.
    if collects_output
        && is_frame_in_memory(input_left, ir_arena)
        && is_frame_in_memory(input_right, ir_arena)
    {
        return false;
    }
    let left_schema = ir_arena.get(input_left).schema(ir_arena);
    let right_schema = ir_arena.get(input_right).schema(ir_arena);
    if args.validation.needs_checks() || !inputs_are_sortable(options, &left_schema, &right_schema)
    {
        return false;
    }
    let bytes = in_memory_asof_join_bytes(
        input_left,
        input_right,
        left_on,
        right_on,
        args,
        ir_arena,
        expr_arena,
    );
    if bytes.peak <= polars_config::config().ooc_memory_budget_bytes() as f64 {
        return false;
    }

    // A frame in memory stays there, so sorting it only adds a copy. This has to be made up for by
    // what the sorts and the streaming join do not keep in memory.
    let added = bytes.shared;
    let mut saved = bytes.inputs - bytes.shared;
    if !collects_output {
        saved += bytes.gathered;
    }
    saved > added
}

/// Whether sorting the inputs on the `by` columns finds the same groups as the in-memory join.
fn inputs_are_sortable(options: &AsOfOptions, left_schema: &Schema, right_schema: &Schema) -> bool {
    let (Some(left_by), Some(right_by)) = (&options.left_by, &options.right_by) else {
        return false;
    };
    // The sort may spill, which objects do not support.
    let has_objects = |schema: &Schema| schema.iter_values().any(DataType::contains_objects);
    if has_objects(left_schema) || has_objects(right_schema) {
        return false;
    }
    left_by.iter().zip(right_by).all(|(left, right)| {
        let dtype = left_schema.get(left).unwrap();
        right_schema.get(right) == Some(dtype)
            && !dtype.is_nested()
            && !dtype.is_null()
            && !dtype.is_extension()
    })
}

/// Estimate the memory of an in-memory asof join with `by` columns.
///
/// An input of unknown size counts as empty, so the estimate is then too low. If the number of
/// groups is unknown, every right row counts as a group.
fn in_memory_asof_join_bytes(
    input_left: Node,
    input_right: Node,
    left_on: &PlSmallStr,
    right_on: &PlSmallStr,
    args: &JoinArgs,
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> JoinBytes {
    let JoinType::AsOf(options) = &args.how else {
        unreachable!()
    };
    let AsOfOptions { right_by, .. } = &**options;
    let right_by = right_by.as_deref().unwrap_or_default();

    let left_schema = ir_arena.get(input_left).schema(ir_arena);
    let right_schema = ir_arena.get(input_right).schema(ir_arena);
    let left = node_stats(input_left, ir_arena, expr_arena);
    let right = node_stats(input_right, ir_arena, expr_arena);

    let rows = |stats: &Option<NodeStats>| stats.as_ref().map_or(0.0, |stats| stats.filtered);
    let (left_rows, right_rows) = (rows(&left), rows(&right));

    let (left, right) = (left.unwrap_or_default(), right.unwrap_or_default());
    let left_frame = frame_columns(input_left, ir_arena, expr_arena);
    let right_frame = frame_columns(input_right, ir_arena, expr_arena);

    let (mut inputs, mut shared) = (0.0, 0.0);
    for (rows, schema, stats, frame) in [
        (left_rows, &left_schema, &left, &left_frame),
        (right_rows, &right_schema, &right, &right_frame),
    ] {
        for (name, dtype) in schema.iter() {
            let bytes = rows * value_width(name, dtype, stats, frame);
            inputs += bytes;
            if frame.get(name).is_some_and(|column| column.is_shared) {
                shared += bytes;
            }
        }
    }
    // The join only reads the left rows in the slice.
    let left_rows = args
        .slice
        .map_or(left_rows, |slice| sliced(left_rows, slice));

    // The left rows can all match the same right row.
    let drops_right_on = args.should_coalesce() && left_on == right_on;
    let gathered_width: f64 = right_schema
        .iter()
        .filter(|(name, _)| !right_by.contains(name) && !(drops_right_on && *name == right_on))
        .map(|(name, dtype)| match dtype {
            DataType::String | DataType::Binary => VIEW_WIDTH,
            dtype if dtype.is_nested() => match right_frame.get(name) {
                Some(column) => column.max_gathered_width(),
                None => value_width(name, dtype, &right, &right_frame),
            },
            dtype => value_width(name, dtype, &right, &right_frame),
        })
        .sum();
    let gathered = left_rows * gathered_width;

    let is_numeric_by = match right_by {
        [by] => right_schema
            .get(by)
            .is_some_and(|dtype| dtype.byte_width().is_some()),
        _ => false,
    };
    let row_bytes = if is_numeric_by {
        NUMERIC_BY_ROW_BYTES
    } else {
        BINARY_BY_ROW_BYTES
    };
    let partitioned = (left_rows + right_rows) * row_bytes;

    let groups = right_by
        .iter()
        .map(|name| match right_frame.get(name) {
            Some(column) => column.distinct_upper_bound(),
            None => right.distinct_upper_bound(name),
        })
        .try_fold(1.0, |acc, distinct| Some(acc * distinct?))
        .map_or(right_rows, |groups: f64| groups.min(right_rows));
    let slots = if groups > right_rows * FULL_TABLE_GROUPS_PER_ROW {
        right_rows
    } else {
        groups
    };
    let states = left_rows.min(groups * RAYON.current_num_threads() as f64);
    let grouped = slots * GROUP_SLOT_BYTES + states * GROUP_STATE_BYTES;

    JoinBytes {
        inputs,
        shared,
        gathered,
        peak: (inputs + gathered + partitioned + grouped).max(inputs * PEAK_PER_INPUT_BYTE),
    }
}
