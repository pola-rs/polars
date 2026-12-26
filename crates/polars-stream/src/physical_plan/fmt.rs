use std::fmt::Write;
use std::sync::Arc;

use polars_core::schema::Schema;
use polars_defs::join::JoinArgs;
use polars_defs::time::group_by::ClosedWindow;
#[cfg(feature = "dynamic_group_by")]
use polars_defs::time::group_by::DynamicGroupOptionsIR;
use polars_plan::dsl::PartitionStrategyIR;
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::plans::{AExpr, EscapeLabel};
use polars_plan::prelude::FileWriteFormat;
use polars_utils::arena::Arena;
use polars_utils::itertools::Itertools;
use polars_utils::slice_enum::Slice;
use slotmap::{DenseSlotMap, Key, SecondaryMap};

use super::{PhysNode, PhysNodeKey, PhysNodeKind};
use crate::physical_plan::ZipBehavior;

/// A style of a graph node.
pub enum NodeStyle {
    InMemoryFallback,
    MemoryIntensive,
    Generic,
}

impl NodeStyle {
    const COLOR_IN_MEM_FALLBACK: &str = "0.0 0.3 1.0"; // Pastel red
    const COLOR_MEM_INTENSIVE: &str = "0.16 0.3 1.0"; // Pastel yellow

    /// Returns a style for a node kind.
    pub fn for_node_kind(kind: &PhysNodeKind) -> Self {
        use PhysNodeKind as K;
        match kind {
            K::InMemoryMap { .. }
            | K::InMemoryJoin { .. }
            | K::ColumnarFunction { .. }
            | K::Recursive { .. } => Self::InMemoryFallback,
            K::InMemorySource { .. }
            | K::SpillFrameSource { .. }
            | K::InputIndependentSelect { .. }
            | K::NegativeSlice { .. }
            | K::InMemorySink { .. }
            | K::Sort { .. }
            | K::GroupBy { .. }
            | K::EquiJoin { .. }
            | K::SemiAntiJoin { .. }
            | K::CrossJoin { .. }
            | K::Multiplexer { .. }
            | K::Window { .. }
            | K::UniqueLast { .. }
            | K::Gather { .. } => Self::MemoryIntensive,
            #[cfg(feature = "iejoin")]
            K::RangeJoin { .. } => Self::MemoryIntensive,
            #[cfg(feature = "merge_sorted")]
            K::MergeSorted { .. } => Self::MemoryIntensive,
            _ => Self::Generic,
        }
    }

    /// Returns extra styling attributes (if any) for the graph node.
    pub fn node_attrs(&self) -> Option<String> {
        match self {
            Self::InMemoryFallback => Some(format!(
                "style=filled,fillcolor=\"{}\"",
                Self::COLOR_IN_MEM_FALLBACK
            )),
            Self::MemoryIntensive => Some(format!(
                "style=filled,fillcolor=\"{}\"",
                Self::COLOR_MEM_INTENSIVE
            )),
            Self::Generic => None,
        }
    }

    /// Returns a legend explaining the node style meaning.
    pub fn legend() -> String {
        format!(
            "fontname=\"Helvetica\"\nfontsize=\"10\"\nlabelloc=\"b\"\nlabel=<<BR/><BR/><B>Legend</B><BR/><BR/>◯ streaming engine node <FONT COLOR=\"{}\">⬤</FONT> potentially memory-intensive node <FONT COLOR=\"{}\">⬤</FONT> in-memory engine fallback>",
            Self::COLOR_MEM_INTENSIVE,
            Self::COLOR_IN_MEM_FALLBACK,
        )
    }
}

fn escape_graphviz(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('"', "\\\"")
}

fn fmt_expr(f: &mut dyn Write, expr: &ExprIR, expr_arena: &Arena<AExpr>) -> std::fmt::Result {
    // Remove the alias to make the display better
    let without_alias = ExprIR::from_node(expr.node(), expr_arena);
    write!(
        f,
        "{} = {}",
        expr.output_name(),
        without_alias.display(expr_arena)
    )
}

pub enum FormatExprStyle {
    Select,
    NoAliases,
}

pub fn fmt_exprs_to_label(
    exprs: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    style: FormatExprStyle,
) -> String {
    let mut buffer = String::new();
    let mut f = EscapeLabel(&mut buffer);
    fmt_exprs(&mut f, exprs, expr_arena, style);
    buffer
}

pub fn fmt_exprs(
    f: &mut dyn Write,
    exprs: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    style: FormatExprStyle,
) {
    if matches!(style, FormatExprStyle::Select) {
        let mut formatted = Vec::new();

        let mut max_name_width = 0;
        let mut max_expr_width = 0;

        for e in exprs {
            let mut name = String::new();
            let mut expr = String::new();

            // Remove the alias to make the display better
            let without_alias = ExprIR::from_node(e.node(), expr_arena);

            write!(name, "{}", e.output_name()).unwrap();
            write!(expr, "{}", without_alias.display(expr_arena)).unwrap();

            max_name_width = max_name_width.max(name.chars().count());
            max_expr_width = max_expr_width.max(expr.chars().count());

            formatted.push((name, expr));
        }

        for (name, expr) in formatted {
            writeln!(f, "{name:>max_name_width$} = {expr:<max_expr_width$}").unwrap();
        }
    } else {
        let Some(e) = exprs.first() else {
            return;
        };

        fmt_expr(f, e, expr_arena).unwrap();

        for e in &exprs[1..] {
            f.write_str("\n").unwrap();
            fmt_expr(f, e, expr_arena).unwrap();
        }
    }
}

fn fmt_join_label(base_label: &str, left_on: &str, right_on: &str, args: &JoinArgs) -> String {
    let mut label = base_label.to_string();
    write!(label, r"\nleft_on:\n{}", left_on).unwrap();
    write!(label, r"\nright_on:\n{}", right_on).unwrap();
    if args.how.is_equi() {
        write!(
            label,
            r"\nhow: {}",
            escape_graphviz(&format!("{:?}", args.how))
        )
        .unwrap();
    }
    if args.nulls_equal {
        write!(label, r"\njoin-nulls").unwrap();
    }
    label
}

fn fmt_join_projection(label: &mut String, pre_drop_schema: Option<&Arc<Schema>>, node: &PhysNode) {
    if let Some(schema) = pre_drop_schema {
        let kept = node.output_schema(0);
        write!(
            EscapeLabel(label),
            "\nproject {} / {}: {}",
            kept.len(),
            schema.len(),
            kept.iter_names().join(", "),
        )
        .unwrap();
    }
}

#[recursive::recursive]
fn visualize_plan_rec(
    node_key: PhysNodeKey,
    phys_sm: &DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_arena: &Arena<AExpr>,
    visited: &mut SecondaryMap<PhysNodeKey, ()>,
    out: &mut Vec<String>,
) {
    if visited.contains_key(node_key) {
        return;
    }
    visited.insert(node_key, ());

    let kind = &phys_sm[node_key].kind;

    use std::slice::from_ref;
    let recursive_inputs: Vec<super::PhysStream>;
    let (label, inputs) = match kind {
        PhysNodeKind::InMemorySource {
            df,
            disable_morsel_split: _,
        } => (
            format!(
                "in-memory-source\\ncols: {}",
                df.get_column_names_owned().join(", ")
            ),
            &[][..],
        ),
        #[cfg(feature = "python")]
        PhysNodeKind::PythonScan { .. } => ("streaming-python-scan".to_string(), &[][..]),
        PhysNodeKind::SinkMultiple { sinks } => {
            for sink in sinks {
                visualize_plan_rec(*sink, phys_sm, expr_arena, visited, out);
            }
            return;
        },
        PhysNodeKind::Select {
            input,
            selectors,
            extend_original,
            rechunk_input: _,
        } => {
            let label = if *extend_original {
                "with-columns"
            } else {
                "select"
            };
            (
                format!(
                    "{label}\\n{}",
                    fmt_exprs_to_label(selectors, expr_arena, FormatExprStyle::Select)
                ),
                from_ref(input),
            )
        },
        PhysNodeKind::WithRowIndex {
            input,
            name,
            offset,
        } => (
            format!("with-row-index\\nname: {name}\\noffset: {offset:?}"),
            from_ref(input),
        ),
        PhysNodeKind::SpillFrameSource { schema, .. } => (
            format!(
                "spill-frame-source\\ncols: {}",
                schema.iter_names().cloned().collect::<Vec<_>>().join(", ")
            ),
            &[][..],
        ),
        PhysNodeKind::InputIndependentSelect { selectors } => (
            format!(
                "input-independent-select\\n{}",
                fmt_exprs_to_label(selectors, expr_arena, FormatExprStyle::Select)
            ),
            &[][..],
        ),
        PhysNodeKind::Reduce { input, exprs } => (
            format!(
                "reduce\\n{}",
                fmt_exprs_to_label(exprs, expr_arena, FormatExprStyle::Select)
            ),
            from_ref(input),
        ),
        PhysNodeKind::StreamingSlice { input, slice } => {
            (format!("slice\\n{slice}"), from_ref(input))
        },
        PhysNodeKind::Reverse { input } => ("reverse".to_owned(), from_ref(input)),
        PhysNodeKind::NegativeSlice {
            input,
            offset_from_end,
            length,
        } => {
            let slice = Slice::Negative {
                offset_from_end: *offset_from_end,
                len: *length,
            };
            (format!("slice\\n{slice}"), from_ref(input))
        },
        PhysNodeKind::DynamicSlice {
            input,
            offset,
            length,
        } => ("slice".to_owned(), &[*input, *offset, *length][..]),
        PhysNodeKind::Shift {
            input,
            offset,
            fill: Some(fill),
        } => ("shift".to_owned(), &[*input, *offset, *fill][..]),
        PhysNodeKind::Shift {
            input,
            offset,
            fill: None,
        } => ("shift".to_owned(), &[*input, *offset][..]),
        PhysNodeKind::Filter {
            input,
            predicate,
            projection,
        } => {
            let mut projection_fmt = String::new();

            if let Some((names, len_before_drop)) = projection.as_ref() {
                write!(
                    EscapeLabel(&mut projection_fmt),
                    "project {} / {}: {}",
                    names.len(),
                    len_before_drop,
                    names.join(", ")
                )
                .unwrap();
            }

            (
                format!(
                    "filter\\n{}{}",
                    fmt_exprs_to_label(from_ref(predicate), expr_arena, FormatExprStyle::Select),
                    projection_fmt
                ),
                from_ref(input),
            )
        },
        PhysNodeKind::SimpleProjection { input, columns } => {
            let mut label = "select".to_string();
            let mut f = EscapeLabel(&mut label);
            if columns.iter().all(|(out, col)| out == col) {
                write!(f, "\n{}", columns.values().join(", ")).unwrap();
            } else {
                for (out, col) in columns {
                    if out == col {
                        write!(f, "\n{col}").unwrap();
                    } else {
                        write!(f, "\n{out} = {col}").unwrap();
                    }
                }
            };
            (label, from_ref(input))
        },
        PhysNodeKind::InMemorySink { input } => ("in-memory-sink".to_string(), from_ref(input)),
        PhysNodeKind::CallbackSink { input, .. } => ("callback-sink".to_string(), from_ref(input)),
        PhysNodeKind::FileSink { input, options } => match options.file_format {
            #[cfg(feature = "parquet")]
            FileWriteFormat::Parquet(_) => ("parquet-sink".to_string(), from_ref(input)),
            #[cfg(feature = "ipc")]
            FileWriteFormat::Ipc(_) => ("ipc-sink".to_string(), from_ref(input)),
            #[cfg(feature = "csv")]
            FileWriteFormat::Csv(_) => ("csv-sink".to_string(), from_ref(input)),
            #[cfg(feature = "json")]
            FileWriteFormat::NDJson(_) => ("ndjson-sink".to_string(), from_ref(input)),
        },
        PhysNodeKind::PartitionedSink { input, options } => {
            let variant = match options.partition_strategy {
                PartitionStrategyIR::Keyed { .. } => "partition-keyed",
                PartitionStrategyIR::FileSize => "partition-file-size",
            };

            match options.file_format {
                #[cfg(feature = "parquet")]
                FileWriteFormat::Parquet(_) => (format!("{variant}[parquet]"), from_ref(input)),
                #[cfg(feature = "ipc")]
                FileWriteFormat::Ipc(_) => (format!("{variant}[ipc]"), from_ref(input)),
                #[cfg(feature = "csv")]
                FileWriteFormat::Csv(_) => (format!("{variant}[csv]"), from_ref(input)),
                #[cfg(feature = "json")]
                FileWriteFormat::NDJson(_) => (format!("{variant}[ndjson]"), from_ref(input)),
            }
        },
        PhysNodeKind::InMemoryMap {
            input,
            map: _,
            format_str,
        } => {
            let mut label = String::new();
            label.push_str("in-memory-map");
            if let Some(format_str) = format_str {
                label.write_str("\\n").unwrap();

                let mut f = EscapeLabel(&mut label);
                f.write_str(format_str).unwrap();
            }
            (label, from_ref(input))
        },
        PhysNodeKind::Window {
            input,
            partition_by,
            order_by,
            exprs,
            ordered_eval,
            maintain_order,
            scalar,
        } => {
            let name = if *scalar { "scalar-window" } else { "window" };
            let mut label = format!(
                "{name}[maintain_order: {maintain_order}, ordered_eval: {ordered_eval}]\\npartition by: "
            );
            for (i, name) in partition_by.iter().enumerate() {
                if i > 0 {
                    label.push_str(", ");
                }
                label.push_str(&escape_graphviz(name));
            }
            if let Some((names, _)) = order_by {
                label.push_str("\\norder by: ");
                for (i, name) in names.iter().enumerate() {
                    if i > 0 {
                        label.push_str(", ");
                    }
                    label.push_str(&escape_graphviz(name));
                }
            }
            write!(
                &mut label,
                "\\n{}",
                fmt_exprs_to_label(exprs, expr_arena, FormatExprStyle::Select)
            )
            .unwrap();
            (label, from_ref(input))
        },
        PhysNodeKind::Map {
            input,
            map: _,
            format_str,
        } => {
            let mut label = String::new();
            label.push_str("map");
            if let Some(format_str) = format_str {
                label.push_str("\\n");

                let mut f = EscapeLabel(&mut label);
                f.write_str(format_str).unwrap();
            }
            (label, from_ref(input))
        },
        PhysNodeKind::ColumnarFunction {
            inputs,
            func: _,
            arg_map: _,
            output_name,
            format_str,
        } => {
            let mut label = String::new();
            label.push_str("columnar-function");
            if let Some(format_str) = format_str {
                label.push_str("\\n");

                let mut f = EscapeLabel(&mut label);
                write!(f, "{output_name} = {format_str}(...)").unwrap();
            }
            (label, &inputs[..])
        },
        PhysNodeKind::RollingFixedWindowFunction {
            input,
            func: _,
            window,
            output_name: _,
            format_str,
        } => {
            let mut label = String::new();
            label.push_str("rolling-fixed-window-function\\n");
            let mut f = EscapeLabel(&mut label);
            write!(f, "{format_str}\nwindow: {window}").unwrap();
            (label, from_ref(input))
        },
        PhysNodeKind::SortedGroupBy {
            input,
            key,
            aggs,
            slice,
        } => {
            let mut s = String::new();
            s.push_str("sorted-group-by\\n");
            let f = &mut s;
            write!(f, "key: {key}\\n").unwrap();
            if let Some(slice) = slice {
                write!(f, "slice: {slice}\\n").unwrap();
            }
            write!(
                f,
                "aggs:\\n{}",
                fmt_exprs_to_label(aggs, expr_arena, FormatExprStyle::Select)
            )
            .unwrap();

            (s, from_ref(input))
        },
        PhysNodeKind::Sort {
            input,
            by_column,
            slice: _,
            sort_options: _,
            projection,
        } => {
            let mut projection_fmt = String::new();

            if let Some((names, len_before_drop)) = projection.as_ref() {
                write!(
                    EscapeLabel(&mut projection_fmt),
                    "project {} / {}: {}",
                    names.len(),
                    len_before_drop,
                    names.join(", ")
                )
                .unwrap();
            }

            (
                format!(
                    "sort\\n{}{}",
                    fmt_exprs_to_label(by_column, expr_arena, FormatExprStyle::NoAliases),
                    projection_fmt
                ),
                from_ref(input),
            )
        },
        PhysNodeKind::TopK {
            input,
            k,
            by_column,
            reverse,
            nulls_last: _,
            dyn_pred: _,
        } => {
            let name = if reverse.iter().all(|r| *r) {
                "bottom-k"
            } else {
                "top-k"
            };
            (
                format!(
                    "{name}\\n{}",
                    fmt_exprs_to_label(by_column, expr_arena, FormatExprStyle::NoAliases)
                ),
                &[*input, *k][..],
            )
        },
        PhysNodeKind::Repeat { value, repeats } => ("repeat".to_owned(), &[*value, *repeats][..]),
        #[cfg(feature = "range")]
        PhysNodeKind::IntRange {
            start,
            end,
            step,
            dtype,
        } => (
            format!("int-range\\nstep: {step}\\ndtype: {dtype}"),
            &[*start, *end][..],
        ),
        #[cfg(feature = "cum_agg")]
        PhysNodeKind::CumAgg { input, kind } => {
            use crate::nodes::cum_agg::CumAggKind;

            (
                format!(
                    "cum_{}",
                    match kind {
                        CumAggKind::Min => "min",
                        CumAggKind::Max => "max",
                        CumAggKind::Sum => "sum",
                        CumAggKind::Count => "count",
                        CumAggKind::Prod => "prod",
                    }
                ),
                &[*input][..],
            )
        },
        PhysNodeKind::Explode {
            input,
            columns,
            options,
        } => (
            format!(
                "explode\\n{}\\nempty_as_null: {}, keep_nulls: {}",
                columns.join(", "),
                options.empty_as_null,
                options.keep_nulls
            ),
            &[*input][..],
        ),
        PhysNodeKind::GatherEvery { input, n, offset } => (
            format!("gather_every\\nn: {n}, offset: {offset}"),
            &[*input][..],
        ),
        PhysNodeKind::ForwardFill { input, limit }
        | PhysNodeKind::BackwardFill { input, limit } => (
            {
                let mut out = if matches!(kind, PhysNodeKind::ForwardFill { .. }) {
                    String::from("forward_fill")
                } else {
                    String::from("backward_fill")
                };
                if let Some(limit) = limit {
                    use std::fmt::Write;
                    writeln!(&mut out).unwrap();
                    write!(&mut out, "limit: {limit}").unwrap();
                }
                out
            },
            &[*input][..],
        ),
        #[cfg(feature = "interpolate")]
        PhysNodeKind::Interpolate { input, method } => {
            (format!("interpolate\\nmethod: {method:?}"), &[*input][..])
        },
        PhysNodeKind::Rle(input) => ("rle".to_owned(), &[*input][..]),
        PhysNodeKind::RleId(input) => ("rle_id".to_owned(), &[*input][..]),
        PhysNodeKind::SortedUnique { input, keys } => {
            let mut out = String::from("sorted-unique\n");
            for key in keys.iter() {
                writeln!(&mut out, "{key}",).unwrap();
            }
            (out, &[*input][..])
        },
        PhysNodeKind::UniqueLast { input, keys, slice } => {
            let mut out = String::new();
            let mut f = EscapeLabel(&mut out);
            writeln!(f, "unique-last").unwrap();
            write!(f, "key: {}", keys.join(", ")).unwrap();
            if let Some(slice) = slice {
                write!(f, "\nslice: {slice}").unwrap();
            }
            (out, &[*input][..])
        },
        PhysNodeKind::PeakMinMax { input, is_peak_max } => (
            if *is_peak_max { "peak_max" } else { "peak_min" }.to_owned(),
            &[*input][..],
        ),
        PhysNodeKind::IsSorted { input, .. } => ("is_sorted".to_owned(), &[*input][..]),
        PhysNodeKind::Recursive {
            anchor, externals, ..
        } => {
            recursive_inputs = std::iter::once(anchor).chain(externals).copied().collect();
            ("recursive".to_string(), recursive_inputs.as_slice())
        },
        PhysNodeKind::OrderedUnion { inputs } => ("ordered-union".to_string(), inputs.as_slice()),
        PhysNodeKind::UnorderedUnion { inputs } => {
            ("unordered-union".to_string(), inputs.as_slice())
        },
        PhysNodeKind::Zip {
            inputs,
            zip_behavior,
        } => {
            let label = match zip_behavior {
                ZipBehavior::NullExtend => "zip-null-extend",
                ZipBehavior::Broadcast => "zip-broadcast",
                ZipBehavior::Strict => "zip-strict",
            };
            (label.to_string(), inputs.as_slice())
        },
        PhysNodeKind::Multiplexer { input } => ("multiplexer".to_string(), from_ref(input)),
        PhysNodeKind::MultiScan {
            scan_sources,
            bytes_per_source: _,
            file_reader_builder,
            cloud_options: _,
            file_projection_builder,
            output_schema,
            output_schema_after_predicate,
            row_index,
            pre_slice,
            predicate,
            predicate_file_skip_applied: _,
            hive_parts,
            include_file_paths,
            file_row_position,
            source_metadata,
            cast_columns_policy: _,
            extra_columns_policy: _,
            missing_columns_policy: _,
            forbid_extra_columns: _,
            deletion_files,
            table_statistics: _,
            file_schema: _,
            disable_morsel_split: _,
            maintain_order: _,
        } => {
            let reader_name = match file_reader_builder.reader_name() {
                Ok(x) => x.to_string(),
                Err(e) => format!("(error fetching reader name: {e:?})"),
            };
            let mut out = format!("multi-scan[{reader_name}]");
            let mut f = EscapeLabel(&mut out);

            #[cfg(feature = "python")]
            if let Some(builder) = file_reader_builder.downcast_as_external_python_reader() {
                let props = match builder.explain_properties() {
                    Ok(x) => x,
                    Err(e) => polars_utils::aliases::PlIndexMap::from_iter([(
                        "Error:".into(),
                        format!("failed explain_properties(): {e:?}"),
                    )]),
                };

                for (k, v) in props {
                    write!(f, "\n{k}: {v}").unwrap();
                }
            }

            write!(f, "\n{} source", scan_sources.len()).unwrap();

            if scan_sources.len() != 1 {
                write!(f, "s").unwrap();
            }

            write!(
                f,
                "\nproject: {} total, {} from file",
                output_schema.len(),
                file_projection_builder.num_projections(),
            )
            .unwrap();

            if let Some(ri) = row_index {
                write!(f, "\nrow index: name: {}, offset: {:?}", ri.name, ri.offset).unwrap();
            }

            if let Some(col_name) = include_file_paths {
                write!(f, "\nfile path column: {col_name}").unwrap();
            }

            if let Some(col_name) = file_row_position {
                write!(f, "\nfile row position column: {col_name}").unwrap();
            }

            if let Some(file_ids) = &source_metadata.file_ids {
                write!(f, "\nfile id column: {}", file_ids.name).unwrap();
            }

            if let Some(lineage) = &source_metadata.row_lineage {
                let columns: Vec<_> = lineage
                    .column_names()
                    .filter(|name| output_schema.contains(name))
                    .collect();
                if !columns.is_empty() {
                    write!(f, "\nrow lineage: {columns:?}").unwrap();
                }
            }

            if let Some(pre_slice) = pre_slice {
                write!(f, "\nslice: {pre_slice}").unwrap();
            }

            if let Some(predicate) = predicate {
                write!(f, "\nfilter: {}", predicate.display(expr_arena)).unwrap();
            }

            if let Some(after) = output_schema_after_predicate {
                write!(
                    f,
                    "\nproject after filter: {} / {}: {}",
                    after.len(),
                    output_schema.len(),
                    after
                        .iter_names()
                        .map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
                .unwrap();
            }

            if let Some(v) = hive_parts.as_ref().map(|h| h.df().width()) {
                write!(f, "\nhive: {v} column").unwrap();

                if v != 1 {
                    write!(f, "s").unwrap();
                }
            }

            if let Some(deletion_files) = deletion_files {
                write!(f, "\n{deletion_files}").unwrap();
            }

            (out, &[][..])
        },
        PhysNodeKind::GroupBy {
            inputs,
            key_per_input,
            fused_agg_inputs_per_input,
            aggs_per_input,
            key_ranges: _,
        } => {
            let mut out = String::from("group-by");
            for ((key, fused), aggs) in key_per_input
                .iter()
                .zip(fused_agg_inputs_per_input)
                .zip(aggs_per_input)
            {
                write!(
                    &mut out,
                    "\\nkey:\\n{}",
                    fmt_exprs_to_label(key, expr_arena, FormatExprStyle::Select),
                )
                .ok();
                if !fused.is_empty() {
                    write!(
                        &mut out,
                        "\\nfused agg inputs:\\n{}",
                        fmt_exprs_to_label(fused, expr_arena, FormatExprStyle::Select),
                    )
                    .ok();
                }
                write!(
                    &mut out,
                    "\\naggs:\\n{}",
                    fmt_exprs_to_label(aggs, expr_arena, FormatExprStyle::Select)
                )
                .ok();
            }
            (out, inputs.as_slice())
        },
        #[cfg(feature = "dynamic_group_by")]
        PhysNodeKind::DynamicGroupBy {
            input,
            options,
            aggs,
            slice,
        } => {
            use polars_defs::time::group_by::{Label, StartBy};

            let DynamicGroupOptionsIR {
                index_column,
                every,
                period,
                offset,
                label,
                include_boundaries,
                closed_window,
                start_by,
                placement,
            } = options;
            let mut s = String::new();
            let f = &mut s;
            f.write_str("dynamic-group-by\\n").unwrap();
            write!(f, "index column: {index_column}\\n").unwrap();
            write!(f, "every: {every}").unwrap();
            if every != period {
                write!(f, ", period: {period}").unwrap();
            }
            if !offset.is_zero() {
                write!(f, ", offset: {offset}").unwrap();
            }
            f.write_str("\\n").unwrap();
            if *label != Label::Left {
                write!(f, "label: {}\\n", <&'static str>::from(label)).unwrap();
            }
            if *include_boundaries {
                write!(f, "include_boundaries: true\\n").unwrap();
            }
            if *start_by != StartBy::WindowBound {
                write!(f, "start_by: {}\\n", <&'static str>::from(start_by)).unwrap();
            }
            if *closed_window != ClosedWindow::Left {
                write!(
                    f,
                    "closed_window: {}\\n",
                    <&'static str>::from(closed_window)
                )
                .unwrap();
            }
            if let Some(placement) = placement {
                write!(f, "origin: {}\\n", placement.origin).unwrap();
                write!(f, "start_range: {:?}\\n", placement.start_range).unwrap();
            }
            if let Some(slice) = slice {
                write!(f, "slice: {slice}\\n").unwrap();
            }
            write!(
                f,
                "aggs:\\n{}",
                fmt_exprs_to_label(aggs, expr_arena, FormatExprStyle::Select)
            )
            .unwrap();

            (s, from_ref(input))
        },
        #[cfg(feature = "dynamic_group_by")]
        PhysNodeKind::RollingGroupBy {
            input,
            index_column,
            period,
            offset,
            closed,
            placement,
            slice,
            aggs,
        } => {
            let mut s = String::new();
            let f = &mut s;
            f.write_str("rolling-group-by\\n").unwrap();
            write!(f, "index column: {index_column}\\n").unwrap();
            write!(f, "period: {period}, offset: {offset}\\n").unwrap();
            write!(f, "closed: {}\\n", <&'static str>::from(*closed)).unwrap();
            if let Some(placement) = placement {
                write!(f, "owned_range: {:?}\\n", placement.owned_range).unwrap();
            }
            if let Some(slice) = slice {
                write!(f, "slice: {slice}\\n").unwrap();
            }
            write!(
                f,
                "aggs:\\n{}",
                fmt_exprs_to_label(aggs, expr_arena, FormatExprStyle::Select)
            )
            .unwrap();

            (s, from_ref(input))
        },

        #[cfg(feature = "is_first_distinct")]
        PhysNodeKind::IsFirstDistinct {
            input,
            out_name,
            columns,
        } => {
            let mut s = String::new();
            let mut f = EscapeLabel(&mut s);
            writeln!(f, "is-first-distinct").unwrap();
            writeln!(f, "key: {}", columns.join(", ")).unwrap();
            write!(f, "out: {out_name}").unwrap();
            (s, from_ref(input))
        },
        PhysNodeKind::MergeJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            pre_drop_schema,
            ..
        } => {
            let mut tmp_arena: Arena<AExpr> = Arena::with_capacity(2);
            let left_on_exprs = left_on
                .iter()
                .map(|on| ExprIR::from_column_name(on.clone(), &mut tmp_arena))
                .collect_vec();
            let right_on_exprs = right_on
                .iter()
                .map(|on| ExprIR::from_column_name(on.clone(), &mut tmp_arena))
                .collect_vec();
            let mut label = fmt_join_label(
                "merge-join",
                &fmt_exprs_to_label(&left_on_exprs, &tmp_arena, FormatExprStyle::NoAliases),
                &fmt_exprs_to_label(&right_on_exprs, &tmp_arena, FormatExprStyle::NoAliases),
                args,
            );
            fmt_join_projection(&mut label, pre_drop_schema.as_ref(), &phys_sm[node_key]);
            (label, &[*input_left, *input_right][..])
        },
        PhysNodeKind::InMemoryJoin {
            input_left,
            input_right,
            args,
            options,
        } => {
            let (left_on, right_on) = options.key_vecs();
            let label = fmt_join_label(
                "in-memory-join",
                &fmt_exprs_to_label(&left_on, expr_arena, FormatExprStyle::NoAliases),
                &fmt_exprs_to_label(&right_on, expr_arena, FormatExprStyle::NoAliases),
                args,
            );
            (label, &[*input_left, *input_right][..])
        },
        PhysNodeKind::EquiJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            ..
        }
        | PhysNodeKind::SemiAntiJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            output_bool: _,
            runtime_filters: _,
            estimated_rows: _,
            key_ranges: _,
            pre_drop_schema: _,
        } => {
            let base_label = match phys_sm[node_key].kind {
                PhysNodeKind::MergeJoin { .. } => "merge-join",
                PhysNodeKind::EquiJoin { .. } => "equi-join",
                PhysNodeKind::SemiAntiJoin {
                    output_bool: false, ..
                } if args.how.is_semi() => "semi-join",
                PhysNodeKind::SemiAntiJoin {
                    output_bool: false, ..
                } if args.how.is_anti() => "anti-join",
                PhysNodeKind::SemiAntiJoin {
                    output_bool: true, ..
                } if args.how.is_semi() => "is-in",
                PhysNodeKind::SemiAntiJoin {
                    output_bool: true, ..
                } if args.how.is_anti() => "is-not-in",
                _ => unreachable!(),
            };
            let mut label = fmt_join_label(
                base_label,
                &fmt_exprs_to_label(left_on, expr_arena, FormatExprStyle::NoAliases),
                &fmt_exprs_to_label(right_on, expr_arena, FormatExprStyle::NoAliases),
                args,
            );
            if let PhysNodeKind::EquiJoin {
                pre_drop_schema: Some(pre_drop_schema),
                ..
            }
            | PhysNodeKind::SemiAntiJoin {
                pre_drop_schema: Some(pre_drop_schema),
                ..
            } = &phys_sm[node_key].kind
            {
                let output_schema = phys_sm[node_key].output_schema(0);
                let mut projection_fmt = String::new();
                write!(
                    EscapeLabel(&mut projection_fmt),
                    "project {} / {}: {}",
                    output_schema.len(),
                    pre_drop_schema.len(),
                    output_schema.iter_names().join(", ")
                )
                .unwrap();
                label.push_str(&format!("\n{projection_fmt}"));
            }
            if let PhysNodeKind::EquiJoin {
                fused_predicate: Some(fused_predicate),
                ..
            } = &phys_sm[node_key].kind
            {
                let fused_predicate = fmt_exprs_to_label(
                    std::slice::from_ref(fused_predicate),
                    expr_arena,
                    FormatExprStyle::NoAliases,
                );
                label.push_str(&format!("\nfused predicate: {fused_predicate}"));
            }
            (label, &[*input_left, *input_right][..])
        },
        #[cfg(feature = "iejoin")]
        PhysNodeKind::RangeJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            pre_drop_schema,
            ..
        } => {
            let mut tmp_arena: Arena<AExpr> = Arena::with_capacity(3);
            let left_on_exprs = left_on
                .iter()
                .map(|on| ExprIR::from_column_name(on.clone(), &mut tmp_arena))
                .collect_vec();
            let right_on_exprs = right_on
                .iter()
                .map(|on| ExprIR::from_column_name(on.clone(), &mut tmp_arena))
                .collect_vec();
            let mut label = fmt_join_label(
                "range-join",
                &fmt_exprs_to_label(&left_on_exprs, &tmp_arena, FormatExprStyle::NoAliases),
                &fmt_exprs_to_label(&right_on_exprs, &tmp_arena, FormatExprStyle::NoAliases),
                args,
            );
            fmt_join_projection(&mut label, pre_drop_schema.as_ref(), &phys_sm[node_key]);
            (label, &[*input_left, *input_right][..])
        },
        PhysNodeKind::CrossJoin {
            input_left,
            input_right,
            fused_predicate,
            ..
        } => {
            let mut label = "cross-join".to_string();
            if let Some((predicate, joined_schema)) = fused_predicate {
                let predicate =
                    fmt_exprs_to_label(from_ref(predicate), expr_arena, FormatExprStyle::NoAliases);
                let schema = phys_sm[node_key].output_schema(0);
                write!(label, "\\nfused predicate: {predicate}").unwrap();
                write!(
                    EscapeLabel(&mut label),
                    "\nproject {} / {}: {}",
                    schema.len(),
                    joined_schema.len(),
                    schema.iter_names().join(", "),
                )
                .unwrap();
            }
            (label, &[*input_left, *input_right][..])
        },
        PhysNodeKind::AsOfJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            pre_drop_schema,
            ..
        } => {
            let mut label = fmt_join_label(
                "asof-join",
                &escape_graphviz(&left_on[..]),
                &escape_graphviz(&right_on[..]),
                args,
            );
            fmt_join_projection(&mut label, pre_drop_schema.as_ref(), &phys_sm[node_key]);
            (label, &[*input_left, *input_right][..])
        },
        #[cfg(feature = "merge_sorted")]
        PhysNodeKind::MergeSorted {
            input_left,
            input_right,
            ..
        } => ("merge-sorted".to_string(), &[*input_left, *input_right][..]),
        PhysNodeKind::Gather { input, idxs, .. } => ("gather".to_string(), &[*input, *idxs][..]),
        #[cfg(feature = "ewma")]
        PhysNodeKind::EwmMean { input, options: _ } => ("ewm-mean".to_string(), &[*input][..]),
        #[cfg(feature = "ewma")]
        PhysNodeKind::EwmSum { input, options: _ } => ("ewm-sum".to_string(), &[*input][..]),
        #[cfg(feature = "ewma")]
        PhysNodeKind::EwmVar { input, options: _ } => ("ewm-var".to_string(), &[*input][..]),
        #[cfg(feature = "ewma")]
        PhysNodeKind::EwmStd { input, options: _ } => ("ewm-std".to_string(), &[*input][..]),
        #[cfg(any(
            feature = "dtype-date",
            feature = "dtype-datetime",
            feature = "dtype-time"
        ))]
        PhysNodeKind::StrptimeInfer {
            input,
            dtype,
            ambiguous_is_raise,
            ..
        } => {
            let mut s = String::new();
            let mut f = EscapeLabel(&mut s);
            writeln!(f, "strptime-infer").unwrap();
            writeln!(f, "dtype: {dtype}").unwrap();
            let ambiguous = if *ambiguous_is_raise { "raise" } else { "null" };
            write!(f, "ambiguous: {ambiguous}").unwrap();
            (s, &[*input][..])
        },
    };

    let node_id = node_key.data().as_ffi();
    let style = NodeStyle::for_node_kind(kind);

    if let Some(attrs) = style.node_attrs() {
        out.push(format!("{node_id} [label=\"{label}\",{attrs}];"));
    } else {
        out.push(format!("{node_id} [label=\"{label}\"];"));
    }
    for input in inputs {
        visualize_plan_rec(input.node, phys_sm, expr_arena, visited, out);
        out.push(format!(
            "{} -> {};",
            input.node.data().as_ffi(),
            node_key.data().as_ffi()
        ));
    }
}

pub fn visualize_plan(
    root: PhysNodeKey,
    phys_sm: &DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_arena: &Arena<AExpr>,
) -> String {
    let mut visited: SecondaryMap<PhysNodeKey, ()> = SecondaryMap::new();
    let mut out = Vec::with_capacity(phys_sm.len() + 3);
    out.push("digraph polars {\nrankdir=\"BT\"\nnode [fontname=\"Monospace\"]".to_string());
    out.push(NodeStyle::legend());
    visualize_plan_rec(root, phys_sm, expr_arena, &mut visited, &mut out);
    out.push("}".to_string());
    out.join("\n")
}
