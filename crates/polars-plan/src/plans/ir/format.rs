use std::fmt::{self, Display, Formatter, Write};

use polars_core::frame::DataFrame;
use polars_core::prelude::SortMultipleOptions;
use polars_core::schema::Schema;
use polars_io::RowIndex;
use polars_utils::aliases::{InitHashMaps as _, PlIndexMap, PlIndexSet};
use polars_utils::format_list_truncated;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;
use polars_utils::unique_id::UniqueId;
use recursive::recursive;

use self::ir::dot::ScanSourcesDisplay;
use crate::dsl::deletion::DeletionFilesList;
use crate::dsl::dsl_resolver::ResolverExplainHeadingDisplay;
use crate::prelude::*;

const INDENT_INCREMENT: usize = 2;

pub struct IRDisplay<'a> {
    lp: IRPlanRef<'a>,
}

#[derive(Clone, Copy)]
pub struct ExprIRDisplay<'a> {
    pub(crate) root: &'a AExpr,
    pub(crate) output_name: &'a OutputName,
    pub(crate) expr_arena: &'a Arena<AExpr>,
}

impl<'a> ExprIRDisplay<'a> {
    pub fn display_node(node: Node, expr_arena: &'a Arena<AExpr>) -> Self {
        Self::display_aexpr(expr_arena.get(node), expr_arena)
    }

    pub fn display_aexpr(root: &'a AExpr, expr_arena: &'a Arena<AExpr>) -> Self {
        Self {
            root,
            output_name: &OutputName::None,
            expr_arena,
        }
    }
}

/// Utility structure to display several [`ExprIR`]'s in a nice way
pub(crate) struct ExprIRSliceDisplay<'a, T: AsExpr> {
    pub(crate) exprs: &'a [T],
    pub(crate) expr_arena: &'a Arena<AExpr>,
}

pub(crate) trait AsExpr {
    fn node(&self) -> Node;
    fn output_name(&self) -> &OutputName;
}

impl AsExpr for Node {
    fn node(&self) -> Node {
        *self
    }
    fn output_name(&self) -> &OutputName {
        &OutputName::None
    }
}

impl AsExpr for ExprIR {
    fn node(&self) -> Node {
        self.node()
    }
    fn output_name(&self) -> &OutputName {
        self.output_name_inner()
    }
}

pub(crate) struct WindowHeaderDisplay<'a> {
    pub(crate) partition_by: &'a [PlSmallStr],
    pub(crate) order_by: Option<&'a (Vec<PlSmallStr>, SortMultipleOptions)>,
    pub(crate) maintain_order: bool,
    pub(crate) ordered_eval: bool,
    pub(crate) top_k: Option<&'a WindowTopK>,
}

impl Display for WindowHeaderDisplay<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "WINDOW[maintain_order: {}, ordered_eval: {}",
            self.maintain_order, self.ordered_eval
        )?;
        if let Some(top_k) = self.top_k {
            write!(f, ", top_k: {}", top_k.k)?;
        }
        f.write_str("] PARTITION BY [")?;
        for (i, name) in self.partition_by.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "\"{name}\"")?;
        }
        f.write_char(']')?;
        if let Some((names, options)) = self.order_by {
            f.write_str(" ORDER BY ")?;
            for (i, name) in names.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "\"{name}\"")?;
                if options.descending[i] {
                    f.write_str(" DESC")?;
                }
                if options.nulls_last[i] {
                    f.write_str(" NULLS LAST")?;
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_scan(
    f: &mut dyn fmt::Write,
    name: &str,
    scan_type: Option<&FileScanIR>,
    sources: &ScanSources,
    indent: usize,
    n_columns: usize,
    total_columns: usize,
    field_selection: Option<&ScanFieldSelection>,
    row_estimation: Option<u64>,
    predicate: &Option<ExprIRDisplay<'_>>,
    pre_slice: Option<Slice>,
    row_index: Option<&RowIndex>,
    deletion_files: Option<&DeletionFilesList>,
    row_lineage_columns: &[&str],
) -> fmt::Result {
    write!(
        f,
        "{:indent$}{name} SCAN {}",
        "",
        ScanSourcesDisplay(sources),
    )?;

    if let Some(FileScanIR::ExternalReaderBuilder { external }) = scan_type {
        let props = match external.explain_properties() {
            Ok(x) => x,
            Err(e) => PlIndexMap::from_iter([(
                "Error:".into(),
                format!("failed explain_properties(): {e:?}"),
            )]),
        };

        let indent = indent + INDENT_INCREMENT;

        for (k, v) in props {
            writeln!(f)?;
            // One line per property. This is text, not a graph label: quotes stay as they are.
            let v = v.replace('\n', "\\n");
            write!(f, "{:indent$}{k}: {v}", "")?;
        }
    }

    let total_columns = total_columns - usize::from(row_index.is_some());
    if n_columns != usize::MAX {
        write!(
            f,
            "\n{:indent$}PROJECT {n_columns}/{total_columns} COLUMNS",
            "",
        )?;
    } else {
        write!(f, "\n{:indent$}PROJECT */{total_columns} COLUMNS", "")?;
    }
    if let Some(field_selection) = field_selection {
        write!(f, "\n{:indent$}PROJECT FIELDS: {field_selection}", "")?;
    }
    if let Some(predicate) = predicate {
        write!(f, "\n{:indent$}SELECTION: {predicate}", "")?;
    }
    if let Some(pre_slice) = pre_slice {
        write!(f, "\n{:indent$}SLICE: {pre_slice:?}", "")?;
    }
    if let Some(row_index) = row_index {
        write!(f, "\n{:indent$}ROW_INDEX: {}", "", row_index.name)?;
        if row_index.offset != 0 {
            write!(f, " (offset: {})", row_index.offset)?;
        }
    }
    if let Some(deletion_files) = deletion_files {
        write!(f, "\n{deletion_files}")?;
    }
    if !row_lineage_columns.is_empty() {
        write!(
            f,
            "\n{:indent$}ROW_LINEAGE: {}",
            "",
            row_lineage_columns.join(", ")
        )?;
    }
    if let Some(row_estimation) = row_estimation {
        write!(f, "\n{:indent$}ESTIMATED ROWS: {row_estimation}", "")?;
    }
    Ok(())
}

impl<'a> IRDisplay<'a> {
    pub fn new(lp: IRPlanRef<'a>) -> Self {
        Self { lp }
    }

    fn root(&self) -> &IR {
        self.lp.root()
    }

    fn with_root(&self, root: Node) -> Self {
        Self {
            lp: self.lp.with_root(root),
        }
    }

    fn display_expr(&self, root: &'a ExprIR) -> ExprIRDisplay<'a> {
        ExprIRDisplay {
            root: self.lp.expr_arena.get(root.node()),
            output_name: root.output_name_inner(),
            expr_arena: self.lp.expr_arena,
        }
    }

    fn display_expr_slice<'s>(&self, exprs: &'s [ExprIR]) -> ExprIRSliceDisplay<'s, ExprIR>
    where
        'a: 's,
    {
        ExprIRSliceDisplay {
            exprs,
            expr_arena: self.lp.expr_arena,
        }
    }

    #[recursive]
    fn _format(
        &self,
        f: &mut Formatter,
        indent: usize,
        seen_caches: &mut PlIndexSet<UniqueId>,
    ) -> fmt::Result {
        if indent != 0 {
            writeln!(f)?;
        }

        let sub_indent = indent + INDENT_INCREMENT;
        use IR::*;

        let ir_node = self.root();
        let output_schema = ir_node.schema(self.lp.lp_arena);
        let output_schema = output_schema.as_ref();
        match ir_node {
            Cache { input, id } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                if seen_caches.insert(*id) {
                    self.with_root(*input)._format(f, sub_indent, seen_caches)?;
                }
                Ok(())
            },
            Union { inputs, options } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                let name = if let Some(slice) = options.slice {
                    format!(
                        "SLICED UNION[maintain_order: {0}]: {1}",
                        options.maintain_order,
                        slice.fmt_tuple()
                    )
                } else {
                    format!("UNION[maintain_order: {0}]", options.maintain_order)
                };

                // 3 levels of indentation
                // - 0 => UNION ... END UNION
                // - 1 => PLAN 0, PLAN 1, ... PLAN N
                // - 2 => actual formatting of plans
                let sub_sub_indent = sub_indent + INDENT_INCREMENT;
                for (i, plan) in inputs.iter().enumerate() {
                    write!(f, "\n{:sub_indent$}PLAN {i}:", "")?;
                    self.with_root(*plan)
                        ._format(f, sub_sub_indent, seen_caches)?;
                }
                write!(f, "\n{:indent$}END {name}", "")
            },
            HConcat { inputs, .. } => {
                let sub_sub_indent = sub_indent + INDENT_INCREMENT;
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                for (i, plan) in inputs.iter().enumerate() {
                    write!(f, "\n{:sub_indent$}PLAN {i}:", "")?;
                    self.with_root(*plan)
                        ._format(f, sub_sub_indent, seen_caches)?;
                }
                write!(f, "\n{:indent$}END HCONCAT", "")
            },
            GroupBy { input, .. } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                write!(f, "\n{:sub_indent$}FROM", "")?;
                self.with_root(*input)._format(f, sub_indent, seen_caches)?;
                Ok(())
            },
            Join {
                input_left,
                input_right,
                options,
                ..
            } => {
                let (left_keys, right_keys) = options.options.key_vecs();
                let left_on = self.display_expr_slice(&left_keys);
                let right_on = self.display_expr_slice(&right_keys);
                let build_side = match &options.args.build_side {
                    Some(side) => format!("\n{:indent$}BUILD SIDE: {side:?}", ""),
                    None => String::new(),
                };

                // Fused cross + filter (show as nested loop join)
                if let JoinTypeOptionsIR::CrossAndFilter { predicate } = &options.options {
                    let predicate = self.display_expr(predicate);
                    let how = &options.args.how;
                    let name = if matches!(how, JoinType::Cross | JoinType::Inner) {
                        "NESTED LOOP".to_string()
                    } else {
                        format!("{how} NESTED LOOP")
                    };
                    write!(f, "{:indent$}{name} JOIN ON {predicate}:{build_side}", "")?;
                    write!(f, "\n{:indent$}LEFT PLAN:", "")?;
                    self.with_root(*input_left)
                        ._format(f, sub_indent, seen_caches)?;
                    write!(f, "\n{:indent$}RIGHT PLAN:", "")?;
                    self.with_root(*input_right)
                        ._format(f, sub_indent, seen_caches)?;
                    write!(f, "\n{:indent$}END {name} JOIN", "")
                } else {
                    let how = &options.args.how;
                    let fused_predicate = match options.options.fused_predicate() {
                        Some(fused_predicate) => {
                            format!(
                                "\n{:indent$}FUSED PREDICATE: {}",
                                "",
                                self.display_expr(fused_predicate)
                            )
                        },
                        None => String::new(),
                    };
                    write!(f, "{:indent$}{how} JOIN:{build_side}{fused_predicate}", "")?;
                    write!(f, "\n{:indent$}LEFT PLAN ON: {left_on}", "")?;
                    self.with_root(*input_left)
                        ._format(f, sub_indent, seen_caches)?;
                    write!(f, "\n{:indent$}RIGHT PLAN ON: {right_on}", "")?;
                    self.with_root(*input_right)
                        ._format(f, sub_indent, seen_caches)?;
                    write!(f, "\n{:indent$}END {how} JOIN", "")
                }
            },
            MapFunction { input, .. } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                self.with_root(*input)._format(f, sub_indent, seen_caches)
            },
            SinkMultiple { inputs } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;

                // 3 levels of indentation
                // - 0 => SINK_MULTIPLE ... END SINK_MULTIPLE
                // - 1 => PLAN 0, PLAN 1, ... PLAN N
                // - 2 => actual formatting of plans
                let sub_sub_indent = sub_indent + 2;
                for (i, plan) in inputs.iter().enumerate() {
                    write!(f, "\n{:sub_indent$}PLAN {i}:", "")?;
                    self.with_root(*plan)
                        ._format(f, sub_sub_indent, seen_caches)?;
                }
                write!(f, "\n{:indent$}END SINK_MULTIPLE", "")
            },
            #[cfg(feature = "merge_sorted")]
            MergeSorted {
                input_left,
                input_right,
                ..
            } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                write!(f, ":")?;

                write!(f, "\n{:indent$}LEFT PLAN:", "")?;
                self.with_root(*input_left)
                    ._format(f, sub_indent, seen_caches)?;
                write!(f, "\n{:indent$}RIGHT PLAN:", "")?;
                self.with_root(*input_right)
                    ._format(f, sub_indent, seen_caches)?;
                write!(f, "\n{:indent$}END MERGE_SORTED", "")
            },
            Recursive { anchor, step, .. } => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                write!(f, ":")?;

                write!(f, "\n{:indent$}ANCHOR:", "")?;
                self.with_root(*anchor)
                    ._format(f, sub_indent, seen_caches)?;
                write!(f, "\n{:indent$}STEP:", "")?;
                self.with_root(*step)._format(f, sub_indent, seen_caches)?;
                write!(f, "\n{:indent$}END RECURSIVE", "")
            },
            ir_node => {
                write_ir_non_recursive(f, ir_node, self.lp.expr_arena, output_schema, indent)?;
                for input in ir_node.inputs() {
                    self.with_root(input)._format(f, sub_indent, seen_caches)?;
                }
                Ok(())
            },
        }
    }
}

impl<'a> ExprIRDisplay<'a> {
    fn with_slice<T: AsExpr>(&self, exprs: &'a [T]) -> ExprIRSliceDisplay<'a, T> {
        ExprIRSliceDisplay {
            exprs,
            expr_arena: self.expr_arena,
        }
    }

    fn with_root<T: AsExpr>(&self, root: &'a T) -> Self {
        Self {
            root: self.expr_arena.get(root.node()),
            output_name: root.output_name(),
            expr_arena: self.expr_arena,
        }
    }

    fn parenthesize_if_binexpr(self) -> impl Display + 'a {
        std::fmt::from_fn(move |f| {
            if let AExpr::BinaryExpr { .. } = self.root {
                write!(f, "({self})")
            } else {
                write!(f, "{self}")
            }
        })
    }
}

impl Display for IRDisplay<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut seen_caches = PlIndexSet::new();
        self._format(f, 0, &mut seen_caches)
    }
}

impl fmt::Debug for IRDisplay<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self, f)
    }
}

impl<T: AsExpr> Display for ExprIRSliceDisplay<'_, T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        // Display items in slice delimited by a comma

        use std::fmt::Write;

        let mut iter = self.exprs.iter();

        f.write_char('[')?;
        if let Some(fst) = iter.next() {
            let fst = ExprIRDisplay {
                root: self.expr_arena.get(fst.node()),
                output_name: fst.output_name(),
                expr_arena: self.expr_arena,
            };
            write!(f, "{fst}")?;
        }

        for expr in iter {
            let expr = ExprIRDisplay {
                root: self.expr_arena.get(expr.node()),
                output_name: expr.output_name(),
                expr_arena: self.expr_arena,
            };
            write!(f, ", {expr}")?;
        }

        f.write_char(']')?;

        Ok(())
    }
}

impl<T: AsExpr> fmt::Debug for ExprIRSliceDisplay<'_, T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}

impl Display for ExprIRDisplay<'_> {
    #[recursive]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let root = self.root;

        let has_alias = matches!(self.output_name, OutputName::Alias(_));
        use AExpr::*;
        match root {
            Element => f.write_str("element()"),
            #[cfg(feature = "dynamic_group_by")]
            Rolling {
                function,
                index_column,
                period,
                offset,
                closed_window: _,
            } => {
                let function = self.with_root(function).parenthesize_if_binexpr();
                let index_column = self.with_root(index_column);
                write!(
                    f,
                    "{function}.rolling(by='{index_column}', offset={offset}, period={period})",
                )
            },
            Over {
                function,
                partition_by,
                order_by,
                mapping: _,
                may_reorder: _,
            } => {
                let function = self.with_root(function).parenthesize_if_binexpr();
                let partition_by = self.with_slice(partition_by);
                if let Some((order_by, _)) = order_by {
                    let order_by = self.with_root(order_by).parenthesize_if_binexpr();
                    write!(
                        f,
                        "{function}.over(partition_by: {partition_by}, order_by: {order_by})"
                    )
                } else {
                    write!(f, "{function}.over({partition_by})")
                }
            },
            Len => write!(f, "len()"),
            Explode { expr, options } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                write!(f, "{expr}.explode(")?;
                match (options.empty_as_null, options.keep_nulls) {
                    (true, true) => {},
                    (true, false) => f.write_str("keep_nulls=false")?,
                    (false, true) => f.write_str("empty_as_null=false")?,
                    (false, false) => f.write_str("empty_as_null=false, keep_nulls=false")?,
                }
                f.write_char(')')
            },
            Column(name) | EvalColumn(name) => write!(f, "col(\"{name}\")"),
            #[cfg(feature = "dtype-union")]
            UnionMatchInput(input) => match input {
                UnionMatchCapture::Column(name) => write!(f, "col(\"{name}\")"),
                UnionMatchCapture::Field(name) => write!(f, "field(\"{name}\")"),
                UnionMatchCapture::Element => f.write_str("element()"),
            },
            #[cfg(feature = "dtype-struct")]
            StructField(name) => write!(f, "field(\"{name}\")"),
            Literal(v) => write!(f, "{v:?}"),
            BinaryExpr { left, op, right } => {
                let left = self.with_root(left).parenthesize_if_binexpr();
                let right = self.with_root(right).parenthesize_if_binexpr();
                let fmt = format_args!("{left} {op:?} {right}");
                if has_alias {
                    write!(f, "({fmt})")
                } else {
                    f.write_fmt(fmt)
                }
            },
            Sort { expr, options } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                let order = if options.descending { "desc" } else { "asc" };
                if let Some(limit) = options.limit {
                    write!(f, "{expr}.sort({order}, limit={limit})")
                } else {
                    write!(f, "{expr}.sort({order})")
                }
            },
            SortBy {
                expr,
                by,
                sort_options,
            } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                let by = self.with_slice(by);
                write!(f, "{expr}.sort_by(by={by}, sort_option={sort_options:?})",)
            },
            Filter { input, by } => {
                let input = self.with_root(input).parenthesize_if_binexpr();
                let by = self.with_root(by);

                write!(f, "{input}.filter({by})")
            },
            Gather {
                expr,
                idx,
                returns_scalar,
                null_on_oob: _,
            } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                let idx = self.with_root(idx);
                expr.fmt(f)?;

                if *returns_scalar {
                    write!(f, ".get({idx})")
                } else {
                    write!(f, ".gather({idx})")
                }
            },
            Agg(agg) => {
                use IRAggExpr::*;
                match agg {
                    Min {
                        input,
                        propagate_nans,
                        propagate_nulls,
                    } => {
                        self.with_root(input).parenthesize_if_binexpr().fmt(f)?;
                        let name = if *propagate_nans { "nan_min" } else { "min" };
                        if *propagate_nulls {
                            write!(f, ".{name}(propagate_nulls)")
                        } else {
                            write!(f, ".{name}()")
                        }
                    },
                    Max {
                        input,
                        propagate_nans,
                        propagate_nulls,
                    } => {
                        self.with_root(input).parenthesize_if_binexpr().fmt(f)?;
                        let name = if *propagate_nans { "nan_max" } else { "max" };
                        if *propagate_nulls {
                            write!(f, ".{name}(propagate_nulls)")
                        } else {
                            write!(f, ".{name}()")
                        }
                    },
                    Median(expr) => write!(
                        f,
                        "{}.median()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    Mean(expr) => write!(
                        f,
                        "{}.mean()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    First(expr) => write!(
                        f,
                        "{}.first()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    FirstNonNull(expr) => write!(
                        f,
                        "{}.first_non_null()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    Last(expr) => write!(
                        f,
                        "{}.last()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    LastNonNull(expr) => write!(
                        f,
                        "{}.last_non_null()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    Item { input, allow_empty } => {
                        self.with_root(input).parenthesize_if_binexpr().fmt(f)?;
                        if *allow_empty {
                            write!(f, ".item(allow_empty=true)")
                        } else {
                            write!(f, ".item()")
                        }
                    },
                    Implode {
                        input,
                        maintain_order,
                    } => {
                        if *maintain_order {
                            write!(
                                f,
                                "{}.implode()",
                                self.with_root(input).parenthesize_if_binexpr()
                            )
                        } else {
                            write!(
                                f,
                                "{}.implode(maintain_order=false)",
                                self.with_root(input).parenthesize_if_binexpr()
                            )
                        }
                    },
                    NUnique(expr) => write!(
                        f,
                        "{}.n_unique()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    Sum {
                        input,
                        null_on_empty,
                    } => {
                        self.with_root(input).parenthesize_if_binexpr().fmt(f)?;
                        if *null_on_empty {
                            write!(f, ".sum(null_on_empty=true)")
                        } else {
                            write!(f, ".sum()")
                        }
                    },
                    Count {
                        input,
                        include_nulls: false,
                    } => write!(
                        f,
                        "{}.count()",
                        self.with_root(input).parenthesize_if_binexpr()
                    ),
                    Count {
                        input,
                        include_nulls: true,
                    } => write!(
                        f,
                        "{}.len()",
                        self.with_root(input).parenthesize_if_binexpr()
                    ),
                    Var(expr, _) => write!(
                        f,
                        "{}.var()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                    Std(expr, _) => write!(
                        f,
                        "{}.std()",
                        self.with_root(expr).parenthesize_if_binexpr()
                    ),
                }
            },
            Cast {
                expr,
                dtype,
                options,
            } => {
                self.with_root(expr).parenthesize_if_binexpr().fmt(f)?;
                if options.is_strict() {
                    write!(f, ".strict_cast({dtype:?})")
                } else {
                    write!(f, ".cast({dtype:?})")
                }
            },
            Ternary {
                predicate,
                truthy,
                falsy,
            } => {
                let predicate = self.with_root(predicate);
                let truthy = self.with_root(truthy);
                let falsy = self.with_root(falsy);
                write!(f, "when({predicate}).then({truthy}).otherwise({falsy})",)
            },
            Function {
                input, function, ..
            } => {
                let fst = self.with_root(&input[0]).parenthesize_if_binexpr();
                fst.fmt(f)?;
                if input.len() >= 2 {
                    write!(f, ".{function}({})", self.with_slice(&input[1..]))
                } else {
                    write!(f, ".{function}()")
                }
            },
            AnonymousFunction { input, fmt_str, .. } | AnonymousAgg { input, fmt_str, .. } => {
                let fst = self.with_root(&input[0]).parenthesize_if_binexpr();
                fst.fmt(f)?;
                if input.len() >= 2 {
                    write!(f, ".{fmt_str}({})", self.with_slice(&input[1..]))
                } else {
                    write!(f, ".{fmt_str}()")
                }
            },
            Eval {
                expr,
                evaluation,
                variant,
                columns: _,
            } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                let evaluation = self.with_root(evaluation);
                match variant {
                    EvalVariant::List => write!(f, "{expr}.list.eval({evaluation})"),
                    EvalVariant::ListAgg => write!(f, "{expr}.list.agg({evaluation})"),
                    EvalVariant::Array { as_list: false } => {
                        write!(f, "{expr}.array.eval({evaluation})")
                    },
                    EvalVariant::Array { as_list: true } => {
                        write!(f, "{expr}.array.eval({evaluation}, as_list=true)")
                    },
                    EvalVariant::ArrayAgg => write!(f, "{expr}.array.agg({evaluation})"),
                    EvalVariant::Cumulative { min_samples } => write!(
                        f,
                        "{expr}.cumulative_eval({evaluation}, min_samples={min_samples})"
                    ),
                }
            },
            #[cfg(feature = "dtype-struct")]
            StructEval {
                expr,
                evaluation,
                variant,
            } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                let evaluation = self.with_slice(evaluation);
                let name = variant.to_name();
                write!(f, "{expr}.{name}({evaluation})")
            },
            #[cfg(feature = "dtype-union")]
            UnionMatch {
                expr,
                names,
                arms,
                default,
                inputs: _,
            } => {
                let expr = self.with_root(expr).parenthesize_if_binexpr();
                write!(f, "{expr}.union.match(")?;
                for (i, (name, arm)) in names.iter().zip(arms).enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{name}={}", self.with_root(arm))?;
                }
                if let Some(default) = default {
                    let sep = if names.is_empty() { "" } else { ", " };
                    write!(f, "{sep}default={}", self.with_root(default))?;
                }
                f.write_str(")")
            },
            Slice {
                input,
                offset,
                length,
            } => {
                let input = self.with_root(input).parenthesize_if_binexpr();
                let offset = self.with_root(offset).parenthesize_if_binexpr();
                let length = self.with_root(length).parenthesize_if_binexpr();

                write!(f, "{input}.slice(offset={offset}, length={length})")
            },
        }?;

        match self.output_name {
            OutputName::None => {},
            OutputName::LiteralLhs(_) => {},
            OutputName::ColumnLhs(_) => {},
            #[cfg(feature = "dtype-struct")]
            OutputName::Field(_) => {},
            OutputName::Alias(name) => {
                if root.to_name(self.expr_arena) != name {
                    write!(f, r#".alias("{name}")"#)?;
                }
            },
        }

        Ok(())
    }
}

impl fmt::Debug for ExprIRDisplay<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}

pub(crate) struct ColumnsDisplay<'a>(pub(crate) &'a Schema);

impl fmt::Display for ColumnsDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.0.len();
        let mut iter_names = self.0.iter_names().enumerate();

        const MAX_LEN: usize = 32;
        const ADD_PER_ITEM: usize = 4;

        let mut current_len = 0;

        if let Some((_, fst)) = iter_names.next() {
            write!(f, "\"{fst}\"")?;

            current_len += fst.len() + ADD_PER_ITEM;
        }

        for (i, col) in iter_names {
            current_len += col.len() + ADD_PER_ITEM;

            if current_len > MAX_LEN {
                write!(f, ", ... {} other ", len - i)?;
                if len - i == 1 {
                    f.write_str("column")?;
                } else {
                    f.write_str("columns")?;
                }

                break;
            }

            write!(f, ", \"{col}\"")?;
        }

        Ok(())
    }
}

impl fmt::Debug for Operator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}

impl fmt::Debug for LiteralValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use LiteralValue::*;

        match self {
            Self::Scalar(sc) => write!(f, "{}", sc.value()),
            Self::Series(s) => {
                let name = s.name();
                if name.is_empty() {
                    write!(f, "Series")
                } else {
                    write!(f, "Series[{name}]")
                }
            },
            Range(range) => fmt::Debug::fmt(range, f),
            Dyn(d) => fmt::Debug::fmt(d, f),
        }
    }
}

impl fmt::Debug for DynLiteralValue {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "dyn int: {v}"),
            Self::Float(v) => write!(f, "dyn float: {v}"),
            Self::Str(v) => write!(f, "dyn str: {v}"),
            Self::List(_) => todo!(),
        }
    }
}

impl fmt::Debug for RangeLiteralValue {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "range({}, {})", self.low, self.high)
    }
}

pub fn write_ir_non_recursive(
    f: &mut dyn fmt::Write,
    ir: &IR,
    expr_arena: &Arena<AExpr>,
    output_schema: &Schema,
    indent: usize,
) -> fmt::Result {
    match ir {
        #[cfg(feature = "python")]
        IR::PythonScan { options } => {
            let total_columns = options.schema.len();
            let n_columns = options
                .with_columns
                .as_ref()
                .map(|s| s.len())
                .unwrap_or(usize::MAX);

            let predicate = match &options.predicate {
                PythonPredicate::Polars(e) => Some(e.display(expr_arena)),
                PythonPredicate::PyArrow { .. } => None,
                PythonPredicate::None => None,
            };
            let header_name = if let Some(name) = &options.explain_name {
                format!("PYTHON[{name}]")
            } else {
                "PYTHON".to_string()
            };

            write_scan(
                f,
                &header_name,
                None,
                &ScanSources::default(),
                indent,
                n_columns,
                total_columns,
                None,
                None,
                &predicate,
                options
                    .n_rows
                    .map(|len| polars_utils::slice_enum::Slice::Positive { offset: 0, len }),
                None,
                None,
                &[],
            )?;

            if let Some(detail) = &options.explain_detail {
                write!(f, "\n{:indent$}INFO: {}", "", detail)?;
            }

            Ok(())
        },
        IR::Slice { input: _, slice } => {
            write!(f, "{:indent$}SLICE[{slice}]", "")
        },
        IR::Filter {
            input: _,
            predicate,
        } => {
            let predicate = predicate.display(expr_arena);
            // this one is writeln because we don't increase indent (which inserts a line)
            write!(f, "{:indent$}FILTER {predicate}", "")?;
            write!(f, "\n{:indent$}FROM", "")
        },
        IR::Scan {
            sources,
            file_info,
            predicate,
            predicate_file_skip_applied: _,
            scan_type,
            unified_scan_args,
            hive_parts: _,
            output_schema: _,
            maintain_order: _,
        } => {
            let n_columns = unified_scan_args
                .projection
                .as_ref()
                .map(|columns| columns.len())
                .unwrap_or(usize::MAX);

            let row_estimation = file_info.stats.rows.value();

            let predicate = predicate.as_ref().map(|p| p.display(expr_arena));
            // The lineage names the scan still computes, also those only the predicate reads.
            let row_lineage_columns: Vec<&str> = (unified_scan_args.source_metadata.row_lineage)
                .iter()
                .flat_map(|lineage| lineage.column_names())
                .map(|name| name.as_str())
                .collect();

            write_scan(
                f,
                scan_type.name(),
                Some(&**scan_type),
                sources,
                indent,
                n_columns,
                file_info.schema.len(),
                unified_scan_args.field_selection.as_deref(),
                row_estimation,
                &predicate,
                unified_scan_args.pre_slice,
                unified_scan_args.row_index.as_ref(),
                unified_scan_args.deletion_files.as_ref(),
                &row_lineage_columns,
            )
        },
        IR::DataFrameScan {
            df: _,
            schema,
            output_schema,
        } => {
            let total_columns = schema.len();
            let (n_columns, projected) = if let Some(schema) = output_schema {
                (
                    format!("{}", schema.len()),
                    format_list_truncated!(schema.iter_names(), 4, '"'),
                )
            } else {
                ("*".to_string(), "".to_string())
            };
            write!(
                f,
                "{:indent$}DF {}; PROJECT{} {}/{} COLUMNS",
                "",
                format_list_truncated!(schema.iter_names(), 4, '"'),
                projected,
                n_columns,
                total_columns,
            )
        },
        IR::SimpleProjection { input: _, columns } => {
            let num_columns = columns.as_ref().len();
            let total_columns = output_schema.len();

            let columns = ColumnsDisplay(columns.as_ref());
            write!(
                f,
                "{:indent$}simple π {num_columns}/{total_columns} [{columns}]",
                ""
            )
        },
        IR::Select {
            input: _,
            expr,
            schema: _,
            options: _,
        } => {
            // @NOTE: Maybe there should be a clear delimiter here?
            let exprs = ExprIRSliceDisplay {
                exprs: expr,
                expr_arena,
            };
            write!(f, "{:indent$}SELECT {exprs}", "")?;
            Ok(())
        },
        IR::Sort {
            input: _,
            by_column,
            slice,
            sort_options,
        } => {
            write!(f, "{:indent$}", "")?;

            f.write_str("SORT BY ")?;

            if slice.is_some()
                || sort_options.maintain_order
                || sort_options.descending.iter().any(|v| *v)
                || sort_options.nulls_last.iter().any(|v| *v)
            {
                f.write_char('[')?;

                let mut comma = false;
                if let Some((s, dyn_pred)) = slice {
                    write!(f, "slice: {}", s.fmt_tuple())?;
                    if let Some(dyn_pred) = &dyn_pred {
                        write!(f, ", {dyn_pred:?}")?;
                    }
                    comma = true;
                }
                if sort_options.maintain_order {
                    if comma {
                        f.write_str(", ")?;
                    }
                    f.write_str("maintain_order: true")?;
                    comma = true;
                }
                if sort_options.descending.iter().any(|v| *v) {
                    if comma {
                        f.write_str(", ")?;
                    }
                    write!(f, "descending: {:?}", sort_options.descending.as_slice())?;
                    comma = true;
                }
                if sort_options.nulls_last.iter().any(|v| *v) {
                    if comma {
                        f.write_str(", ")?;
                    }
                    write!(f, "nulls_last: {:?}", sort_options.nulls_last.as_slice())?;
                }

                f.write_str("] ")?;
            }

            write!(
                f,
                "{}",
                ExprIRSliceDisplay {
                    exprs: by_column,
                    expr_arena,
                }
            )
        },
        IR::Cache { input: _, id } => write!(f, "{:indent$}CACHE[id: {id}]", ""),
        IR::GroupBy {
            input: _,
            keys,
            aggs,
            schema: _,
            maintain_order,
            options: _,
            apply,
        } => write_group_by(
            f,
            indent,
            expr_arena,
            keys,
            aggs,
            apply.as_ref(),
            *maintain_order,
        ),
        IR::Join {
            input_left: _,
            input_right: _,
            schema: _,
            options,
        } => {
            let (left_keys, right_keys) = options.options.key_vecs();
            let left_on = ExprIRSliceDisplay {
                exprs: &left_keys,
                expr_arena,
            };
            let right_on = ExprIRSliceDisplay {
                exprs: &right_keys,
                expr_arena,
            };

            // Fused cross + filter (show as nested loop join)
            if let JoinTypeOptionsIR::CrossAndFilter { predicate } = &options.options {
                let predicate = predicate.display(expr_arena);
                write!(f, "{:indent$}NESTED_LOOP JOIN ON {predicate}", "")?;
            } else {
                let how = &options.args.how;
                write!(f, "{:indent$}{how} JOIN", "")?;
                write!(f, "\n{:indent$}LEFT PLAN ON: {left_on}", "")?;
                write!(f, "\n{:indent$}RIGHT PLAN ON: {right_on}", "")?;
                if let Some(fused_predicate) = options.options.fused_predicate() {
                    let fused_predicate = fused_predicate.display(expr_arena);
                    write!(f, "\n{:indent$}FUSED PREDICATE: {fused_predicate}", "")?;
                }
            }

            Ok(())
        },
        IR::Gather {
            input: _,
            idxs: _,
            null_on_oob,
        } => {
            write!(f, "{:indent$}GATHER[null_on_oob: {null_on_oob}]", "")
        },
        IR::HStack {
            input: _,
            exprs,
            schema: _,
            options: _,
        } => {
            // @NOTE: Maybe there should be a clear delimiter here?
            let exprs = ExprIRSliceDisplay { exprs, expr_arena };

            write!(f, "{:indent$} WITH_COLUMNS:", "",)?;
            write!(f, "\n{:indent$} {exprs} ", "")
        },
        IR::Window {
            input: _,
            partition_by,
            order_by,
            exprs,
            schema: _,
            maintain_order,
            ordered_eval,
            top_k,
        } => {
            let header = WindowHeaderDisplay {
                partition_by,
                order_by: order_by.as_ref(),
                maintain_order: *maintain_order,
                ordered_eval: *ordered_eval,
                top_k: top_k.as_ref(),
            };
            let exprs = ExprIRSliceDisplay { exprs, expr_arena };
            write!(f, "{:indent$}{header}:", "")?;
            write!(f, "\n{:indent$} {exprs} ", "")
        },
        IR::Distinct { input: _, options } => {
            write!(
                f,
                "{:indent$}UNIQUE[maintain_order: {:?}, keep_strategy: {:?}] BY {:?}",
                "", options.maintain_order, options.keep_strategy, options.subset
            )
        },
        IR::MapFunction { input: _, function } => write!(f, "{:indent$}{function}", ""),
        IR::Union { inputs: _, options } => {
            let name = if let Some(slice) = options.slice {
                format!(
                    "SLICED UNION[maintain_order: {0}]: {1}",
                    options.maintain_order,
                    slice.fmt_tuple()
                )
            } else {
                format!("UNION[maintain_order: {0}]", options.maintain_order)
            };
            write!(f, "{:indent$}{name}", "")
        },
        IR::HConcat {
            inputs: _,
            schema: _,
            options: _,
        } => write!(f, "{:indent$}HCONCAT", ""),
        IR::Sink { input: _, payload } => {
            let name = match payload {
                SinkTypeIR::Memory { .. } => "SINK (memory)",
                SinkTypeIR::Callback { .. } => "SINK (callback)",
                SinkTypeIR::File { .. } => "SINK (file)",
                SinkTypeIR::Partitioned { .. } => "SINK (partition)",
            };
            write!(f, "{:indent$}{name}", "")
        },
        IR::SinkMultiple { inputs: _ } => write!(f, "{:indent$}SINK_MULTIPLE", ""),
        #[cfg(feature = "merge_sorted")]
        IR::MergeSorted {
            input_left: _,
            input_right: _,
            key,
            maintain_order,
        } => write!(
            f,
            "{:indent$}MERGE SORTED[maintain_order: {}] ON [{}]",
            "",
            maintain_order,
            key.iter()
                .map(|k| format!("'{k}'"))
                .collect::<Vec<_>>()
                .join(", "),
        ),
        IR::Recursive { id, .. } => write!(f, "{:indent$}RECURSIVE[id: {id}]", ""),
        IR::WorkingTableScan { id, .. } => write!(f, "{:indent$}WORKING TABLE[id: {id}]", ""),
        IR::UnoptimizedDispatch {
            inputs: _,
            arg_map: _,
            operation,
        } => write!(f, "{:indent$}DISPATCH {operation}", ""),
        IR::Resolver {
            resolver,
            resolved_dsl,
            ..
        } => {
            write!(
                f,
                "{}",
                ResolverExplainHeadingDisplay {
                    indent,
                    resolver,
                    resolved_dsl
                }
            )
        },
        IR::Invalid => write!(f, "{:indent$}INVALID", ""),
    }
}

pub fn write_group_by(
    f: &mut dyn fmt::Write,
    indent: usize,
    expr_arena: &Arena<AExpr>,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    apply: Option<&PlanCallback<DataFrame, DataFrame>>,
    maintain_order: bool,
) -> fmt::Result {
    let sub_indent = indent + INDENT_INCREMENT;
    let keys = ExprIRSliceDisplay {
        exprs: keys,
        expr_arena,
    };
    write!(
        f,
        "{:indent$}AGGREGATE[maintain_order: {}]",
        "", maintain_order
    )?;
    if apply.is_some() {
        write!(f, "\n{:sub_indent$}MAP_GROUPS BY {keys}", "")?;
        write!(f, "\n{:sub_indent$}FROM", "")?;
    } else {
        let aggs = ExprIRSliceDisplay {
            exprs: aggs,
            expr_arena,
        };
        write!(f, "\n{:sub_indent$}{aggs} BY {keys}", "")?;
    }

    Ok(())
}
