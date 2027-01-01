use polars_utils::idx_vec::UnitVec;
use polars_utils::unitvec;

use super::super::*;

impl AExpr {
    pub(crate) fn is_leaf(&self) -> bool {
        matches!(self, AExpr::Column(_) | AExpr::Literal(_) | AExpr::Len)
    }

    pub(crate) fn is_col(&self) -> bool {
        matches!(self, AExpr::Column(_))
    }

    pub(crate) fn is_or(&self) -> bool {
        matches!(
            self,
            AExpr::BinaryExpr {
                op: Operator::Or | Operator::LogicalOr,
                ..
            }
        )
    }

    /// Checks whether this expression is elementwise. This only checks the top level expression.
    pub(crate) fn is_elementwise_top_level(&self) -> bool {
        use AExpr::*;

        match self {
            AnonymousFunction { options, .. } => options.is_elementwise(),

            Function { options, .. } => options.is_elementwise(),

            Literal(v) => v.is_scalar(),

            Eval { variant, .. } => variant.is_elementwise(),

            Element
            | EvalColumn(_)
            | BinaryExpr { .. }
            | Column(_)
            | Ternary { .. }
            | Cast { .. } => true,

            #[cfg(feature = "dtype-struct")]
            StructEval { .. } | StructField(_) => true,

            #[cfg(feature = "dtype-union")]
            UnionMatch { .. } | UnionMatchInput(_) => true,

            #[cfg(feature = "dynamic_group_by")]
            Rolling { .. } => false,

            Agg { .. }
            | AnonymousAgg { .. }
            | Explode { .. }
            | Filter { .. }
            | Gather { .. }
            | Len
            | Slice { .. }
            | Sort { .. }
            | SortBy { .. }
            | Over { .. } => false,
        }
    }

    /// Checks whether this expression is row-separable. This only checks the top level expression.
    pub(crate) fn is_row_separable_top_level(&self) -> bool {
        use AExpr::*;

        match self {
            AnonymousFunction { options, .. } => options.is_row_separable(),
            Function { options, .. } => options.is_row_separable(),
            Literal(v) => v.is_scalar(),
            Explode { .. } | Filter { .. } => true,
            _ => self.is_elementwise_top_level(),
        }
    }

    pub(crate) fn does_not_modify_top_level(&self) -> bool {
        match self {
            AExpr::Column(_) => true,
            AExpr::Function { function, .. } => {
                matches!(function, IRFunctionExpr::SetSortedFlag(_))
            },
            _ => false,
        }
    }
}

// Traversal utilities
fn property_and_traverse<F>(stack: &mut UnitVec<Node>, ae: &AExpr, property: F) -> bool
where
    F: Fn(&AExpr) -> bool,
{
    if !property(ae) {
        return false;
    }
    ae.inputs_rev(stack);
    true
}

fn property_rec<F>(node: Node, expr_arena: &Arena<AExpr>, property: F) -> bool
where
    F: Fn(&mut UnitVec<Node>, &AExpr, &Arena<AExpr>) -> bool,
{
    let mut stack = unitvec![];
    let mut ae = expr_arena.get(node);

    loop {
        if !property(&mut stack, ae, expr_arena) {
            return false;
        }

        let Some(node) = stack.pop() else {
            break;
        };

        ae = expr_arena.get(node);
    }

    true
}

/// Checks if the top-level expression node does not modify. If this is the case, then `stack` will
/// be extended further with any nested expression nodes.
fn does_not_modify(stack: &mut UnitVec<Node>, ae: &AExpr, _expr_arena: &Arena<AExpr>) -> bool {
    property_and_traverse(stack, ae, |ae| ae.does_not_modify_top_level())
}

pub fn does_not_modify_rec(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    property_rec(node, expr_arena, does_not_modify)
}

pub fn is_prop<P: Fn(&AExpr) -> bool>(
    stack: &mut UnitVec<Node>,
    ae: &AExpr,
    expr_arena: &Arena<AExpr>,
    prop_top_level: P,
) -> bool {
    use AExpr::*;

    if !prop_top_level(ae) {
        return false;
    }

    match ae {
        // A single-value right-hand side of `is_in` is broadcast, so it needn't be inspected. A
        // multi-row literal is zipped row by row.
        #[cfg(feature = "is_in")]
        Function {
            function: IRFunctionExpr::Boolean(IRBooleanFunction::IsIn { .. }),
            input,
            ..
        } => (|| {
            if let Some(rhs) = input.get(1) {
                assert_eq!(input.len(), 2); // A.is_in(B)
                let rhs = rhs.node();

                if is_single_literal_ae(rhs, expr_arena) {
                    stack.extend([input[0].node()]);
                    return;
                }
            };
            ae.inputs_rev(stack);
        })(),
        _ => {
            ae.inputs_rev(stack);
        },
    }

    true
}

/// Whether any expression in the tree of `node` can fail on the data values.
pub fn is_fallible_rec(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    expr_arena.iter(node).any(|(_, ae)| {
        ae.is_fallible_top_level(expr_arena)
            || match ae {
                // A decimal sum raises on overflow.
                AExpr::Function {
                    function: IRFunctionExpr::ListExpr(IRListFunction::Sum),
                    ..
                } => true,
                AExpr::Eval { evaluation, .. } => has_sum(*evaluation, expr_arena),
                _ => false,
            }
    })
}

/// Whether the `evaluation` of an [`AExpr::Eval`] can fail on the data values.
pub fn is_evaluation_fallible(evaluation: Node, expr_arena: &Arena<AExpr>) -> bool {
    is_fallible_rec(evaluation, expr_arena) || has_sum(evaluation, expr_arena)
}

fn has_sum(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    has_aexpr(node, expr_arena, |ae| {
        matches!(ae, AExpr::Agg(IRAggExpr::Sum { .. }))
    })
}

/// Whether `ae` runs a nested evaluation that can fail.
///
/// `inputs_rev` skips these subtrees, so a walk over inputs alone never sees them.
fn evaluates_fallible(ae: &AExpr, expr_arena: &Arena<AExpr>) -> bool {
    let roots: UnitVec<Node> = match ae {
        AExpr::Eval { evaluation, .. } => unitvec![*evaluation],
        #[cfg(feature = "dtype-struct")]
        AExpr::StructEval { evaluation, .. } => evaluation.iter().map(ExprIR::node).collect(),
        #[cfg(feature = "dtype-union")]
        AExpr::UnionMatch { arms, default, .. } => arms.iter().chain(default).copied().collect(),
        _ => return false,
    };

    // `iter` walks children rather than inputs, so it descends into nested evaluations.
    roots.iter().any(|root| {
        expr_arena
            .iter(*root)
            .any(|(_, ae)| ae.is_fallible_top_level_ignoring_overflow(expr_arena))
    })
}

/// Checks if the top-level expression node is elementwise. If this is the case, then `stack` will
/// be extended further with any nested expression nodes.
pub fn is_elementwise(stack: &mut UnitVec<Node>, ae: &AExpr, expr_arena: &Arena<AExpr>) -> bool {
    is_prop(stack, ae, expr_arena, |ae| ae.is_elementwise_top_level())
}

/// Whether `ae`'s own operation may be applied to its inputs computed elsewhere, e.g. in a
/// separate projection. `inputs_rev` must be `ae.inputs_rev()`.
pub fn is_splittable(ae: &AExpr, inputs_rev: &[Node], expr_arena: &Arena<AExpr>) -> bool {
    match ae {
        AExpr::Column(_) | AExpr::Element | AExpr::EvalColumn(_) => return false,
        #[cfg(feature = "dtype-union")]
        AExpr::UnionMatchInput(_) => return false,
        #[cfg(feature = "dtype-struct")]
        AExpr::StructEval { .. } => return false,
        _ => {},
    }

    // `is_elementwise` reports which sub-expressions may be split off. Where that differs
    // from `inputs_rev` an input has to stay attached to its parent (the literal
    // right-hand side of `is_in`, say) and `replace_inputs` could no longer put rebuilt
    // inputs back in the right places.
    let mut detachable = UnitVec::new();
    is_elementwise(&mut detachable, ae, expr_arena) && *detachable == *inputs_rev
}

pub fn all_elementwise<'a, N>(nodes: &'a [N], expr_arena: &Arena<AExpr>) -> bool
where
    Node: From<&'a N>,
{
    nodes
        .iter()
        .all(|n| is_elementwise_rec(n.into(), expr_arena))
}

/// Recursive variant of `is_elementwise`
pub fn is_elementwise_rec(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    property_rec(node, expr_arena, is_elementwise)
}

/// Raises unless the `arms` for the variants `names` and the `default` of a `union.match` are
/// elementwise.
#[cfg(feature = "dtype-union")]
pub fn ensure_union_match_elementwise(
    names: &[PlSmallStr],
    arms: &[Node],
    default: Option<Node>,
    expr_arena: &Arena<AExpr>,
) -> PolarsResult<()> {
    let branches = names
        .iter()
        .map(|name| format!("variant `{name}`"))
        .zip(arms)
        .chain(default.iter().map(|d| ("`default`".to_string(), d)));
    // An `implode` of a value that does not depend on the frame is a literal list.
    let arm_is_elementwise = |node: Node| {
        property_rec(node, expr_arena, |stack, ae, expr_arena| match ae {
            AExpr::Agg(IRAggExpr::Implode { input, .. }) => {
                matches!(expr_arena.get(*input), AExpr::Literal(_))
                    || is_input_independent_scalar_rec(*input, expr_arena)
            },
            ae => is_elementwise(stack, ae, expr_arena),
        })
    };
    for (what, node) in branches {
        polars_ensure!(
            arm_is_elementwise(*node),
            InvalidOperation: "the arm for {what} in `union.match` must be elementwise"
        );
    }
    Ok(())
}

/// Whether `node` yields one scalar value that does not depend on any input frame: a scalar
/// literal, or elementwise operations (binary, cast, ternary, elementwise function) over such
/// values. Columns, the frame length, aggregations, windows, nested evaluations and user
/// functions are excluded.
pub fn is_input_independent_scalar_rec(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    property_rec(node, expr_arena, |stack, ae, _| {
        let independent = is_input_independent_scalar_top_level(ae);
        if independent {
            ae.inputs_rev(stack);
        }
        independent
    })
}

/// Whether `node` is a filter that cannot raise for any row. It may only compare columns and
/// scalar literals whose types compare without a fallible cast, check for nulls, and combine the
/// results with boolean operators.
pub fn is_infallible_predicate_rec(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> bool {
    let ctx = ToFieldContext::new(expr_arena, schema);
    let dtype = |node: Node| {
        expr_arena
            .get(node)
            .to_dtype(&ctx)
            .and_then(|dtype| dtype.materialize_unknown(false))
            .ok()
    };
    let compare = |left: Node, right: Option<DataType>| {
        dtype(left)
            .zip(right)
            .is_some_and(|(left, right)| compares_without_raise(&left, &right))
    };

    property_rec(node, expr_arena, |stack, ae, expr_arena| {
        use IRBooleanFunction as B;
        use Operator as O;

        match ae {
            AExpr::Column(_) => true,
            AExpr::Literal(lv) => lv.is_scalar(),
            AExpr::BinaryExpr { left, op, right } => {
                stack.extend([*right, *left]);
                match op {
                    O::And | O::Or => true,
                    O::Eq | O::NotEq | O::Lt | O::LtEq | O::Gt | O::GtEq | O::EqValidity => {
                        compare(*left, dtype(*right))
                    },
                    _ => false,
                }
            },
            AExpr::Function {
                input, function, ..
            } => {
                let literal_args = || {
                    input[1..]
                        .iter()
                        .all(|e| is_single_literal_ae(e.node(), expr_arena))
                };
                let infallible = match function {
                    IRFunctionExpr::Boolean(B::Not | B::IsNull | B::IsNotNull)
                    | IRFunctionExpr::DynamicPred { .. } => input.len() == 1,
                    // The values are compared with the elements of the list.
                    #[cfg(feature = "is_in")]
                    IRFunctionExpr::Boolean(B::IsIn { .. }) => {
                        input.len() == 2
                            && literal_args()
                            && compare(
                                input[0].node(),
                                dtype(input[1].node())
                                    .map(|dt| dt.inner_dtype().cloned().unwrap_or(dt)),
                            )
                    },
                    #[cfg(feature = "is_between")]
                    IRFunctionExpr::Boolean(B::IsBetween { .. }) => {
                        input.len() == 3
                            && literal_args()
                            && input[1..]
                                .iter()
                                .all(|e| compare(input[0].node(), dtype(e.node())))
                    },
                    _ => false,
                };
                if infallible {
                    stack.push(input[0].node());
                }
                infallible
            },
            _ => false,
        }
    })
}

/// Whether comparing a value of `left` with a value of `right` never raises. Comparing a 128-bit
/// integer with a decimal, or a string with a categorical that lacks it, can raise.
fn compares_without_raise(left: &DataType, right: &DataType) -> bool {
    let plain =
        |dt: &DataType| dt.is_primitive() || dt.is_decimal() || dt.is_temporal() || dt.is_null();
    let numeric = |dt: &DataType| dt.is_primitive_numeric() || dt.is_decimal();
    let int128 = |dt: &DataType| matches!(dt, DataType::Int128 | DataType::UInt128);
    plain(left)
        && plain(right)
        && (left == right
            || left.is_null()
            || right.is_null()
            || (numeric(left)
                && numeric(right)
                && !(int128(left) && right.is_decimal())
                && !(left.is_decimal() && int128(right))))
}

/// Whether `ae` yields an input-independent scalar when all its inputs do.
pub(super) fn is_input_independent_scalar_top_level(ae: &AExpr) -> bool {
    match ae {
        AExpr::Literal(lv) => lv.is_scalar(),
        AExpr::BinaryExpr { .. } | AExpr::Cast { .. } | AExpr::Ternary { .. } => true,
        AExpr::Function { options, .. } => options.is_elementwise(),
        _ => false,
    }
}

#[derive(Debug, Clone)]
pub enum ExprPushdownGroup {
    /// Can be pushed. (elementwise, infallible)
    ///
    /// e.g. non-strict cast
    Pushable,
    /// Cannot be pushed, but doesn't block pushables. (elementwise, fallible)
    ///
    /// Fallible expressions are categorized into this group rather than the Barrier group. The
    /// effect of this means we push more predicates, but the expression may no longer error
    /// if the problematic rows are filtered out.
    ///
    /// e.g. strict-cast, list.get(null_on_oob=False), to_datetime(strict=True)
    Fallible,
    /// Cannot be pushed, and blocks all expressions at the current level. (non-elementwise)
    ///
    /// e.g. sort()
    Barrier,
}

impl ExprPushdownGroup {
    /// Note:
    /// * `stack` is not extended with any nodes if a barrier expression is seen.
    /// * This function is not recursive - the caller should repeatedly
    ///   call this function with the `stack` to perform a recursive check.
    pub fn update_with_expr(
        &mut self,
        stack: &mut UnitVec<Node>,
        ae: &AExpr,
        expr_arena: &Arena<AExpr>,
    ) -> &mut Self {
        match self {
            ExprPushdownGroup::Pushable | ExprPushdownGroup::Fallible => {
                // Downgrade to unpushable if fallible
                if ae.is_fallible_top_level_ignoring_overflow(expr_arena)
                    || evaluates_fallible(ae, expr_arena)
                {
                    *self = ExprPushdownGroup::Fallible;
                }

                // Downgrade to barrier if non-elementwise
                if !is_elementwise(stack, ae, expr_arena) {
                    *self = ExprPushdownGroup::Barrier
                }
            },

            ExprPushdownGroup::Barrier => {},
        }

        self
    }

    pub fn update_with_expr_rec<'a>(
        &mut self,
        mut ae: &'a AExpr,
        expr_arena: &'a Arena<AExpr>,
        scratch: Option<&mut UnitVec<Node>>,
    ) -> &mut Self {
        let mut local_scratch = unitvec![];
        let stack = scratch.unwrap_or(&mut local_scratch);

        loop {
            self.update_with_expr(stack, ae, expr_arena);

            if let ExprPushdownGroup::Barrier = self {
                return self;
            }

            let Some(node) = stack.pop() else {
                break;
            };

            ae = expr_arena.get(node);
        }

        self
    }

    pub fn blocks_pushdown(&self, maintain_errors: bool) -> bool {
        match self {
            ExprPushdownGroup::Barrier => true,
            ExprPushdownGroup::Fallible => maintain_errors,
            ExprPushdownGroup::Pushable => false,
        }
    }
}

pub fn can_pre_agg_exprs(
    exprs: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    _input_schema: &Schema,
) -> bool {
    exprs
        .iter()
        .all(|e| can_pre_agg(e.node(), expr_arena, _input_schema))
}

/// Checks whether an expression can be pre-aggregated in a group-by. Note that this also must be
/// implemented physically, so this isn't a complete list.
pub fn can_pre_agg(agg: Node, expr_arena: &Arena<AExpr>, _input_schema: &Schema) -> bool {
    let aexpr = expr_arena.get(agg);

    match aexpr {
        AExpr::Len => true,
        AExpr::Column(_) | AExpr::Literal(_) => false,
        // We only allow expressions that end with an aggregation.
        AExpr::Agg(_) => {
            let has_aggregation =
                |node: Node| has_aexpr(node, expr_arena, |ae| matches!(ae, AExpr::Agg(_)));

            // check if the aggregation type is partitionable
            // only simple aggregation like col().sum
            // that can be divided into the aggregation of their partitions are allowed
            let can_partition = (expr_arena).iter(agg).all(|(_, ae)| {
                use AExpr::*;
                match ae {
                    // struct is needed to keep both states
                    #[cfg(feature = "dtype-struct")]
                    Agg(IRAggExpr::Mean(_)) => {
                        // only numeric means for now.
                        // logical types seem to break because of casts to float.
                        matches!(
                            expr_arena
                                .get(agg)
                                .to_dtype(&ToFieldContext::new(expr_arena, _input_schema))
                                .map(|dt| { dt.is_primitive_numeric() }),
                            Ok(true)
                        )
                    },
                    // only allowed expressions
                    Agg(agg_e) => {
                        matches!(
                            agg_e,
                            IRAggExpr::Min { .. }
                                | IRAggExpr::Max { .. }
                                | IRAggExpr::Sum { .. }
                                | IRAggExpr::Last(_)
                                | IRAggExpr::First(_)
                                | IRAggExpr::Count {
                                    input: _,
                                    include_nulls: true
                                }
                        )
                    },
                    Function { input, options, .. } => {
                        options.is_elementwise()
                            && input.len() == 1
                            && !has_aggregation(input[0].node())
                    },
                    BinaryExpr { left, right, .. } => {
                        !has_aggregation(*left) && !has_aggregation(*right)
                    },
                    Ternary {
                        truthy,
                        falsy,
                        predicate,
                        ..
                    } => {
                        !has_aggregation(*truthy)
                            && !has_aggregation(*falsy)
                            && !has_aggregation(*predicate)
                    },
                    Filter { input, by } => !has_aggregation(*input) && !has_aggregation(*by),
                    Literal(lv) => lv.is_scalar(),
                    Column(_) | Len | Cast { .. } => true,
                    _ => false,
                }
            });

            #[cfg(feature = "object")]
            {
                for name in aexpr_to_leaf_names_iter(agg, expr_arena) {
                    let dtype = _input_schema.get(name).unwrap();

                    if let DataType::Object(_) = dtype {
                        return false;
                    }
                }
            }
            can_partition
        },
        _ => false,
    }
}

/// Identifies columns that are guaranteed to be non-NULL after applying this filter.
///
/// This is conservative in that it will not give false positives, but may not identify all columns.
///
/// Note, this must be called with the root node of filter expressions (the root nodes after splitting
/// with MintermIter is also allowed).
pub(crate) fn predicate_non_null_column_outputs(
    predicate_node: Node,
    expr_arena: &Arena<AExpr>,
    non_null_column_callback: &mut dyn FnMut(&PlSmallStr),
) {
    let mut minterm_iter = MintermIter::new(predicate_node, expr_arena);
    let stack: &mut UnitVec<Node> = &mut unitvec![];

    /// Only traverse the first input, e.g. `A.is_in(B)` we don't consider B.
    macro_rules! traverse_first_input {
        // &[ExprIR]
        ($inputs:expr) => {{
            if let Some(expr_ir) = $inputs.first() {
                stack.push(expr_ir.node())
            }

            false
        }};
    }

    loop {
        use AExpr::*;

        let node = if let Some(node) = stack.pop() {
            node
        } else if let Some(minterm_node) = minterm_iter.next() {
            // Some additional leaf exprs can be pruned.
            match expr_arena.get(minterm_node) {
                Function {
                    input,
                    function: IRFunctionExpr::Boolean(IRBooleanFunction::IsNotNull),
                    options: _,
                } if !input.is_empty() => input.first().unwrap().node(),

                Function {
                    input,
                    function: IRFunctionExpr::Boolean(IRBooleanFunction::Not),
                    options: _,
                } if !input.is_empty() => match expr_arena.get(input.first().unwrap().node()) {
                    Function {
                        input,
                        function: IRFunctionExpr::Boolean(IRBooleanFunction::IsNull),
                        options: _,
                    } if !input.is_empty() => input.first().unwrap().node(),

                    _ => minterm_node,
                },

                _ => minterm_node,
            }
        } else {
            break;
        };

        let ae = expr_arena.get(node);

        // This match we traverse a subset of the operations that are guaranteed to maintain NULLs.
        //
        // This must not catch any operations that materialize NULLs, as otherwise e.g.
        // `e.fill_null(False) >= False` will include NULLs
        let traverse_all_inputs = match ae {
            BinaryExpr {
                left: _,
                op,
                right: _,
            } => {
                use Operator::*;

                match op {
                    Eq | NotEq | Lt | LtEq | Gt | GtEq | Plus | Minus | Multiply | RustDivide
                    | TrueDivide | FloorDivide | TruncDivide | Modulus | Xor => true,

                    // These can turn NULLs into true/false. E.g.:
                    // * (L & False) >= False becomes True
                    // * L | True becomes True
                    EqValidity | NotEqValidity | Or | LogicalOr | And | LogicalAnd => false,
                }
            },

            Cast { dtype, .. } => {
                // Forbid nested types, it's currently buggy:
                // >>> pl.select(a=pl.lit(None), b=pl.lit(None).cast(pl.Struct({})))
                // | a    | b         |
                // | ---  | ---       |
                // | null | struct[0] |
                // |------|-----------|
                // | null | {}        |
                //
                // (issue at https://github.com/pola-rs/polars/issues/23276)
                !dtype.is_nested()
            },

            Function {
                input,
                function: _,
                options,
            } => {
                if options
                    .flags
                    .contains(FunctionFlags::PRESERVES_NULL_FIRST_INPUT)
                {
                    traverse_first_input!(input)
                } else {
                    options
                        .flags
                        .contains(FunctionFlags::PRESERVES_NULL_ALL_INPUTS)
                }
            },

            Column(name) => {
                non_null_column_callback(name);
                false
            },

            _ => false,
        };

        if traverse_all_inputs {
            ae.inputs_rev(stack);
        }
    }
}
