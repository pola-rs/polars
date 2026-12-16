mod builder;
mod canonical;
mod determinism;
mod equality;
mod evaluate;
pub(crate) mod filter_constraint;
mod function_expr;
mod hash;
mod minterm_iter;
pub(crate) mod or_factoring;
mod order_keeping;
pub mod predicates;
mod scalar;
mod schema;
mod traverse;

use std::hash::{Hash, Hasher};

pub use canonical::{CanonicalExprId, CanonicalExprMap, CanonicalExprMapWithArena};
pub use determinism::{
    is_inherently_nondeterministic, is_inherently_nondeterministic_excluding_udfs_top_level,
    is_inherently_nondeterministic_top_level,
};
pub use function_expr::*;
pub use minterm_iter::MintermIter;
#[cfg(feature = "round_series")]
pub(crate) use order_keeping::int_literal;
pub use order_keeping::{OrderKeeping, order_keeping_column};
use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_core::utils::{get_time_units, try_get_supertype};
use polars_utils::arena::{Arena, Node};
#[cfg(feature = "range")]
pub use scalar::int_range_over_length_ae;
pub use scalar::{
    ensure_scalar_arguments, is_known_length_ae, is_length_preserving_ae, is_order_insensitive_ae,
    is_scalar_ae, is_single_literal_ae,
};
use strum_macros::IntoStaticStr;
pub use traverse::*;
pub mod projection_height;
mod properties;
pub use aexpr::function_expr::schema::FieldsMapper;
pub use builder::AExprBuilder;
pub use evaluate::{constant_evaluate, into_column};
pub use properties::*;
#[cfg(feature = "dtype-struct")]
pub(crate) use schema::get_struct_numeric_dtype;
#[cfg(feature = "dtype-union")]
pub(crate) use schema::union_match_dtype;
pub use schema::{ToFieldContext, eval_schema};
#[cfg(feature = "dtype-union")]
pub use schema::{union_arm_schema, union_match_schema};

use crate::constants::LEN;
use crate::prelude::*;

#[derive(Clone, Debug, IntoStaticStr)]
#[cfg_attr(feature = "ir_serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IRAggExpr {
    Min {
        input: Node,
        propagate_nans: bool,
        /// Return a missing value if there is a missing value.
        propagate_nulls: bool,
    },
    Max {
        input: Node,
        propagate_nans: bool,
        /// Return a missing value if there is a missing value.
        propagate_nulls: bool,
    },
    Median(Node),
    NUnique(Node),
    Item {
        input: Node,
        /// Return a missing value if there are no values.
        allow_empty: bool,
    },
    First(Node),
    FirstNonNull(Node),
    Last(Node),
    LastNonNull(Node),
    Mean(Node),
    Implode {
        input: Node,
        maintain_order: bool,
    },
    Sum {
        input: Node,
        /// Return a missing value if there are no non-null values.
        null_on_empty: bool,
    },
    Count {
        input: Node,
        include_nulls: bool,
    },
    Std(Node, u8),
    Var(Node, u8),
}

impl Hash for IRAggExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Min {
                input: _,
                propagate_nans,
                propagate_nulls,
            }
            | Self::Max {
                input: _,
                propagate_nans,
                propagate_nulls,
            } => (propagate_nans, propagate_nulls).hash(state),
            Self::Std(_, v) | Self::Var(_, v) => v.hash(state),
            Self::Count {
                input: _,
                include_nulls,
            } => include_nulls.hash(state),
            Self::Sum {
                input: _,
                null_on_empty,
            } => null_on_empty.hash(state),
            _ => {},
        }
    }
}

impl From<IRAggExpr> for GroupByMethod {
    fn from(value: IRAggExpr) -> Self {
        use IRAggExpr::*;
        match value {
            Min {
                input: _,
                propagate_nans,
                propagate_nulls: _,
            } => {
                if propagate_nans {
                    GroupByMethod::NanMin
                } else {
                    GroupByMethod::Min
                }
            },
            Max {
                input: _,
                propagate_nans,
                propagate_nulls: _,
            } => {
                if propagate_nans {
                    GroupByMethod::NanMax
                } else {
                    GroupByMethod::Max
                }
            },
            Median(_) => GroupByMethod::Median,
            NUnique(_) => GroupByMethod::NUnique,
            First(_) => GroupByMethod::First,
            FirstNonNull(_) => GroupByMethod::FirstNonNull,
            Last(_) => GroupByMethod::Last,
            LastNonNull(_) => GroupByMethod::LastNonNull,
            Item { allow_empty, .. } => GroupByMethod::Item { allow_empty },
            Mean(_) => GroupByMethod::Mean,
            Implode { maintain_order, .. } => GroupByMethod::Implode { maintain_order },
            Sum { null_on_empty, .. } => GroupByMethod::Sum { null_on_empty },
            Count {
                input: _,
                include_nulls,
            } => GroupByMethod::Count { include_nulls },
            Std(_, ddof) => GroupByMethod::Std(ddof),
            Var(_, ddof) => GroupByMethod::Var(ddof),
        }
    }
}

/// What an arm or the `default` of a `union.match` reads from the scope enclosing the match.
#[cfg(feature = "dtype-union")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "ir_serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnionMatchCapture {
    Column(PlSmallStr),
    /// A field of the struct of an enclosing `struct.with_fields`.
    Field(PlSmallStr),
    /// The `pl.element()` of an enclosing `eval`, which only the `default` can read.
    Element,
}

#[cfg(feature = "dtype-union")]
impl UnionMatchCapture {
    /// The name of this value in [`union_match_schema`] and in the frame that an arm runs on; a
    /// field is a field of the struct with this name.
    ///
    /// No two captures share a name, and none has a name that the match or an `eval` in it
    /// binds: those have the internal prefix, and a column whose own name has it is renamed.
    pub fn local_name(&self) -> PlSmallStr {
        use crate::constants::{
            POLARS_INTERNAL_PREFIX, POLARS_UNION_MATCH_COLUMN, get_pl_element_name,
            get_pl_structfields_name,
        };
        match self {
            Self::Column(name) if name.starts_with(POLARS_INTERNAL_PREFIX) => {
                polars_utils::format_pl_smallstr!("{POLARS_UNION_MATCH_COLUMN}{name}")
            },
            Self::Column(name) => name.clone(),
            Self::Field(_) => get_pl_structfields_name(),
            Self::Element => get_pl_element_name(),
        }
    }

    /// The column whose [`Self::local_name`] is `local_name`, if it is that of a column.
    pub fn column_of_local_name(local_name: &str) -> Option<&str> {
        use crate::constants::{POLARS_INTERNAL_PREFIX, POLARS_UNION_MATCH_COLUMN};
        match local_name.strip_prefix(POLARS_UNION_MATCH_COLUMN) {
            Some(name) => Some(name),
            None => (!local_name.starts_with(POLARS_INTERNAL_PREFIX)).then_some(local_name),
        }
    }

    /// The expression that reads this value in the scope enclosing the match.
    pub fn to_expr(&self) -> Expr {
        match self {
            Self::Column(name) => Expr::Column(name.clone()),
            #[cfg(feature = "dtype-struct")]
            Self::Field(name) => Expr::Field(Arc::new([name.clone()])),
            #[cfg(not(feature = "dtype-struct"))]
            Self::Field(_) => unreachable!("`pl.field` requires the `dtype-struct` feature"),
            Self::Element => Expr::Element,
        }
    }
}

/// IR expression node that is allocated in an [`Arena`][polars_utils::arena::Arena].
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "ir_serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AExpr {
    /// Values in a `eval` context.
    ///
    /// Equivalent of `pl.element()`.
    Element,
    /// A column of the frame read in the `evaluation` of an `Eval`: the output of the one of its
    /// `columns` with this name, a single value per evaluated list.
    EvalColumn(PlSmallStr),
    /// A value of the scope enclosing a `union.match`, read by one of its arms or its `default`
    /// on the rows that it covers.
    #[cfg(feature = "dtype-union")]
    UnionMatchInput(UnionMatchCapture),
    Explode {
        expr: Node,
        options: ExplodeOptions,
    },
    Column(PlSmallStr),
    /// Struct field value in a `struct.with_fields` context.
    ///
    /// Equivalent of `pl.field(name)`.
    #[cfg(feature = "dtype-struct")]
    StructField(PlSmallStr),
    Literal(LiteralValue),
    BinaryExpr {
        left: Node,
        op: Operator,
        right: Node,
    },
    Cast {
        expr: Node,
        dtype: DataType,
        options: CastOptions,
    },
    Sort {
        expr: Node,
        options: SortOptions,
    },
    Gather {
        expr: Node,
        idx: Node,
        returns_scalar: bool,
        null_on_oob: bool,
    },
    SortBy {
        expr: Node,
        by: Vec<Node>,
        sort_options: SortMultipleOptions,
    },
    Filter {
        input: Node,
        by: Node,
    },
    Agg(IRAggExpr),
    Ternary {
        /// `truthy` and `falsy` come before `predicate` as they determine the output name.
        truthy: Node,
        falsy: Node,
        predicate: Node,
    },
    AnonymousAgg {
        input: Vec<ExprIR>,
        fmt_str: Box<PlSmallStr>,
        function: OpaqueStreamingAgg,
    },
    AnonymousFunction {
        input: Vec<ExprIR>,
        function: OpaqueColumnUdf,
        options: FunctionOptions,
        fmt_str: Box<PlSmallStr>,
        /// Resolved when converting from the DSL, as it can depend on the input dtypes.
        output_field: Arc<Field>,
    },
    /// Evaluates the `evaluation` expression on the output of the `expr`.
    ///
    /// Consequently, `expr` and `columns` are inputs and `evaluation` is not and needs a
    /// different schema.
    Eval {
        expr: Node,

        /// An expression on `pl.element()` and on `columns` through `EvalColumn`, without a
        /// `Column`.
        evaluation: Node,

        variant: EvalVariant,

        /// The columns of the frame that `evaluation` reads, named by their output names.
        columns: Vec<ExprIR>,
    },
    #[cfg(feature = "dtype-struct")]
    StructEval {
        expr: Node,
        evaluation: Vec<ExprIR>,
        variant: StructEvalVariant,
    },
    /// `union.match`: each arm runs on the rows of its variant, with `pl.element()` bound to the
    /// variant's value, and `default` on the other non-null rows.
    ///
    /// Like the evaluation of an `Eval`, the arms and `default` are not inputs: they read the
    /// `inputs` through [`AExpr::UnionMatchInput`], resolved against [`union_match_schema`].
    #[cfg(feature = "dtype-union")]
    UnionMatch {
        expr: Node,
        /// The variant of each arm.
        names: Vec<PlSmallStr>,
        arms: Vec<Node>,
        default: Option<Node>,
        /// The values of the enclosing scope that the arms and `default` read, each with the
        /// expression that computes it there.
        inputs: Vec<(UnionMatchCapture, Node)>,
    },
    Function {
        /// Function arguments
        /// Some functions rely on aliases,
        /// for instance assignment of struct fields.
        /// Therefore we need [`ExprIR`].
        input: Vec<ExprIR>,
        /// function to apply
        function: IRFunctionExpr,
        options: FunctionOptions,
    },
    Over {
        function: Node,
        partition_by: Vec<Node>,
        order_by: Option<(Node, SortOptions)>,
        mapping: WindowMapping,
        /// See [`Expr::Over`].
        may_reorder: bool,
    },
    #[cfg(feature = "dynamic_group_by")]
    Rolling {
        function: Node,
        index_column: Node,
        period: Duration,
        offset: Duration,
        closed_window: ClosedWindow,
    },
    Slice {
        input: Node,
        offset: Node,
        length: Node,
    },
    #[default]
    Len,
}

impl AExpr {
    #[cfg(feature = "cse")]
    pub(crate) fn col(name: PlSmallStr) -> Self {
        AExpr::Column(name)
    }

    /// Is the top-level expression fallible based on the data values.
    pub fn is_fallible_top_level(&self, arena: &Arena<AExpr>) -> bool {
        #[allow(clippy::collapsible_match, clippy::match_like_matches_macro)]
        match self {
            AExpr::Function {
                input, function, ..
            } => match function {
                IRFunctionExpr::ListExpr(f) => match f {
                    IRListFunction::Get(false) => true,
                    #[cfg(feature = "list_gather")]
                    IRListFunction::Gather(false) => true,
                    _ => false,
                },
                #[cfg(feature = "dtype-array")]
                IRFunctionExpr::ArrayExpr(f) => match f {
                    IRArrayFunction::Get(false) => true,
                    _ => false,
                },
                #[cfg(feature = "replace")]
                IRFunctionExpr::ReplaceStrict { .. } => true,
                #[cfg(feature = "dtype-decimal")]
                IRFunctionExpr::DecimalArith { .. } => true,
                IRFunctionExpr::TruncArith(_) => true,
                IRFunctionExpr::RaiseError => true,
                #[cfg(feature = "strings")]
                IRFunctionExpr::StringExpr(f) => match f {
                    #[cfg(feature = "temporal")]
                    IRStringFunction::Strptime(_, strptime_options) => {
                        debug_assert!(input.len() <= 2);

                        let ambiguous_arg_is_infallible_scalar = input
                            .get(1)
                            .map(|x| arena.get(x.node()))
                            .is_some_and(|ae| match ae {
                                AExpr::Literal(lv) => {
                                    lv.extract_str().is_some_and(|ambiguous| match ambiguous {
                                        "earliest" | "latest" | "null" => true,
                                        "raise" => false,
                                        v => {
                                            if cfg!(debug_assertions) {
                                                panic!("unhandled parameter to ambiguous: {v}")
                                            }
                                            false
                                        },
                                    })
                                },
                                _ => false,
                            });

                        let ambiguous_is_fallible = !ambiguous_arg_is_infallible_scalar;

                        !matches!(arena.get(input[0].node()), AExpr::Literal(_))
                            && (strptime_options.strict || ambiguous_is_fallible)
                    },
                    // A pattern read from a column can be an invalid regex.
                    #[cfg(feature = "regex")]
                    IRStringFunction::Contains {
                        literal: false,
                        strict: true,
                    }
                    | IRStringFunction::Find { literal: false, .. } => {
                        !matches!(arena.get(input[1].node()), AExpr::Literal(_))
                    },
                    IRStringFunction::CountMatches(false) => {
                        !matches!(arena.get(input[1].node()), AExpr::Literal(_))
                    },
                    #[cfg(feature = "string_to_integer")]
                    IRStringFunction::ToInteger { strict: true, .. } => true,
                    #[cfg(feature = "extract_jsonpath")]
                    IRStringFunction::JsonDecode(_) => {
                        !matches!(arena.get(input[0].node()), AExpr::Literal(_))
                    },
                    _ => false,
                },
                _ => false,
            },
            AExpr::Cast {
                expr,
                dtype: _,
                options: CastOptions::Strict,
            } => !matches!(arena.get(*expr), AExpr::Literal(_)),
            _ => false,
        }
    }

    /// Like `is_fallible_top_level`, but an expression that can only fail on overflow is not
    /// fallible.
    pub fn is_fallible_top_level_ignoring_overflow(&self, arena: &Arena<AExpr>) -> bool {
        match self {
            #[cfg(feature = "dtype-decimal")]
            AExpr::Function {
                function:
                    IRFunctionExpr::DecimalArith {
                        op: DecimalArithOp::Mul,
                        ..
                    },
                ..
            } => false,
            _ => self.is_fallible_top_level(arena),
        }
    }
}

#[recursive::recursive]
pub fn deep_clone_ae(ae: Node, arena: &mut Arena<AExpr>) -> Node {
    let slf = arena.get(ae).clone();

    let mut children = vec![];
    slf.children_rev(&mut children);
    for child in &mut children {
        *child = deep_clone_ae(*child, arena);
    }
    children.reverse();

    arena.add(slf.replace_children(&children))
}
