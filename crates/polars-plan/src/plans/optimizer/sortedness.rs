use std::sync::Arc;

use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_core::schema::Schema;
use polars_core::series::IsSorted;
use polars_core::utils::get_numeric_upcast_supertype_lossless;
use polars_utils::arena::{Arena, Node};
use polars_utils::itertools::Itertools;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::unique_id::UniqueId;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

mod scan;

use crate::dsl::Operator;
#[cfg(all(feature = "strings", feature = "concat_str"))]
use crate::plans::IRStringFunction;
#[cfg(feature = "round_series")]
#[cfg(feature = "round_series")]
use crate::plans::int_literal;
use crate::plans::schema::join_right_output_names;
use crate::plans::{
    AExpr, ExprIR, FunctionIR, GroupbyOptionsIR, HintIR, IR, IRFunctionExpr, Sorted,
    ToFieldContext, constant_evaluate, into_column,
};
use crate::prelude::{JoinType, MaintainOrderJoin};

/// Container for sortedness state at each stage in an IR plan.
///
/// # Invariant
///
/// A fact about the row order (`IRSorted::list`) is only recorded where the order of the rows is
/// preserved: the order pass (`simplify_ordering`) runs first and clears the `maintain_order` flag
/// of every node whose output order is not observed, and the arms below drop their facts when the
/// flag is cleared. The exceptions are the facts that don't depend on the row order:
/// `IRSorted::constants` and the exact-set `IRSorted::parted_sets` of a group_by or distinct
/// output, which stay true under any permutation of the rows.
#[derive(Debug)]
pub struct IRPlanSorted(PlIndexMap<Node, IRSorted>);

impl IRPlanSorted {
    pub fn resolve(root: Node, ir_arena: &Arena<IR>, expr_arena: &Arena<AExpr>) -> Self {
        let mut seen = PlIndexSet::default();
        let mut sortedness = PlIndexMap::default();
        let mut cache_proxy = PlIndexMap::default();
        let mut names_set_scratch = ScratchIndexSet::default();
        is_sorted_rec(
            root,
            ir_arena,
            expr_arena,
            &mut seen,
            &mut sortedness,
            &mut cache_proxy,
            &mut names_set_scratch,
            true,
            false,
        );
        Self(sortedness)
    }

    /// Resolve the facts of every node below any of the `roots`.
    ///
    /// With `assume_scans_ordered`, every scan is taken to read in order, whatever its
    /// `maintain_order` says: the facts that are there with it and not without depend on a scan's
    /// order.
    pub fn resolve_all(
        roots: &[Node],
        ir_arena: &Arena<IR>,
        expr_arena: &Arena<AExpr>,
        assume_scans_ordered: bool,
    ) -> Self {
        let mut seen = PlIndexSet::default();
        let mut sortedness = PlIndexMap::default();
        let mut cache_proxy = PlIndexMap::default();
        let mut names_set_scratch = ScratchIndexSet::default();
        for &root in roots {
            is_sorted_rec(
                root,
                ir_arena,
                expr_arena,
                &mut seen,
                &mut sortedness,
                &mut cache_proxy,
                &mut names_set_scratch,
                true,
                assume_scans_ordered,
            );
        }
        Self(sortedness)
    }

    pub fn get(&self, node: Node) -> Option<&IRSorted> {
        self.0.get(&node)
    }

    pub fn is_expr_sorted(
        &self,
        at: Node,
        expr: &ExprIR,
        expr_arena: &Arena<AExpr>,
        input_schema: &Schema,
    ) -> Option<AExprSorted> {
        expr_is_sorted(self.get(at), expr, expr_arena, input_schema)
    }

    pub fn are_keys_sorted_any(
        &self,
        at: Node,
        keys: &[ExprIR],
        expr_arena: &Arena<AExpr>,
        input_schema: &Schema,
    ) -> Option<Vec<AExprSorted>> {
        are_keys_sorted_any(self.get(at), keys, expr_arena, input_schema)
    }

    pub fn are_keys_sorted_any_modulo_constants(
        &self,
        at: Node,
        keys: &[ExprIR],
        expr_arena: &Arena<AExpr>,
        input_schema: &Schema,
        stated_only: bool,
    ) -> Option<Vec<AExprSorted>> {
        are_keys_sorted_any_modulo_constants(
            self.get(at),
            keys,
            expr_arena,
            input_schema,
            stated_only,
        )
    }

    pub fn are_keys_parted(
        &self,
        at: Node,
        keys: &[ExprIR],
        expr_arena: &Arena<AExpr>,
        input_schema: &Schema,
    ) -> bool {
        are_keys_parted(self.get(at), keys, expr_arena, input_schema)
    }
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
#[derive(Debug, Default, PartialEq, Clone, Copy, Hash, Eq)]
pub struct AExprSorted {
    /// If `Some(true)`, the expression is sorted in descending order.
    /// If `Some(false)`, the expression is sorted in ascending order.
    /// If `None`, the sorting order is unknown.
    pub descending: Option<bool>,
    /// If `Some(true)`, null values (if any) are at the end of the expression result.
    /// If `Some(false)`, null values (if any) are at the beginning of the expression result.
    /// If `None`, the null value position is unknown or there are no nulls.
    pub nulls_last: Option<bool>,
}

impl AExprSorted {
    pub fn reverse(self) -> Self {
        Self {
            descending: self.descending.map(|x| !x),
            nulls_last: self.nulls_last.map(|x| !x),
        }
    }

    pub fn with_desc(mut self, desc: Option<bool>) -> Self {
        self.descending = desc;
        self
    }

    pub fn with_nulls_last(mut self, nulls_last: Option<bool>) -> Self {
        self.nulls_last = nulls_last;
        self
    }

    pub fn is_asc(&self) -> bool {
        matches!(self.descending, Some(false))
    }

    pub fn is_desc(&self) -> bool {
        matches!(self.descending, Some(true))
    }

    pub fn is_nulls_first(&self) -> bool {
        matches!(self.nulls_last, Some(false))
    }

    pub fn is_nulls_last(&self) -> bool {
        matches!(self.nulls_last, Some(true))
    }
}

impl From<AExprSorted> for IsSorted {
    fn from(val: AExprSorted) -> Self {
        match val.descending {
            Some(false) => IsSorted::Ascending,
            Some(true) => IsSorted::Descending,
            None => IsSorted::Not,
        }
    }
}

/// How the rows are ordered by a column, given equal values of the columns before it in the list.
///
/// `AExprSorted` and the `Sorted` hint keep their `descending: Option<bool>` wire format (they are
/// part of the serialized DSL); `OrderKind` is what the resolver reasons with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrderKind {
    Asc,
    Desc,
    /// Sorted, in an unknown direction (rolling and dynamic index columns, `merge_sorted`).
    SortedUnknown,
    /// Equal values are contiguous, but the runs are in any order.
    Grouped,
}

impl OrderKind {
    pub fn from_descending(descending: Option<bool>) -> Self {
        match descending {
            Some(false) => Self::Asc,
            Some(true) => Self::Desc,
            None => Self::SortedUnknown,
        }
    }

    /// The direction of a sorted kind. `None` for `SortedUnknown` and `Grouped`.
    pub fn descending(self) -> Option<bool> {
        match self {
            Self::Asc => Some(false),
            Self::Desc => Some(true),
            Self::SortedUnknown | Self::Grouped => None,
        }
    }

    /// Are the values sorted, as opposed to only grouped?
    pub fn is_sorted(self) -> bool {
        !matches!(self, Self::Grouped)
    }

    pub fn reverse(self) -> Self {
        match self {
            Self::Asc => Self::Desc,
            Self::Desc => Self::Asc,
            v => v,
        }
    }
}

impl From<OrderKind> for IsSorted {
    fn from(kind: OrderKind) -> Self {
        match kind {
            OrderKind::Asc => IsSorted::Ascending,
            OrderKind::Desc => IsSorted::Descending,
            OrderKind::SortedUnknown | OrderKind::Grouped => IsSorted::Not,
        }
    }
}

/// One entry of the lexicographic order list of an `IRSorted`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ColOrder {
    pub column: PlSmallStr,
    pub kind: OrderKind,
    /// If `Some(true)`, nulls (if any) are at the end, if `Some(false)` at the start. `None`
    /// if unknown, or for `Grouped`.
    pub nulls_last: Option<bool>,
    /// Was this stated (a hint, `set_sorted`, a sorted DataFrame, an operation of the plan) as
    /// opposed to inferred (file metadata, statistics)?
    pub stated: bool,
}

impl ColOrder {
    /// A stated order.
    pub fn new(column: PlSmallStr, kind: OrderKind, nulls_last: Option<bool>) -> Self {
        Self {
            column,
            kind,
            nulls_last,
            stated: true,
        }
    }

    /// Mark this order as inferred.
    pub fn inferred(mut self) -> Self {
        self.stated = false;
        self
    }

    fn with_stated(mut self, stated: bool) -> Self {
        self.stated = stated;
        self
    }

    /// The same order, ignoring where it comes from.
    pub fn same_order(&self, other: &Self) -> bool {
        self.column == other.column
            && self.kind == other.kind
            && self.nulls_last == other.nulls_last
    }

    pub fn grouped(column: PlSmallStr) -> Self {
        Self::new(column, OrderKind::Grouped, None)
    }

    pub fn from_sorted(s: &Sorted) -> Self {
        Self::new(
            s.column.clone(),
            OrderKind::from_descending(s.descending),
            s.nulls_last,
        )
    }

    fn from_aexpr(column: PlSmallStr, s: AExprSorted) -> Self {
        Self::new(
            column,
            OrderKind::from_descending(s.descending),
            s.nulls_last,
        )
    }

    /// The order as an expression sortedness, if the column is sorted and not only grouped.
    pub fn as_sorted(&self) -> Option<AExprSorted> {
        self.kind.is_sorted().then_some(AExprSorted {
            descending: self.kind.descending(),
            nulls_last: self.nulls_last,
        })
    }

    fn reverse(&self) -> Self {
        Self::new(
            self.column.clone(),
            self.kind.reverse(),
            self.nulls_last.map(|x| !x),
        )
        .with_stated(self.stated)
    }
}

/// A column that holds a single value in every row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constant {
    pub column: PlSmallStr,
    pub stated: bool,
}

impl Constant {
    pub fn new(column: PlSmallStr, stated: bool) -> Self {
        Self { column, stated }
    }
}

/// Columns whose equal tuples are contiguous in any order of the rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartedSet {
    pub columns: Arc<[PlSmallStr]>,
    pub stated: bool,
}

/// What is known about the order and the values of the rows of a node's output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IRSorted {
    /// Lexicographic: each column is ordered (sorted or grouped) among equal values of the columns
    /// before it.
    pub list: Arc<[ColOrder]>,
    /// Column sets whose equal tuples are contiguous in any order of the rows (the output of a
    /// group_by or distinct on exactly these columns). Only matched as an exact set.
    pub parted_sets: Arc<[PartedSet]>,
    /// Columns that hold a single value in every row: all their values are equal under Polars'
    /// total equality (every NaN is equal, and `-0.0 == 0.0`), not necessarily bit-identical.
    /// Consumers must never substitute a literal for the data of such a column.
    pub constants: Arc<[Constant]>,
}

// Provenance: a fact derived from an inferred one is inferred. A constant or parted set that
// several sources give is stated if any one of them states it (each alone proves it).

impl IRSorted {
    pub fn from_list(list: impl Into<Arc<[ColOrder]>>) -> Self {
        Self {
            list: list.into(),
            ..Default::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty() && self.parted_sets.is_empty() && self.constants.is_empty()
    }

    fn non_empty(self) -> Option<Self> {
        (!self.is_empty()).then_some(self)
    }

    pub fn is_constant(&self, column: &str) -> bool {
        self.constants.iter().any(|c| c.column == column)
    }

    pub fn is_stated_constant(&self, column: &str) -> bool {
        self.constants
            .iter()
            .any(|c| c.stated && c.column == column)
    }

    /// Keep what only involves columns accepted by `keep`: the list is cut before the first
    /// rejected column.
    fn retain(&self, keep: impl Fn(&PlSmallStr) -> bool) -> Self {
        let n = self
            .list
            .iter()
            .position(|c| !keep(&c.column))
            .unwrap_or(self.list.len());
        Self {
            list: self.list[..n].into(),
            parted_sets: self
                .parted_sets
                .iter()
                .filter(|set| set.columns.iter().all(&keep))
                .cloned()
                .collect(),
            constants: self
                .constants
                .iter()
                .filter(|c| keep(&c.column))
                .cloned()
                .collect(),
        }
    }

    /// Keep only the constants, for a node that permutes the rows.
    fn only_constants(&self) -> Self {
        Self {
            constants: self.constants.clone(),
            ..Default::default()
        }
    }

    fn with_list(mut self, list: Vec<ColOrder>) -> Self {
        self.list = list.into();
        self
    }

    fn with_constants(mut self, new: impl IntoIterator<Item = Constant>) -> Self {
        let mut constants = self.constants.to_vec();
        for c in new {
            match constants.iter_mut().find(|o| o.column == c.column) {
                // Either source proves it: it is stated if one of them states it.
                Some(o) => o.stated |= c.stated,
                None => constants.push(c),
            }
        }
        self.constants = constants.into();
        self
    }

    fn with_parted_set(mut self, set: Vec<PlSmallStr>, stated: bool) -> Self {
        let mut sets = self.parted_sets.to_vec();
        if !set.is_empty() {
            match sets.iter_mut().find(|s| same_set(&s.columns, &set)) {
                // A distinct or group_by on the set proves it by itself.
                Some(s) => s.stated |= stated,
                None => sets.push(PartedSet {
                    columns: set.into(),
                    stated,
                }),
            }
        }
        self.parted_sets = sets.into();
        self
    }
}

fn same_set(a: &[PlSmallStr], b: &[PlSmallStr]) -> bool {
    a.iter().all(|x| b.contains(x)) && b.iter().all(|x| a.contains(x))
}

/// Does the expression keep every row where it is?
///
/// The sortedness of a key after the first holds only among the rows of equal earlier keys, and
/// the rows of the first key are only ordered by the row. An expression that moves values across
/// rows (a reverse, a fill, a sort, a gather) pairs them with the other keys' values of other
/// rows, so it can't be derived from the sortedness of the column. The expressions allowed here
/// map each row to a value of that row, or are sorted on their own over all rows.
fn expr_is_row_aligned(node: Node, arena: &Arena<AExpr>) -> bool {
    match arena.get(node) {
        AExpr::Column(_) | AExpr::Literal(_) | AExpr::Len => true,
        AExpr::Cast { expr, .. } => expr_is_row_aligned(*expr, arena),
        AExpr::BinaryExpr {
            left,
            op: Operator::Multiply,
            right,
        } => expr_is_row_aligned(*left, arena) && expr_is_row_aligned(*right, arena),
        AExpr::Function {
            input, function, ..
        } => match function {
            #[cfg(feature = "rle")]
            IRFunctionExpr::RLEID => true,
            #[cfg(feature = "range")]
            IRFunctionExpr::Range(_) => true,
            IRFunctionExpr::ToPhysical => {
                input.iter().all(|e| expr_is_row_aligned(e.node(), arena))
            },
            #[cfg(feature = "round_series")]
            IRFunctionExpr::Clip { .. } => {
                input.iter().all(|e| expr_is_row_aligned(e.node(), arena))
            },
            #[cfg(all(feature = "strings", feature = "concat_str"))]
            IRFunctionExpr::StringExpr(IRStringFunction::ConcatHorizontal { .. }) => {
                input.iter().all(|e| expr_is_row_aligned(e.node(), arena))
            },
            _ => false,
        },
        _ => false,
    }
}

/// Several keys need all of them to be row aligned, see `expr_is_row_aligned`. A single key may
/// be anything `aexpr_sortedness` accepts.
fn keys_are_row_aligned(keys: &[ExprIR], arena: &Arena<AExpr>) -> bool {
    keys.len() <= 1 || keys.iter().all(|k| expr_is_row_aligned(k.node(), arena))
}

/// Are the keys together sorted in any way?
///
/// Returns the way in which the keys are sorted, if they are sorted.
pub fn are_keys_sorted_any(
    ir_sorted: Option<&IRSorted>,
    keys: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    input_schema: &Schema,
) -> Option<Vec<AExprSorted>> {
    if !keys_are_row_aligned(keys, expr_arena) {
        return None;
    }
    let mut sortedness = Vec::with_capacity(keys.len());
    for (idx, key) in keys.iter().enumerate() {
        let s = aexpr_sortedness(
            expr_arena.get(key.node()),
            expr_arena,
            input_schema,
            Some(ir_sorted?.list.get(idx..)?),
            idx + 1 < keys.len(),
        )?;
        sortedness.push(s);
    }
    Some(sortedness)
}

/// Like `are_keys_sorted_any`, but key columns that are constant may be anywhere in the keys, and
/// constant columns of the order list are skipped. The keys left over must still be sorted, in
/// order, as a prefix of the list, and there must be at least one. A constant key gets an
/// arbitrary ascending sortedness: all its values are equal.
///
/// With `stated_only`, only stated facts count. Inferred facts are trusted as much as stated
/// ones; the flag is for speed: a sorted group_by that is slower than hash would otherwise be
/// chosen on an inferred fact. The sorted group_by is fast now, so lowering takes both.
pub fn are_keys_sorted_any_modulo_constants(
    ir_sorted: Option<&IRSorted>,
    keys: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    input_schema: &Schema,
    stated_only: bool,
) -> Option<Vec<AExprSorted>> {
    let ir_sorted = ir_sorted?;
    if keys.is_empty() {
        return None;
    }
    let is_constant = |c: &str| {
        if stated_only {
            ir_sorted.is_stated_constant(c)
        } else {
            ir_sorted.is_constant(c)
        }
    };
    if !ir_sorted.constants.iter().any(|c| is_constant(&c.column)) {
        let sorted = are_keys_sorted_any(Some(ir_sorted), keys, expr_arena, input_schema)?;
        let all_stated = ir_sorted.list.iter().take(keys.len()).all(|c| c.stated);
        return (!stated_only || all_stated).then_some(sorted);
    }
    let is_const_key =
        |key: &ExprIR| into_column(key.node(), expr_arena).is_some_and(|c| is_constant(c));
    let list: Vec<ColOrder> = ir_sorted
        .list
        .iter()
        .filter(|c| !is_constant(&c.column))
        .cloned()
        .collect();
    let rest: Vec<&ExprIR> = keys.iter().filter(|k| !is_const_key(k)).collect();
    if rest.is_empty() || (stated_only && list.iter().take(rest.len()).any(|c| !c.stated)) {
        return None;
    }
    if rest.len() > 1
        && !rest
            .iter()
            .all(|k| expr_is_row_aligned(k.node(), expr_arena))
    {
        return None;
    }
    let mut rest_sorted = Vec::with_capacity(rest.len());
    for (idx, key) in rest.iter().enumerate() {
        rest_sorted.push(aexpr_sortedness(
            expr_arena.get(key.node()),
            expr_arena,
            input_schema,
            Some(list.get(idx..)?),
            idx + 1 < rest.len(),
        )?);
    }
    let mut rest_sorted = rest_sorted.into_iter();
    Some(
        keys.iter()
            .map(|k| {
                if is_const_key(k) {
                    AExprSorted {
                        descending: Some(false),
                        nulls_last: Some(false),
                    }
                } else {
                    rest_sorted.next().unwrap()
                }
            })
            .collect(),
    )
}

/// Are the equal values of the keys together contiguous, in any order of the runs?
///
/// The keys are matched as a set: against the set of columns of each prefix of the order list
/// (sorted or grouped), or against one of the exact `parted_sets`. Constant columns are ignored
/// in the keys and the list. Keys that are not plain columns need the keys to be sorted.
pub fn are_keys_parted(
    ir_sorted: Option<&IRSorted>,
    keys: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    input_schema: &Schema,
) -> bool {
    let Some(ir_sorted) = ir_sorted else {
        return false;
    };
    if keys.is_empty() {
        return false;
    }
    if are_keys_sorted_any(Some(ir_sorted), keys, expr_arena, input_schema).is_some() {
        return true;
    }

    let mut columns: Vec<&PlSmallStr> = Vec::with_capacity(keys.len());
    for key in keys {
        let Some(c) = into_column(key.node(), expr_arena) else {
            return false;
        };
        columns.push(c);
    }
    ir_sorted.are_columns_parted(&columns)
}

impl IRSorted {
    /// Are the equal values of the columns together contiguous, in any order of the runs? Plain
    /// columns only: see `are_keys_parted`.
    pub fn are_columns_parted(&self, columns: &[&PlSmallStr]) -> bool {
        let ir_sorted = self;
        let mut set: Vec<PlSmallStr> = Vec::with_capacity(columns.len());
        for &c in columns {
            if !ir_sorted.is_constant(c) && !set.contains(c) {
                set.push(c.clone());
            }
        }
        if set.is_empty() {
            // Every row has the same key.
            return !columns.is_empty();
        }
        // Constants are dropped from the sets as well: they don't split any run.
        if ir_sorted.parted_sets.iter().any(|s| {
            let reduced: Vec<PlSmallStr> = s
                .columns
                .iter()
                .filter(|c| !ir_sorted.is_constant(c))
                .cloned()
                .collect();
            same_set(&reduced, &set)
        }) {
            return true;
        }
        let mut prefix: Vec<&PlSmallStr> = Vec::new();
        for c in ir_sorted.list.iter() {
            if ir_sorted.is_constant(&c.column) {
                continue;
            }
            if !prefix.contains(&&c.column) {
                prefix.push(&c.column);
            }
            if prefix.len() > set.len() {
                return false;
            }
            if prefix.len() == set.len() && prefix.iter().all(|p| set.contains(p)) {
                return true;
            }
        }
        false
    }
}

/// A path a node takes only when its input has a fact about the order of the rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactPath {
    /// `Distinct` on keys that are parted: one pass over the runs of equal keys.
    PartedUnique,
    /// `GroupBy` on keys that are sorted modulo constants, or plain columns that are parted
    /// modulo constants, stated or inferred: the streaming `SortedGroupBy`, which closes a group
    /// when its run ends.
    SortedGroupBy,
}

impl FactPath {
    /// The path `ir` will take, given the facts of its input.
    ///
    /// The one place that decides it: streaming lowering calls it with the facts after the order
    /// pass (so a fact on an unordered edge has already been dropped), and the order pass calls it
    /// after its propagation, with the scans taken as ordered, to turn on the order of the scans
    /// of a node that will use them. The choice must not depend on anything else, or the two would
    /// disagree.
    pub fn select(
        ir: &IR,
        ir_arena: &Arena<IR>,
        expr_arena: &Arena<AExpr>,
        sortedness: &IRPlanSorted,
    ) -> Option<Self> {
        match ir {
            IR::GroupBy {
                input,
                keys,
                apply,
                options,
                ..
            } => {
                let input_schema = ir_arena.get(*input).schema(ir_arena);
                Self::select_group_by(
                    keys,
                    apply.is_some(),
                    options,
                    input_schema.as_ref(),
                    expr_arena,
                    sortedness.get(*input),
                )
            },
            IR::Distinct { input, options } => {
                let input_schema = ir_arena.get(*input).schema(ir_arena);
                Self::select_distinct(options, input_schema.as_ref(), sortedness.get(*input))
            },
            _ => None,
        }
    }

    /// `GroupBy`: the sorted path when the keys are sorted modulo constants, or are plain columns
    /// that are parted modulo constants (the node cuts runs of equal keys, in any order of the
    /// runs), stated or inferred (the lowering of `SortedGroupBy` needs the real order; stated and
    /// inferred facts both promise it). Keys that are all constant are refused.
    /// Rolling, dynamic and `apply` group_bys, keys of unknown dtype and objects in the input
    /// are never lowered to it.
    pub fn select_group_by(
        keys: &[ExprIR],
        has_apply: bool,
        options: &GroupbyOptionsIR,
        input_schema: &Schema,
        expr_arena: &Arena<AExpr>,
        input_sorted: Option<&IRSorted>,
    ) -> Option<Self> {
        if keys.is_empty()
            || has_apply
            || options.is_rolling()
            || options.is_dynamic()
            || input_schema.iter_values().any(|d| d.contains_objects())
            || keys.iter().any(|k| {
                k.dtype(input_schema, expr_arena)
                    .is_ok_and(|dtype| dtype.contains_unknown())
            })
        {
            return None;
        }
        if are_keys_sorted_any_modulo_constants(input_sorted, keys, expr_arena, input_schema, false)
            .is_some()
        {
            return Some(Self::SortedGroupBy);
        }
        // The node only needs equal keys to be contiguous, in any order of the runs: plain
        // columns that are parted (a prefix of the order in another order, a parted set), as
        // a set modulo constants.
        let input_sorted = input_sorted?;
        let columns = keys
            .iter()
            .map(|k| into_column(k.node(), expr_arena))
            .collect::<Option<Vec<_>>>()?;
        // Every row has the same key: the sorted path has nothing to gain.
        if columns.iter().all(|c| input_sorted.is_constant(c)) {
            return None;
        }
        input_sorted
            .are_columns_parted(&columns)
            .then_some(Self::SortedGroupBy)
    }

    /// `Distinct`: a parted unique when the keys are contiguous and which row of a run is kept
    /// doesn't matter beyond the first.
    pub fn select_distinct(
        options: &crate::plans::DistinctOptionsIR,
        input_schema: &Schema,
        input_sorted: Option<&IRSorted>,
    ) -> Option<Self> {
        use polars_core::frame::UniqueKeepStrategy as K;
        if !matches!(options.keep_strategy, K::First | K::Any) {
            return None;
        }
        let columns: Vec<&PlSmallStr> = match &options.subset {
            Some(subset) => subset.iter().collect(),
            None => input_schema.iter_names().collect(),
        };
        input_sorted?
            .are_columns_parted(&columns)
            .then_some(Self::PartedUnique)
    }
}

/// Is this expression sorted given the sortedness of the input dataframe?
///
/// Returns the way in which the expression is sorted, if it is sorted.
pub fn expr_is_sorted(
    ir_sorted: Option<&IRSorted>,
    expr: &ExprIR,
    expr_arena: &Arena<AExpr>,
    input_schema: &Schema,
) -> Option<AExprSorted> {
    aexpr_sortedness(
        expr_arena.get(expr.node()),
        expr_arena,
        input_schema,
        ir_sorted.map(|s| s.list.as_ref()),
        false,
    )
}

pub fn is_sorted(root: Node, ir_arena: &Arena<IR>, expr_arena: &Arena<AExpr>) -> Option<IRSorted> {
    let mut seen = PlIndexSet::default();
    let mut sortedness = PlIndexMap::default();
    let mut cache_proxy = PlIndexMap::default();
    let mut names_set_scratch = ScratchIndexSet::default();

    is_sorted_rec(
        root,
        ir_arena,
        expr_arena,
        &mut seen,
        &mut sortedness,
        &mut cache_proxy,
        &mut names_set_scratch,
        false,
        false,
    )
}

#[expect(clippy::too_many_arguments)]
#[recursive::recursive]
fn is_sorted_rec(
    root: Node,
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
    seen: &mut PlIndexSet<Node>,
    sortedness: &mut PlIndexMap<Node, IRSorted>,
    cache_proxy: &mut PlIndexMap<UniqueId, Option<IRSorted>>,
    names_set_scratch: &mut ScratchIndexSet<PlSmallStr>,
    create_full_map: bool,
    assume_scans_ordered: bool,
) -> Option<IRSorted> {
    if let Some(s) = sortedness.get(&root) {
        return Some(s.clone());
    }
    if !seen.insert(root) {
        return None;
    }

    macro_rules! rec {
        ($node:expr) => {{
            is_sorted_rec(
                $node,
                ir_arena,
                expr_arena,
                seen,
                sortedness,
                cache_proxy,
                names_set_scratch,
                create_full_map,
                assume_scans_ordered,
            )
        }};
    }

    if create_full_map {
        for input in ir_arena.get(root).inputs() {
            rec!(input);
        }
    }

    // @NOTE: Most of the below implementations are very very conservative.
    let sorted: Option<IRSorted> = match ir_arena.get(root) {
        #[cfg(feature = "python")]
        IR::PythonScan { .. } => None,
        IR::Slice { input, slice: _ } => rec!(*input),
        IR::Filter { input, predicate } => {
            let input = *input;
            let input_sorted = rec!(input);
            let mut constants = Vec::new();
            let input_schema = ir_arena.get(input).schema(ir_arena);
            filter_constants(
                predicate.node(),
                expr_arena,
                input_schema.as_ref(),
                &mut constants,
            );
            let constants = constants.into_iter().map(|c| Constant::new(c, true));
            match input_sorted {
                Some(s) => Some(s.with_constants(constants)),
                None => IRSorted::default().with_constants(constants).non_empty(),
            }
        },
        IR::Scan {
            sources,
            file_info,
            hive_parts,
            output_schema,
            scan_type,
            unified_scan_args,
            maintain_order,
            ..
        } => scan::scan_sortedness(
            sources,
            file_info,
            hive_parts.is_some(),
            output_schema.as_ref(),
            scan_type,
            unified_scan_args,
            *maintain_order || assume_scans_ordered,
        ),
        IR::DataFrameScan {
            df, output_schema, ..
        } => {
            let last_is_null = |c: &Column| Some(c.get(c.len().checked_sub(1)?).ok()?.is_null());
            let sorted_cols = df
                .columns()
                .iter()
                .filter_map(|c| {
                    // Skip projected-out columns.
                    if output_schema
                        .as_ref()
                        .is_some_and(|schema| !schema.contains(c.name()))
                    {
                        return None;
                    }

                    match c.is_sorted_flag() {
                        IsSorted::Not => None,
                        IsSorted::Ascending => Some(ColOrder::new(
                            c.name().clone(),
                            OrderKind::Asc,
                            Some(last_is_null(c).unwrap_or(false)),
                        )),
                        IsSorted::Descending => Some(ColOrder::new(
                            c.name().clone(),
                            OrderKind::Desc,
                            Some(last_is_null(c).unwrap_or(false)),
                        )),
                    }
                })
                .collect_vec();
            IRSorted::from_list(sorted_cols).non_empty()
        },
        IR::SimpleProjection { input, columns } => {
            let (input, columns) = (*input, columns.clone());
            rec!(input).and_then(|v| v.retain(|c| columns.contains(c)).non_empty())
        },
        IR::Select { input, expr, .. } => {
            let input = *input;
            let input_sorted = rec!(input);
            let input_schema = ir_arena.get(input).schema(ir_arena);

            // We can keep a sorted column if it was kept and not changed.
            let amort_passed_columns = names_set_scratch.get();
            amort_passed_columns.extend(expr.iter().filter_map(|e| {
                let column = into_column(e.node(), expr_arena)?;
                (column == e.output_name()).then(|| column.clone())
            }));
            let kept = input_sorted
                .as_ref()
                .map(|s| s.retain(|c| amort_passed_columns.contains(c)))
                .unwrap_or_default();
            let new_constants = expr_constants(expr, expr_arena, input_sorted.as_ref());
            let kept = if kept.list.is_empty() {
                let first = first_expr_ir_sorted(
                    expr,
                    expr_arena,
                    input_schema.as_ref(),
                    input_sorted.as_ref().map(|s| s.list.as_ref()),
                );
                kept.with_list(first.into_iter().collect())
            } else {
                kept
            };
            kept.with_constants(new_constants).non_empty()
        },
        IR::HStack { input, exprs, .. } => {
            let input = *input;
            let input_sorted = rec!(input);
            let input_schema = ir_arena.get(input).schema(ir_arena);

            // We can keep a sorted column if it was not overwritten.
            let amort_passed_columns = names_set_scratch.get();
            amort_passed_columns.extend(exprs.iter().filter_map(|e| {
                match into_column(e.node(), expr_arena) {
                    None => Some(e.output_name().clone()),
                    Some(c) if c == e.output_name() => None,
                    Some(_) => Some(e.output_name().clone()),
                }
            }));
            let kept = input_sorted
                .as_ref()
                .map(|s| s.retain(|c| !amort_passed_columns.contains(c)))
                .unwrap_or_default();
            let new_constants = expr_constants(exprs, expr_arena, input_sorted.as_ref());
            let kept = if kept.list.is_empty() {
                let first = first_expr_ir_sorted(
                    exprs,
                    expr_arena,
                    input_schema.as_ref(),
                    input_sorted.as_ref().map(|s| s.list.as_ref()),
                );
                kept.with_list(first.into_iter().collect())
            } else {
                kept
            };
            kept.with_constants(new_constants).non_empty()
        },
        IR::Window {
            input,
            exprs,
            maintain_order,
            ..
        } => {
            if !*maintain_order {
                return None;
            }
            let input_sorted = rec!(*input)?;
            input_sorted
                .retain(|c| !exprs.iter().any(|e| e.output_name() == c))
                .non_empty()
        },
        IR::Sort {
            input,
            by_column,
            slice: _,
            sort_options,
        } => {
            let input = *input;
            let input_sorted = rec!(input);
            let s = by_column
                .iter()
                .zip(&sort_options.descending)
                .zip(&sort_options.nulls_last)
                .map_while(|((e, &d), &nl)| {
                    into_column(e.node(), expr_arena)
                        .map(|c| ColOrder::from_aexpr(c.clone(), sorted_from_flags(d, nl)))
                })
                .collect::<Vec<_>>();

            // The rows are permuted: only the constants stay.
            let base = input_sorted.map(|s| s.only_constants()).unwrap_or_default();
            // @NOTE: this has always returned a fact, even an empty one.
            Some(base.with_list(s))
        },
        IR::Cache { input, id } => {
            let (input, id) = (*input, *id);
            if let Some(s) = cache_proxy.get(&id) {
                s.clone()
            } else {
                let s = rec!(input);
                cache_proxy.insert(id, s.clone());
                s
            }
        },
        // A user function (`map_groups`) may return any rows: nothing is known about its output,
        // also for rolling and dynamic group_bys.
        IR::GroupBy { apply: Some(_), .. } => None,
        #[cfg(feature = "dynamic_group_by")]
        IR::GroupBy { keys, options, .. } if options.is_rolling() => {
            let Some(rolling_options) = &options.rolling else {
                unreachable!()
            };
            // With keys, the index column is only sorted within each group.
            keys.is_empty().then(|| {
                IRSorted::from_list([ColOrder::new(
                    rolling_options.index_column.clone(),
                    OrderKind::SortedUnknown,
                    None,
                )])
            })
        },
        #[cfg(feature = "dynamic_group_by")]
        IR::GroupBy { keys, options, .. } if options.is_dynamic() => {
            let Some(dynamic_options) = &options.dynamic else {
                unreachable!()
            };
            keys.is_empty().then(|| {
                IRSorted::from_list([ColOrder::new(
                    dynamic_options.index_column.clone(),
                    OrderKind::SortedUnknown,
                    None,
                )])
            })
        },
        IR::GroupBy {
            input,
            keys,
            maintain_order,
            apply,
            ..
        } => {
            let input = *input;
            let input_sorted = rec!(input);

            // A user function (`map_groups`) may return several rows per key or rewrite the
            // key columns: nothing is known about its output.
            if apply.is_some() {
                return None;
            }

            // The output has one row per distinct key, in any order of the rows.
            let key_names = keys.iter().map(|e| e.output_name().clone()).collect_vec();
            let constants = expr_constants(keys, expr_arena, input_sorted.as_ref());
            let base = IRSorted::default()
                .with_parted_set(key_names, true)
                .with_constants(constants);

            // The sorted keys that were kept and not changed stay sorted if the order is kept.
            match input_sorted {
                Some(input_sorted) if *maintain_order => {
                    let amort_passed_columns = names_set_scratch.get();
                    amort_passed_columns.extend(keys.iter().filter_map(|e| {
                        let column = into_column(e.node(), expr_arena)?;
                        (column == e.output_name()).then(|| column.clone())
                    }));
                    let kept = input_sorted.retain(|c| amort_passed_columns.contains(c));
                    let list = if kept.list.is_empty() {
                        let input_schema = ir_arena.get(input).schema(ir_arena);
                        first_expr_ir_sorted(keys, expr_arena, input_schema.as_ref(), None)
                            .into_iter()
                            .collect()
                    } else {
                        kept.list.to_vec()
                    };
                    Some(base.with_list(list))
                },
                _ => Some(base),
            }
        },
        IR::Join {
            input_left,
            input_right,
            schema: _,
            options,
        } => {
            use MaintainOrderJoin as MO;
            let args = &options.args;
            let keeps_left_order = matches!(args.maintain_order, MO::Left | MO::LeftRight);
            let keeps_right_order = matches!(args.maintain_order, MO::Right | MO::RightLeft);
            // The output rows follow the rows of one side, each one kept zero or more times
            // in a row, so the sorted columns of that side stay sorted.
            match &args.how {
                JoinType::Inner | JoinType::Left if keeps_left_order => rec!(*input_left),
                #[cfg(feature = "semi_anti_join")]
                JoinType::Semi | JoinType::Anti if keeps_left_order => rec!(*input_left),
                JoinType::Inner | JoinType::Right if keeps_right_order => {
                    let (input_left, input_right) = (*input_left, *input_right);
                    let right_sorted = rec!(input_right)?;
                    let left_schema = ir_arena.get(input_left).schema(ir_arena);
                    let right_schema = ir_arena.get(input_right).schema(ir_arena);
                    let output_names =
                        join_right_output_names(&left_schema, &right_schema, options).ok()?;
                    let rename = |c: &PlSmallStr| output_names[right_schema.index_of(c)?].clone();
                    let list = right_sorted
                        .list
                        .iter()
                        .map_while(|s| {
                            Some(
                                ColOrder::new(rename(&s.column)?, s.kind, s.nulls_last)
                                    .with_stated(s.stated),
                            )
                        })
                        .collect_vec();
                    let parted_sets = right_sorted
                        .parted_sets
                        .iter()
                        .filter_map(|set| {
                            Some(PartedSet {
                                columns: set.columns.iter().map(&rename).collect::<Option<_>>()?,
                                stated: set.stated,
                            })
                        })
                        .collect();
                    let constants = right_sorted
                        .constants
                        .iter()
                        .filter_map(|c| Some(Constant::new(rename(&c.column)?, c.stated)))
                        .collect();
                    IRSorted {
                        list: list.into(),
                        parted_sets,
                        constants,
                    }
                    .non_empty()
                },
                _ => None,
            }
        },
        IR::Gather {
            input,
            idxs,
            null_on_oob,
        } => {
            let input = *input;
            let idxs = *idxs;
            let null_on_oob = *null_on_oob;
            let input_sorted = rec!(input)?;
            let idxs_sorted = rec!(idxs)?;
            if idxs_sorted.list.len() != 1 {
                return None;
            }
            let idxs_sorted = &idxs_sorted.list[0];
            // Grouped indices don't make a monotone gather.
            if !idxs_sorted.kind.is_sorted() {
                return None;
            }

            // The null locations must be known and match exactly, or we might
            // get a mixture of nulls at start and end.
            for s in input_sorted.list.iter() {
                if s.kind.is_sorted()
                    && (s.nulls_last.is_none() || s.nulls_last != idxs_sorted.nulls_last)
                {
                    return None;
                }
            }

            // Furthermore, if out-of-bounds can create nulls those must match the null location,
            // that is, the larger indices must be on the side where the nulls are.
            if null_on_oob {
                if idxs_sorted.nulls_last.is_none()
                    || idxs_sorted.nulls_last != idxs_sorted.kind.descending().map(|b| !b)
                {
                    return None;
                }
            }

            let out_sorted = input_sorted
                .list
                .iter()
                .map(|s| {
                    match idxs_sorted.kind {
                        OrderKind::Asc => s.clone(),
                        OrderKind::Desc => s.reverse(),
                        OrderKind::SortedUnknown | OrderKind::Grouped => ColOrder::new(
                            s.column.clone(),
                            if s.kind.is_sorted() {
                                OrderKind::SortedUnknown
                            } else {
                                OrderKind::Grouped
                            },
                            None,
                        ),
                    }
                    .with_stated(s.stated && idxs_sorted.stated)
                })
                .collect_vec();
            Some(IRSorted::from_list(out_sorted))
        },
        IR::MapFunction { input, function } => match function {
            FunctionIR::Hint(hint) => match hint {
                HintIR::Sorted(v) => {
                    // The hint states the order of the unchanged rows.
                    let base = rec!(*input).unwrap_or_default();
                    Some(base.with_list(v.iter().map(ColOrder::from_sorted).collect()))
                },
                #[expect(unreachable_patterns)]
                _ => rec!(*input),
            },
            FunctionIR::Explode { columns, .. } => {
                let input_sorted = rec!(*input)?;
                let explode_names = names_set_scratch.get();
                explode_names.extend(columns.iter().cloned());

                // Truncate the sortedness to the first exploded column if one exists. The
                // other rows are repeated, so there is no set left that is parted.
                let mut sorted = input_sorted.retain(|c| !explode_names.contains(c));
                sorted.parted_sets = Arc::default();
                sorted.non_empty()
            },
            FunctionIR::RowIndex { name, .. } => {
                // e.g. sort([A, B]).with_row_index(), is valid to be sorted to either of:
                // 1) [index, A, B]
                // 2) [A, B, index]
                // We choose (2), as that does better for the following case:
                // `.sort([A, B]).with_row_index().join_asof(on=[A, B])`
                // as the join_asof can successfully validate the input has a sorted (prefix) of
                // [A, B],
                let input_sorted = rec!(*input).unwrap_or_default();
                let mut list = input_sorted.list.to_vec();
                list.push(ColOrder::new(name.clone(), OrderKind::Asc, Some(false)));
                // The new column is never a constant or in a set.
                let mut sorted = input_sorted.retain(|c| c != name);
                sorted.list = list.into();
                Some(sorted)
            },
            _ => None,
        },
        IR::Union { .. } => None,
        IR::HConcat { .. } => None,
        IR::Sink { .. } => None,
        IR::SinkMultiple { .. } => None,
        #[cfg(feature = "merge_sorted")]
        IR::MergeSorted { key, .. } => Some(IRSorted::from_list(
            key.iter()
                .map(|column| ColOrder::new(column.clone(), OrderKind::SortedUnknown, None))
                .collect_vec(),
        )),
        IR::Distinct { input, options } => {
            let input = *input;
            let input_sorted = rec!(input);

            // The output has one row per distinct subset, in any order of the rows.
            let subset = match &options.subset {
                Some(subset) => subset.to_vec(),
                None => ir_arena
                    .get(input)
                    .schema(ir_arena)
                    .iter_names()
                    .cloned()
                    .collect(),
            };
            // The rows are a subset of the input rows. In their order, the input facts stay.
            let base = match input_sorted {
                Some(s) if options.maintain_order => s,
                Some(s) => s.only_constants(),
                None => IRSorted::default(),
            };
            Some(base.with_parted_set(subset, true))
        },
        IR::UnoptimizedDispatch { .. } => None,
        IR::Recursive { .. } | IR::WorkingTableScan { .. } => None,
        IR::Resolver { resolved_ir, .. } => {
            if let Some(node) = *resolved_ir {
                rec!(node)
            } else {
                None
            }
        },
        IR::Invalid => unreachable!(),
    };

    if let Some(sorted) = sorted.clone() {
        sortedness.insert(root, sorted);
    }
    sorted
}

fn first_expr_ir_sorted(
    exprs: &[ExprIR],
    arena: &Arena<AExpr>,
    schema: &Schema,
    input_sorted: Option<&[ColOrder]>,
) -> Option<ColOrder> {
    // The expression may be derived from the first column of the input order.
    let derived_stated = input_sorted
        .and_then(|l| l.first())
        .is_none_or(|c| c.stated);
    exprs.iter().find_map(|e| {
        let ae = arena.get(e.node());
        // A `set_sorted` hint states the order itself, whatever the input order is.
        let stated = derived_stated
            || matches!(
                ae,
                AExpr::Function {
                    function: IRFunctionExpr::SetSortedFlag(_),
                    ..
                }
            );
        aexpr_sortedness(ae, arena, schema, input_sorted, false)
            .map(|s| ColOrder::from_aexpr(e.output_name().clone(), s).with_stated(stated))
    })
}

fn sorted_from_flags(descending: bool, nulls_last: bool) -> AExprSorted {
    AExprSorted {
        descending: Some(descending),
        nulls_last: Some(nulls_last),
    }
}

/// The expressions that are constant: a scalar literal, or a constant column.
fn expr_constants(
    exprs: &[ExprIR],
    arena: &Arena<AExpr>,
    input_sorted: Option<&IRSorted>,
) -> Vec<Constant> {
    exprs
        .iter()
        .filter_map(|e| {
            let stated = match arena.get(e.node()) {
                AExpr::Literal(lv) if lv.is_scalar() => true,
                AExpr::Column(c) => {
                    input_sorted?
                        .constants
                        .iter()
                        .find(|k| k.column == *c)?
                        .stated
                },
                _ => return None,
            };
            Some(Constant::new(e.output_name().clone(), stated))
        })
        .collect()
}

/// Collect the columns that a predicate pins to a single value: the conjuncts `col == literal`
/// where the literal is not null. Floats qualify: the rows that pass are equal under Polars' total
/// equality, which group_by, unique and the sorted checks all use.
fn filter_constants(
    predicate: Node,
    arena: &Arena<AExpr>,
    schema: &Schema,
    out: &mut Vec<PlSmallStr>,
) {
    let AExpr::BinaryExpr { left, op, right } = arena.get(predicate) else {
        return;
    };
    match op {
        Operator::And | Operator::LogicalAnd => {
            filter_constants(*left, arena, schema, out);
            filter_constants(*right, arena, schema, out);
        },
        Operator::Eq => {
            let (col, lit) = match (arena.get(*left), arena.get(*right)) {
                (AExpr::Column(c), AExpr::Literal(lv)) | (AExpr::Literal(lv), AExpr::Column(c)) => {
                    (c, lv)
                },
                _ => return,
            };
            if !lit.is_scalar() || lit.is_null() {
                return;
            }
            if schema.get(col).is_none() {
                return;
            }
            if !out.contains(col) {
                out.push(col.clone());
            }
        },
        _ => {},
    }
}

/// With `keep_distinct`, the expression must also keep different values different. This is needed
/// for all but the last of several sort keys, as a key is only sorted among equal values of the
/// keys before it. A value that does not come from the sorted column, such as a literal, does not
/// keep them different.
#[recursive::recursive]
pub fn aexpr_sortedness(
    aexpr: &AExpr,
    arena: &Arena<AExpr>,
    schema: &Schema,
    input_sorted: Option<&[ColOrder]>,
    keep_distinct: bool,
) -> Option<AExprSorted> {
    match aexpr {
        AExpr::Element | AExpr::EvalColumn(_) => None,
        AExpr::Explode { .. } => None,
        AExpr::Column(col) => {
            let fst = input_sorted?.first()?;
            if fst.column == col {
                fst.as_sorted()
            } else {
                None
            }
        },
        #[cfg(feature = "dtype-struct")]
        AExpr::StructField(_) => None,
        AExpr::Literal(_) | AExpr::Len | AExpr::Sort { .. } if keep_distinct => None,
        AExpr::Literal(lv) if lv.is_scalar() => Some(AExprSorted {
            descending: Some(false),
            nulls_last: Some(false),
        }),
        AExpr::Literal(_) => None,

        AExpr::Len => Some(AExprSorted {
            descending: Some(false),
            nulls_last: Some(false),
        }),
        AExpr::Cast {
            expr,
            dtype,
            options,
        } if dtype.is_primitive_numeric() => {
            let expr = arena.get(*expr);
            let expr_sortedness =
                aexpr_sortedness(expr, arena, schema, input_sorted, keep_distinct)?;
            let input_dtype = expr.to_dtype(&ToFieldContext::new(arena, schema)).ok()?;
            // A strict integer cast raises instead of changing a value, and a widening cast keeps
            // all values.
            let keeps_values = match options {
                CastOptions::Strict if dtype.is_integer() && input_dtype.is_integer() => true,
                _ => {
                    &input_dtype == dtype
                        || get_numeric_upcast_supertype_lossless(&input_dtype, dtype).as_ref()
                            == Some(dtype)
                },
            };
            keeps_values.then_some(expr_sortedness)
        },
        // A cast to a wider Decimal keeps all values, so it can't fail or add nulls.
        #[cfg(feature = "dtype-decimal")]
        AExpr::Cast {
            expr,
            dtype: DataType::Decimal(prec, scale),
            options: _,
        } => {
            let expr = arena.get(*expr);
            let DataType::Decimal(input_prec, input_scale) =
                expr.to_dtype(&ToFieldContext::new(arena, schema)).ok()?
            else {
                return None;
            };
            if *scale < input_scale || prec - scale < input_prec - input_scale {
                return None;
            }
            aexpr_sortedness(expr, arena, schema, input_sorted, keep_distinct)
        },
        AExpr::Cast { .. } => None, // @TODO: More casts are allowed
        AExpr::Sort { expr: _, options } => Some(AExprSorted {
            descending: Some(options.descending),
            nulls_last: Some(options.nulls_last),
        }),
        AExpr::Function {
            input,
            function,
            options: _,
        } => function_expr_sortedness(function, input, arena, schema, input_sorted, keep_distinct),
        AExpr::Filter { input, by: _ }
        | AExpr::Slice {
            input,
            offset: _,
            length: _,
        } => aexpr_sortedness(
            arena.get(*input),
            arena,
            schema,
            input_sorted,
            keep_distinct,
        ),

        #[cfg(feature = "round_series")]
        AExpr::BinaryExpr {
            left,
            op: Operator::Multiply,
            right,
        } => {
            let (input, factor) = match (int_literal(*left, arena), int_literal(*right, arena)) {
                (None, Some(factor)) => (*left, factor),
                (Some(factor), None) => (*right, factor),
                _ => return None,
            };
            // Integer multiplication wraps on overflow, so only allow it if the input has bounds
            // that can't overflow.
            let AExpr::Function {
                input: clip_inputs,
                function:
                    IRFunctionExpr::Clip {
                        has_min: true,
                        has_max: true,
                    },
                ..
            } = arena.get(input)
            else {
                return None;
            };
            let (min, max) = int_clip_bounds(clip_inputs, arena)?;
            let dtype = aexpr.to_dtype(&ToFieldContext::new(arena, schema)).ok()?;
            if factor <= 0 || !dtype.is_integer() {
                return None;
            }
            let dtype_min = dtype.min().ok()?.value().extract::<i128>()?;
            let dtype_max = dtype.max().ok()?.value().extract::<i128>()?;
            if min.checked_mul(factor)? < dtype_min || max.checked_mul(factor)? > dtype_max {
                return None;
            }
            aexpr_sortedness(arena.get(input), arena, schema, input_sorted, keep_distinct)
        },
        AExpr::BinaryExpr { .. }
        | AExpr::Gather { .. }
        | AExpr::SortBy { .. }
        | AExpr::Agg(_)
        | AExpr::Ternary { .. }
        | AExpr::AnonymousAgg { .. }
        | AExpr::AnonymousFunction { .. }
        | AExpr::Eval { .. }
        | AExpr::Over { .. } => None,

        #[cfg(feature = "dtype-struct")]
        AExpr::StructEval { .. } => None,

        #[cfg(feature = "dynamic_group_by")]
        AExpr::Rolling { .. } => None,
    }
}

pub fn function_expr_sortedness(
    function: &IRFunctionExpr,
    inputs: &[ExprIR],
    arena: &Arena<AExpr>,
    schema: &Schema,
    input_sorted: Option<&[ColOrder]>,
    keep_distinct: bool,
) -> Option<AExprSorted> {
    macro_rules! rec_ae {
        ($node:expr) => {{ aexpr_sortedness(arena.get($node), arena, schema, input_sorted, keep_distinct) }};
    }

    match function {
        // These can make different values equal or don't come from the sorted column.
        #[cfg(feature = "rle")]
        IRFunctionExpr::RLEID if keep_distinct => None,
        IRFunctionExpr::SetSortedFlag(_)
        | IRFunctionExpr::FillNullWithStrategy(
            FillNullStrategy::Forward(None) | FillNullStrategy::Backward(None),
        ) if keep_distinct => None,

        #[cfg(feature = "rle")]
        IRFunctionExpr::RLEID => Some(AExprSorted {
            descending: Some(false),
            nulls_last: Some(false),
        }),
        IRFunctionExpr::SetSortedFlag(sortedness) => sortedness.descending.map(|_| *sortedness),

        IRFunctionExpr::Unique(true)
        | IRFunctionExpr::DropNulls
        | IRFunctionExpr::DropNans
        | IRFunctionExpr::FillNullWithStrategy(
            FillNullStrategy::Forward(None) | FillNullStrategy::Backward(None),
        ) => {
            let [e] = inputs else {
                return None;
            };

            rec_ae!(e.node())
        },
        #[cfg(feature = "mode")]
        IRFunctionExpr::Mode {
            maintain_order: true,
        } => {
            let [e] = inputs else {
                return None;
            };

            rec_ae!(e.node())
        },

        #[cfg(feature = "range")]
        IRFunctionExpr::Range(range) => {
            use crate::plans::IRRangeFunction as R;
            match range {
                // `int_range(0, ..., step=1, dtype=UNSIGNED)`
                R::IntRange { step: 1, dtype }
                    if dtype.is_unsigned_integer()
                        && constant_evaluate(inputs[0].node(), arena, schema, 0)??
                            .extract_i64()
                            .is_ok_and(|v| v == 0) =>
                {
                    Some(AExprSorted {
                        descending: Some(false),
                        nulls_last: Some(false),
                    })
                },

                _ => None,
            }
        },

        IRFunctionExpr::ToPhysical => {
            let [e] = inputs else {
                return None;
            };
            // Categoricals don't sort by their physical value.
            let dtype = arena
                .get(e.node())
                .to_dtype(&ToFieldContext::new(arena, schema))
                .ok()?;
            if !(dtype.is_primitive_numeric() || dtype.is_decimal() || dtype.is_temporal()) {
                return None;
            }
            rec_ae!(e.node())
        },

        #[cfg(feature = "round_series")]
        IRFunctionExpr::Clip {
            has_min: true,
            has_max: true,
        } => {
            // Clipping can make different values equal.
            if keep_distinct {
                return None;
            }
            int_clip_bounds(inputs, arena)?;
            let e = inputs[0].node();
            let dtype = arena
                .get(e)
                .to_dtype(&ToFieldContext::new(arena, schema))
                .ok()?;
            if !dtype.is_integer() {
                return None;
            }
            rec_ae!(e)
        },

        IRFunctionExpr::Reverse => {
            let [e] = inputs else {
                return None;
            };

            let sortedness = rec_ae!(e.node())?;
            Some(sortedness.reverse())
        },

        #[cfg(all(feature = "strings", feature = "concat_str"))]
        IRFunctionExpr::StringExpr(IRStringFunction::ConcatHorizontal {
            ignore_nulls: false,
            delimiter: _,
        }) => {
            let [e] = inputs else {
                return None;
            };

            rec_ae!(e.node())
        },

        _ => None,
    }
}

/// The bounds of `clip(x, min, max)` with integer literal bounds.
#[cfg(feature = "round_series")]
fn int_clip_bounds(inputs: &[ExprIR], arena: &Arena<AExpr>) -> Option<(i128, i128)> {
    let [_, min, max] = inputs else {
        return None;
    };
    let (min, max) = (
        int_literal(min.node(), arena)?,
        int_literal(max.node(), arena)?,
    );
    (min <= max).then_some((min, max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::OutputName;

    #[test]
    fn test_with_constants_is_stated_if_any_source_states_it() {
        let inferred = || IRSorted {
            constants: [Constant::new("c".into(), false)].into(),
            ..Default::default()
        };
        // A filter states `c == lit` itself.
        let merged = inferred().with_constants([Constant::new("c".into(), true)]);
        assert!(merged.is_stated_constant("c"));
        // An inferred source doesn't weaken a stated one.
        let merged = IRSorted::default()
            .with_constants([Constant::new("c".into(), true)])
            .with_constants([Constant::new("c".into(), false)]);
        assert!(merged.is_stated_constant("c"));
        let merged = inferred().with_constants([Constant::new("c".into(), false)]);
        assert!(merged.is_constant("c") && !merged.is_stated_constant("c"));
    }

    #[test]
    fn test_with_parted_set_is_stated_if_any_source_states_it() {
        let set = || vec![PlSmallStr::from("a"), PlSmallStr::from("b")];
        let merged = IRSorted::default()
            .with_parted_set(set(), false)
            .with_parted_set(set(), true);
        assert!(merged.parted_sets[0].stated);
        let merged = IRSorted::default()
            .with_parted_set(set(), true)
            .with_parted_set(set(), false);
        assert!(merged.parted_sets[0].stated);
        let merged = IRSorted::default()
            .with_parted_set(set(), false)
            .with_parted_set(set(), false);
        assert!(!merged.parted_sets[0].stated);
    }

    #[test]
    fn test_set_sorted_expr_is_stated_over_an_inferred_input() {
        let mut arena = Arena::new();
        let a = arena.add(AExpr::Column("a".into()));
        let hint = arena.add(AExpr::Function {
            input: vec![ExprIR::from_node(a, &arena)],
            function: IRFunctionExpr::SetSortedFlag(AExprSorted {
                descending: Some(false),
                nulls_last: Some(false),
            }),
            options: Default::default(),
        });
        let exprs = [ExprIR::new(hint, OutputName::Alias("a".into()))];
        let schema = Schema::from_iter([Field::new("a".into(), DataType::Int64)]);
        let inferred_input = [ColOrder::new("a".into(), OrderKind::Asc, Some(false)).inferred()];
        let first = first_expr_ir_sorted(&exprs, &arena, &schema, Some(&inferred_input)).unwrap();
        assert!(first.stated);
        // A plain column derived from the inferred order stays inferred.
        let plain = [ExprIR::new(a, OutputName::ColumnLhs("a".into()))];
        let first = first_expr_ir_sorted(&plain, &arena, &schema, Some(&inferred_input)).unwrap();
        assert!(!first.stated);
    }
}
