//! The clause of a query block that a visitor is in, which decides the names in scope:
//!
//! - A FROM item reads the FROM items before it.
//! - The expressions of a PIVOT or UNPIVOT read only its own columns, and ORDER BY of a set
//!   operation reads only the columns of its result.
//! - WHERE and join conditions read the columns of the FROM items.
//! - A SELECT item also reads the aliases of SELECT items.
//! - HAVING also reads SELECT items that are a column or field.
//! - ORDER BY, GROUP BY, DISTINCT ON, QUALIFY and WINDOW read SELECT items by any name they
//!   have, also one that only the planner gives them.
use polars_core::prelude::PlHashMap;
use sqlparser::ast::{Expr as SQLExpr, OrderBy, Select, TableFactor, TableWithJoins, Visit};

use crate::macros::root_exprs;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Clause {
    /// A FROM item.
    From,
    /// The expressions of a PIVOT or UNPIVOT, not its input table, ORDER BY of a set
    /// operation, or a join condition in a join whose alias renames its columns.
    OwnColumns,
    /// WHERE or a join condition.
    Condition,
    /// A SELECT item.
    Item,
    GroupBy,
    Having,
    /// A clause that reads the SELECT items by any name.
    ReadsItems,
}

/// A clause, and the range of the FROM items it reads.
#[derive(Clone, Copy)]
pub(crate) struct ClauseScope {
    pub(crate) clause: Clause,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// The clauses of a query block, or of the query blocks of a set operation. A visitor calls
/// [`Self::at_factor`] and [`Self::at_expr`] on every FROM item and expression it enters.
pub(crate) struct Clauses {
    factors: PlHashMap<*const TableFactor, ClauseScope>,
    /// The outermost expressions of each clause.
    exprs: PlHashMap<*const SQLExpr, ClauseScope>,
    pub(crate) current: ClauseScope,
}

impl Clauses {
    /// The clauses of query blocks that together have `count` FROM items.
    pub(crate) fn new(count: usize) -> Self {
        Self {
            factors: PlHashMap::default(),
            exprs: PlHashMap::default(),
            current: ClauseScope {
                clause: Clause::Item,
                start: 0,
                end: count,
            },
        }
    }

    /// Adds the clauses of `select`, whose FROM items are `start..end`. `factors` has each FROM
    /// item with the end of the range it reads.
    pub(crate) fn add_select<'a>(
        &mut self,
        select: &Select,
        start: usize,
        end: usize,
        factors: impl IntoIterator<Item = (usize, &'a TableFactor)>,
    ) {
        for (end, factor) in factors {
            let scope = ClauseScope {
                clause: Clause::From,
                start,
                end,
            };
            self.factors.insert(std::ptr::from_ref(factor), scope);
            self.add_pivots(
                factor,
                ClauseScope {
                    clause: Clause::OwnColumns,
                    ..scope
                },
            );
        }
        let scope = |clause| ClauseScope { clause, start, end };
        for tbl in &select.from {
            self.add_join_conditions(tbl, scope(Clause::Condition));
        }
        self.add(&select.selection, scope(Clause::Condition));
        self.add(&select.projection, scope(Clause::Item));
        let reads_items = scope(Clause::ReadsItems);
        self.add(&select.distinct, reads_items);
        self.add(&select.group_by, scope(Clause::GroupBy));
        self.add(&select.having, scope(Clause::Having));
        self.add(&select.qualify, reads_items);
        self.add(&select.named_window, reads_items);
    }

    /// Adds the ORDER BY of the query block, or of the set operation.
    pub(crate) fn add_order_by(&mut self, order_by: &OrderBy, is_set_operation: bool) {
        let scope = ClauseScope {
            clause: if is_set_operation {
                Clause::OwnColumns
            } else {
                Clause::ReadsItems
            },
            ..self.current
        };
        self.add(order_by, scope);
    }

    fn add_join_conditions(&mut self, tbl: &TableWithJoins, scope: ClauseScope) {
        for join in &tbl.joins {
            self.add(&join.join_operator, scope);
        }
        for factor in std::iter::once(&tbl.relation).chain(tbl.joins.iter().map(|j| &j.relation)) {
            if let TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } = factor
            {
                // The FROM items only have the columns that the alias names.
                let renames = alias
                    .as_ref()
                    .is_some_and(|alias| !alias.columns.is_empty());
                let clause = if renames {
                    Clause::OwnColumns
                } else {
                    scope.clause
                };
                self.add_join_conditions(table_with_joins, ClauseScope { clause, ..scope });
            }
        }
    }

    /// Adds the expressions of `factor` if it is a pivot, and those of the pivots it reads.
    fn add_pivots(&mut self, factor: &TableFactor, scope: ClauseScope) {
        match factor {
            TableFactor::Pivot {
                table,
                aggregate_functions,
                value_column,
                value_source,
                default_on_null,
                ..
            } => {
                self.add(aggregate_functions, scope);
                self.add(value_column, scope);
                self.add(value_source, scope);
                self.add(default_on_null, scope);
                self.add_pivots(table, scope);
            },
            TableFactor::Unpivot {
                table,
                value,
                columns,
                ..
            } => {
                self.add(value, scope);
                self.add(columns, scope);
                self.add_pivots(table, scope);
            },
            _ => {},
        }
    }

    fn add(&mut self, node: &impl Visit, scope: ClauseScope) {
        let roots = root_exprs(node);
        self.exprs
            .extend(roots.into_iter().map(|expr| (expr, scope)));
    }

    pub(crate) fn at_factor(&mut self, factor: &TableFactor) {
        if let Some(scope) = self.factors.get(&std::ptr::from_ref(factor)) {
            self.current = *scope;
        }
    }

    pub(crate) fn at_expr(&mut self, expr: &SQLExpr) {
        if let Some(scope) = self.exprs.get(&std::ptr::from_ref(expr)) {
            self.current = *scope;
        }
    }
}
