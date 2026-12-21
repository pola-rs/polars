//! The clause of a query block that a visitor is in, which decides the names in scope:
//!
//! - A FROM item reads the FROM items before it.
//! - The expressions of a PIVOT or UNPIVOT read only its own columns.
//! - WHERE and join conditions read the columns of the FROM items.
//! - A SELECT item also reads the aliases of SELECT items.
//! - ORDER BY, GROUP BY, HAVING, DISTINCT ON, QUALIFY and WINDOW read SELECT items by any
//!   name they have.
use std::ops::ControlFlow;

use polars_core::prelude::PlHashMap;
use sqlparser::ast::{
    Expr as SQLExpr, OrderBy, Select, TableFactor, TableWithJoins, Visit, Visitor,
};

use crate::dyn_visit;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Clause {
    /// A FROM item.
    From,
    /// The expressions of a PIVOT or UNPIVOT, not its input table.
    Pivot,
    /// WHERE or a join condition.
    Condition,
    /// A SELECT item.
    Item,
    /// A clause that reads the SELECT items.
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
            let scope = ClauseScope {
                clause: Clause::Pivot,
                ..scope
            };
            match factor {
                TableFactor::Pivot {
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
                },
                TableFactor::Unpivot { value, columns, .. } => {
                    self.add(value, scope);
                    self.add(columns, scope);
                },
                _ => {},
            }
        }
        let scope = |clause| ClauseScope { clause, start, end };
        for tbl in &select.from {
            self.add_join_conditions(tbl, scope(Clause::Condition));
        }
        self.add(&select.selection, scope(Clause::Condition));
        self.add(&select.projection, scope(Clause::Item));
        let reads_items = scope(Clause::ReadsItems);
        self.add(&select.distinct, reads_items);
        self.add(&select.group_by, reads_items);
        self.add(&select.having, reads_items);
        self.add(&select.qualify, reads_items);
        self.add(&select.named_window, reads_items);
    }

    /// Adds the ORDER BY of the query blocks.
    pub(crate) fn add_order_by(&mut self, order_by: &OrderBy) {
        let scope = ClauseScope {
            clause: Clause::ReadsItems,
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
                table_with_joins, ..
            } = factor
            {
                self.add_join_conditions(table_with_joins, scope);
            }
        }
    }

    fn add(&mut self, node: &impl Visit, scope: ClauseScope) {
        struct Outermost<'a> {
            exprs: &'a mut PlHashMap<*const SQLExpr, ClauseScope>,
            scope: ClauseScope,
            depth: usize,
        }

        impl Visitor for Outermost<'_> {
            type Break = ();

            fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
                if self.depth == 0 {
                    self.exprs.insert(std::ptr::from_ref(expr), self.scope);
                }
                self.depth += 1;
                ControlFlow::Continue(())
            }

            fn post_visit_expr(&mut self, _expr: &SQLExpr) -> ControlFlow<()> {
                self.depth -= 1;
                ControlFlow::Continue(())
            }
        }

        let _ = dyn_visit::visit(
            node,
            &mut Outermost {
                exprs: &mut self.exprs,
                scope,
                depth: 0,
            },
        );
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
