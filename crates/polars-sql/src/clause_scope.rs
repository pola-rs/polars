//! The clause of a query block that a visitor is in, which decides the names in scope:
//!
//! - A FROM item reads the FROM items before it.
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
    /// A FROM item that reads the FROM items before this index.
    From(usize),
    /// WHERE or a join condition.
    Condition,
    /// A SELECT item.
    Item,
    /// A clause that reads the SELECT items.
    ReadsItems,
}

/// The clauses of a query block, or of the query blocks of a set operation. A visitor calls
/// [`Self::at_factor`] and [`Self::at_expr`] on every FROM item and expression it enters.
pub(crate) struct Clauses {
    factors: PlHashMap<*const TableFactor, usize>,
    /// The outermost expressions of each clause.
    exprs: PlHashMap<*const SQLExpr, Clause>,
    pub(crate) current: Clause,
}

impl Clauses {
    /// `factors` are the FROM items of `selects`, each with the index [`Clause::From`] has.
    pub(crate) fn new<'a>(
        selects: &[&Select],
        order_by: Option<&OrderBy>,
        factors: impl IntoIterator<Item = (usize, &'a TableFactor)>,
    ) -> Self {
        let mut clauses = Self {
            factors: factors
                .into_iter()
                .map(|(index, factor)| (std::ptr::from_ref(factor), index))
                .collect(),
            exprs: PlHashMap::default(),
            current: Clause::Item,
        };
        for select in selects {
            for tbl in &select.from {
                clauses.add_join_conditions(tbl);
            }
            clauses.add(&select.selection, Clause::Condition);
            clauses.add(&select.projection, Clause::Item);
            clauses.add(&select.distinct, Clause::ReadsItems);
            clauses.add(&select.group_by, Clause::ReadsItems);
            clauses.add(&select.having, Clause::ReadsItems);
            clauses.add(&select.qualify, Clause::ReadsItems);
            clauses.add(&select.named_window, Clause::ReadsItems);
        }
        if let Some(order_by) = order_by {
            clauses.add(order_by, Clause::ReadsItems);
        }
        clauses
    }

    fn add_join_conditions(&mut self, tbl: &TableWithJoins) {
        for join in &tbl.joins {
            self.add(&join.join_operator, Clause::Condition);
        }
        for factor in std::iter::once(&tbl.relation).chain(tbl.joins.iter().map(|j| &j.relation)) {
            if let TableFactor::NestedJoin {
                table_with_joins, ..
            } = factor
            {
                self.add_join_conditions(table_with_joins);
            }
        }
    }

    fn add(&mut self, node: &impl Visit, clause: Clause) {
        struct Outermost<'a> {
            exprs: &'a mut PlHashMap<*const SQLExpr, Clause>,
            clause: Clause,
            depth: usize,
        }

        impl Visitor for Outermost<'_> {
            type Break = ();

            fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
                if self.depth == 0 {
                    self.exprs.insert(std::ptr::from_ref(expr), self.clause);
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
                clause,
                depth: 0,
            },
        );
    }

    pub(crate) fn at_factor(&mut self, factor: &TableFactor) {
        if let Some(index) = self.factors.get(&std::ptr::from_ref(factor)) {
            self.current = Clause::From(*index);
        }
    }

    pub(crate) fn at_expr(&mut self, expr: &SQLExpr) {
        if let Some(clause) = self.exprs.get(&std::ptr::from_ref(expr)) {
            self.current = *clause;
        }
    }
}
