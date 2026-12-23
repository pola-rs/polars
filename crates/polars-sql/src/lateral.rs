//! A derived table in a join that reads columns of the relations joined before it (a LATERAL
//! join, written or not) is planned once, over the distinct values of those columns:
//!
//! ```sql
//! l JOIN (SELECT p FROM r WHERE r.k = l.k) d ON c
//! -- l' JOIN (SELECT p, dom.id AS rid FROM dom CROSS JOIN r WHERE r.k = dom.v) d
//! --   ON c AND l'.lid = d.rid
//! ```
//!
//! `dom` holds each distinct value `v` of `l.k` with an `id`, and `l'` is `l` with the `id` of
//! its value as `lid`. A GROUP BY of the derived table also groups by `dom.id`. An aggregate
//! without GROUP BY gives a row for every outer row, also one without inner rows, so its
//! aggregates are computed per `dom.id` and joined onto `dom` first:
//!
//! ```sql
//! l JOIN (SELECT MAX(p) + 1 AS m FROM r WHERE r.k = l.k) d ON c
//! -- dom' = dom LEFT JOIN (SELECT MAX(p) AS a0, dom.id FROM dom CROSS JOIN r
//! --   WHERE r.k = dom.v GROUP BY dom.id) USING (id)
//! -- l' JOIN (SELECT dom'.a0 + 1 AS m, dom'.id AS rid FROM dom') d ON c AND l'.lid = d.rid
//! ```
//!
//! A count over no rows is 0, so a NULL count after that join becomes 0.
use std::ops::ControlFlow;

use polars_core::prelude::*;
use polars_defs::join::{JoinCoalesce, MaintainOrderJoin};
use polars_lazy::prelude::*;
use polars_utils::format_pl_smallstr;
use sqlparser::ast::{
    BinaryOperator as SQLBinaryOperator, Distinct, Expr as SQLExpr, FunctionArg, FunctionArgExpr,
    GroupByExpr, Ident, Join, JoinConstraint, JoinOperator, LimitClause, ObjectName, OrderBy,
    OrderByKind, Query, Select, SelectItem, SelectItemQualifiedWildcardKind, SetExpr,
    SetQuantifier, TableAlias, TableAliasColumnDef, TableFactor, TableFunctionArgs, TableWithJoins,
    Value as SQLValue, ValueWithSpan, Visitor, VisitorMut, WildcardAdditionalOptions,
};

use crate::clause_scope::{Clause, ClauseScope, Clauses};
use crate::context::{RelationName, match_qualifier, relation_name};
use crate::functions::PolarsSQLFunctions;
use crate::group_context::ValueOverNoRows;
use crate::positional_join::is_positional_join;
use crate::sql_visitors::{expr_contains_subquery, is_column_selector};
use crate::subquery::{
    NestedScopes, clause_names, column_item_name, derived_column_names, literal_count,
    literal_row_range, row_indexed_once, strip_nested, table_factors,
};
use crate::subquery_group_by::{is_aggregate_call, is_count_star};
use crate::subquery_outer_select::calls_query_function;
use crate::subquery_pull_up::{
    builtin_aggregate_call, calls_unknown_function, has_aggregate, select_values, sql_function,
};
use crate::table_functions::PolarsTableFunctions;
use crate::{SQLContext, col, dyn_visit, unique_column_name};

/// The inputs of a LATERAL join: the left input with a key column, the derived table with a
/// key column, and the join on those keys. `keys` names the key columns, which the join drops.
pub(crate) struct LateralJoin {
    pub(crate) left: LazyFrame,
    pub(crate) name: String,
    pub(crate) right: LazyFrame,
    pub(crate) join_operator: JoinOperator,
    pub(crate) keys: [PlSmallStr; 2],
}

/// A query block of the derived table: its relations, their columns, its SELECT aliases, and
/// whether it is an aggregate without GROUP BY.
struct LateralBlock {
    names: Vec<RelationName>,
    schema: Schema,
    aliases: Vec<Ident>,
    /// The names of SELECT items that ORDER BY, GROUP BY or HAVING read, and those they read
    /// as the first part of a qualified name.
    item_names: Vec<Ident>,
    item_roots: Vec<Ident>,
    /// Those of `item_names` that each clause reads as the item. It reads the others as an
    /// outer column.
    order_by_names: Vec<Ident>,
    group_by_names: Vec<Ident>,
    having_names: Vec<Ident>,
    /// The number of `names` and of `schema` columns of the first `i` FROM items, for each `i`.
    preceding: Vec<(usize, usize)>,
    empty_group: bool,
}

/// The query blocks of a query body, or `None` if one of its parts is not a query block.
fn query_blocks(body: &SetExpr) -> Option<Vec<&Select>> {
    match body {
        SetExpr::Select(select) => Some(vec![select]),
        // The domain id is the last column of each query block, so the blocks must be
        // combined by position.
        SetExpr::SetOperation {
            set_quantifier:
                SetQuantifier::ByName | SetQuantifier::AllByName | SetQuantifier::DistinctByName,
            ..
        } => None,
        SetExpr::SetOperation { left, right, .. } => {
            let mut selects = query_blocks(left)?;
            selects.extend(query_blocks(right)?);
            Some(selects)
        },
        _ => None,
    }
}

/// [`query_blocks`], mutable, also for a set operation by name.
fn query_blocks_mut(body: &mut SetExpr) -> Option<Vec<&mut Select>> {
    match body {
        SetExpr::Select(select) => Some(vec![select]),
        SetExpr::SetOperation { left, right, .. } => {
            let mut selects = query_blocks_mut(left)?;
            selects.extend(query_blocks_mut(right)?);
            Some(selects)
        },
        _ => None,
    }
}

/// The columns of the relations of the derived table, whose names bind to them first.
struct Inner<'a> {
    names: &'a [RelationName],
    /// The first `column_count` columns of `schema`.
    schema: &'a Schema,
    column_count: usize,
    aliases: &'a [Ident],
    item_names: &'a [Ident],
    item_roots: &'a [Ident],
    /// Whether every name is one of the derived table.
    only_own: bool,
}

impl<'a> Inner<'a> {
    /// The names in scope in a clause of the query block.
    fn at(block: &'a LateralBlock, scope: ClauseScope) -> Self {
        let (name_count, column_count) = block.preceding[scope.end];
        let (aliases, item_names, item_roots): (&[_], &[_], &[_]) = match scope.clause {
            Clause::From | Clause::OwnColumns | Clause::Condition => (&[], &[], &[]),
            Clause::Item => (&block.aliases, &[], &[]),
            Clause::GroupBy => (&block.aliases, &block.group_by_names, &block.item_roots),
            Clause::Having => (&block.aliases, &block.having_names, &block.item_roots),
            Clause::ReadsItems => (&block.aliases, &block.order_by_names, &block.item_roots),
        };
        Self {
            names: &block.names[..name_count],
            schema: &block.schema,
            column_count,
            aliases,
            item_names,
            item_roots,
            only_own: scope.clause == Clause::OwnColumns,
        }
    }

    fn has_column(&self, name: &str) -> bool {
        self.schema
            .index_of(name)
            .is_some_and(|index| index < self.column_count)
    }

    fn is_item(&self, name: &str) -> bool {
        self.item_names.iter().any(|item| item.value == name)
    }

    fn is_item_root(&self, name: &str) -> bool {
        self.item_roots.iter().any(|item| item.value == name)
    }

    fn binds(&self, expr: &SQLExpr) -> bool {
        match expr {
            _ if self.only_own => true,
            SQLExpr::Identifier(ident) => {
                self.has_column(&ident.value)
                    || self.aliases.iter().any(|a| a.value == ident.value)
                    || self.is_item(&ident.value)
            },
            SQLExpr::CompoundIdentifier(parts) => {
                match_qualifier(parts, self.names.iter()).is_some()
                    || self.has_column(&parts[0].value)
                    || self.is_item_root(&parts[0].value)
            },
            _ => false,
        }
    }
}

/// The names in scope where a visitor is in a query block of the derived table. A nested
/// query reads an outer column by a name that reads nothing of the nested queries around it,
/// nor of the derived table.
struct LateralScope<'a> {
    block: &'a LateralBlock,
    clauses: Clauses,
    nested: NestedScopes<'a>,
}

impl<'a> LateralScope<'a> {
    fn new(
        ctx: &'a SQLContext,
        block: &'a LateralBlock,
        clauses: Clauses,
        unscoped: usize,
        alias: &'a Ident,
    ) -> Self {
        Self {
            block,
            clauses,
            nested: NestedScopes::in_lateral(ctx, unscoped, alias),
        }
    }

    fn at_factor(&mut self, factor: &TableFactor) {
        self.clauses.at_factor(factor);
        self.nested.at_factor(factor);
    }

    fn at_expr(&mut self, expr: &SQLExpr) {
        self.clauses.at_expr(expr);
        self.nested.at_expr(expr);
    }

    /// The names of the derived table in scope here.
    fn inner(&self) -> Inner<'a> {
        Inner::at(self.block, self.clauses.current)
    }

    /// Whether `expr` is a column name that reads the outer row here.
    fn reads_outer(&mut self, expr: &SQLExpr) -> bool {
        if self.inner().binds(expr) {
            return false;
        }
        match expr {
            SQLExpr::Identifier(ident) => self.nested.is_outside_name(&ident.value),
            SQLExpr::CompoundIdentifier(parts) => self.nested.is_outside(parts),
            _ => false,
        }
    }
}

/// The columns the derived table reads outside its own relations, or `Break` if it reads the
/// query in a way the rewrite can't keep: a window or ranking function, a column selector, or
/// an aggregate of outer columns only, which aggregates the outer query. The `UNNEST` call
/// `unnest` is kept.
struct OuterColumns<'a> {
    ctx: &'a SQLContext,
    outer_schema: &'a Schema,
    unnest: Option<&'a SQLExpr>,
    scope: LateralScope<'a>,
    found: Vec<SQLExpr>,
}

/// The names that ORDER BY, GROUP BY or HAVING of the derived table read as outer columns,
/// those of them they read as the first part of a qualified name, and the SELECT items that
/// are one of those outer columns. These clauses read a SELECT item of the name first, so no
/// other item may have the name.
#[derive(Default)]
struct ItemNames {
    names: Vec<PlSmallStr>,
    roots: Vec<PlSmallStr>,
    outer_items: Vec<usize>,
}

/// The names of the SELECT items that ORDER BY, GROUP BY or HAVING of a query block read, and
/// those they read as the first part of a qualified name.
#[derive(Clone, Default)]
struct ItemsNamed {
    names: Vec<Ident>,
    roots: Vec<Ident>,
    /// The names of the items that are a column or field of the query block, the only ones
    /// that HAVING reads.
    columns: Vec<Ident>,
}

impl ItemNames {
    /// The names for which `is_item` holds.
    fn named(&self, is_item: impl Fn(&str) -> bool) -> ItemsNamed {
        let idents = |names: &[PlSmallStr]| {
            names
                .iter()
                .filter(|name| is_item(name))
                .map(|name| Ident::new(name.as_str()))
                .collect()
        };
        ItemsNamed {
            names: idents(&self.names),
            roots: idents(&self.roots),
            columns: Vec::new(),
        }
    }
}

impl Visitor for OuterColumns<'_> {
    type Break = ();

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
        self.scope.at_factor(factor);
        ControlFlow::Continue(())
    }

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        self.scope.nested.enter(query);
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
        self.scope.nested.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
        self.scope.at_expr(expr);
        let inner = self.scope.inner();
        if self.scope.nested.is_nested() {
            if !self.found.contains(expr) && self.scope.reads_outer(expr) {
                self.found.push(expr.clone());
            }
            return ControlFlow::Continue(());
        }
        match expr {
            _ if self.unnest == Some(expr) => {},
            SQLExpr::Function(function)
                if function.over.is_some() || calls_query_function(self.ctx, expr) =>
            {
                return ControlFlow::Break(());
            },
            // The columns a nested query reads may be its own.
            _ if is_aggregate_call(self.ctx, expr) && expr_contains_subquery(expr) => {
                return ControlFlow::Break(());
            },
            _ if is_aggregate_call(self.ctx, expr) => {
                let (mut reads_inner, mut reads_outer) = (false, false);
                let _ = dyn_visit::visit_expressions(expr, |e| {
                    if matches!(e, SQLExpr::Identifier(_) | SQLExpr::CompoundIdentifier(_)) {
                        if inner.binds(e) {
                            reads_inner = true;
                        } else {
                            reads_outer = true;
                        }
                    }
                    ControlFlow::<()>::Continue(())
                });
                if reads_outer && !reads_inner {
                    return ControlFlow::Break(());
                }
            },
            SQLExpr::Identifier(_) | SQLExpr::CompoundIdentifier(_)
                if !inner.binds(expr) && !self.found.contains(expr) =>
            {
                self.found.push(expr.clone());
            },
            _ if is_column_selector(expr) && !is_count_star(expr) => return ControlFlow::Break(()),
            _ => {},
        }
        ControlFlow::Continue(())
    }
}

impl OuterColumns<'_> {
    /// The names that `order_by`, or GROUP BY or HAVING of `select`, read as outer columns, and
    /// the SELECT items that are one of those outer columns.
    fn item_names(&mut self, order_by: Option<&OrderBy>, select: &Select) -> ItemNames {
        let mut item_names = ItemNames::default();
        let inner = Inner::at(
            self.scope.block,
            ClauseScope {
                clause: Clause::ReadsItems,
                start: 0,
                end: self.scope.block.preceding.len() - 1,
            },
        );
        for clause in clause_names(order_by, select) {
            let name = clause.name;
            // The first part of a qualified name reads an outer relation before an alias.
            let is_bound = if clause.qualified {
                self.scope.nested.is_outer_relation(&name)
            } else {
                inner.aliases.iter().any(|alias| alias.value == *name)
            };
            if is_bound
                || !self.outer_schema.contains(&name)
                || inner.has_column(&name)
                || self.scope.block.item_names.iter().any(|n| n.value == *name)
                || inner.is_item_root(&name)
            {
                continue;
            }
            if clause.qualified && !item_names.roots.contains(&name) {
                item_names.roots.push(name.clone());
            }
            if !item_names.names.contains(&name) {
                item_names.names.push(name);
            }
        }
        for (i, item) in select.projection.iter().enumerate() {
            if item_names
                .names
                .iter()
                .any(|name| self.is_outer_column(item, name))
            {
                item_names.outer_items.push(i);
            }
        }
        item_names
    }

    /// Whether `item` is the outer column `name` itself.
    fn is_outer_column(&mut self, item: &SelectItem, name: &str) -> bool {
        let SelectItem::UnnamedExpr(expr) = item else {
            return false;
        };
        match strip_nested(expr) {
            expr @ SQLExpr::Identifier(ident) => {
                ident.value == name && self.scope.reads_outer(expr)
            },
            expr @ SQLExpr::CompoundIdentifier(parts) => {
                matches!(parts.as_slice(), [qualifier, column]
                    if column.value == name
                        && (self.scope.nested.is_outer_relation(&qualifier.value)
                            || !self.outer_schema.contains(&qualifier.value)))
                    && self.scope.reads_outer(expr)
            },
            _ => false,
        }
    }
}

/// An outer column the derived table reads, and the domain column that replaces it. A
/// SELECT item reads `field` instead, a field named after the outer column, so that the
/// planner names the item as it would with the outer column.
struct DomainColumn {
    outer: SQLExpr,
    column: SQLExpr,
    field: SQLExpr,
}

/// Replaces the outer columns of the derived table by the columns of the domain table, as
/// [`OuterColumns`] found them.
struct ReadDomain<'a> {
    columns: &'a [DomainColumn],
    scope: LateralScope<'a>,
}

impl VisitorMut for ReadDomain<'_> {
    type Break = ();

    fn pre_visit_table_factor(&mut self, factor: &mut TableFactor) -> ControlFlow<()> {
        self.scope.at_factor(factor);
        ControlFlow::Continue(())
    }

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.scope.nested.enter(query);
        for select in query_blocks_mut(&mut query.body).into_iter().flatten() {
            self.read_fields(select);
        }
        if let Some(OrderBy {
            kind: OrderByKind::Expressions(order_exprs),
            ..
        }) = &mut query.order_by
        {
            let mut fields = ItemFields {
                domain: self,
                depth: 0,
            };
            for order_expr in order_exprs {
                let _ = dyn_visit::visit_mut(&mut order_expr.expr, &mut fields);
            }
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.scope.nested.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        self.scope.at_expr(expr);
        if let Some(column) = self.replacement(expr) {
            *expr = column.column.clone();
        }
        ControlFlow::Continue(())
    }
}

/// Replaces the outer columns a SELECT item reads, outside its nested queries, by the
/// fields of the domain table.
struct ItemFields<'r, 'a> {
    domain: &'r mut ReadDomain<'a>,
    depth: usize,
}

impl VisitorMut for ItemFields<'_, '_> {
    type Break = ();

    fn pre_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        self.domain.scope.at_expr(expr);
        if self.depth == 0
            && let Some(column) = self.domain.replacement(expr)
        {
            *expr = column.field.clone();
        }
        ControlFlow::Continue(())
    }
}

impl<'a> ReadDomain<'a> {
    /// Replaces the outer columns that the SELECT items, GROUP BY and HAVING of `select` read
    /// outside their nested queries by fields. ORDER BY reads them too.
    fn read_fields(&mut self, select: &mut Select) {
        let mut fields = ItemFields {
            domain: self,
            depth: 0,
        };
        // GROUP BY and HAVING read the same fields as the SELECT items, so that they repeat
        // them.
        for item in &mut select.projection {
            if let SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } = item {
                let _ = dyn_visit::visit_mut(expr, &mut fields);
            }
        }
        if let GroupByExpr::Expressions(keys, _) = &mut select.group_by {
            let _ = dyn_visit::visit_mut(keys, &mut fields);
        }
        let _ = dyn_visit::visit_mut(&mut select.having, &mut fields);
    }

    /// The domain column that replaces `expr` here, if it reads an outer column.
    fn replacement(&mut self, expr: &SQLExpr) -> Option<&'a DomainColumn> {
        let column = self.columns.iter().find(|column| column.outer == *expr)?;
        self.scope.reads_outer(expr).then_some(column)
    }
}

/// Whether `query` reads a name of `named` outside ORDER BY, and GROUP BY, HAVING and
/// DISTINCT ON of its query blocks.
fn reads_outside_clauses(query: &Query, named: &[ItemsNamed]) -> bool {
    let mut query = query.clone();
    query.order_by = None;
    for select in query_blocks_mut(&mut query.body).into_iter().flatten() {
        if let GroupByExpr::Expressions(keys, _) = &mut select.group_by {
            keys.clear();
        }
        select.having = None;
        if matches!(select.distinct, Some(Distinct::On(_))) {
            select.distinct = None;
        }
    }
    let has = |names: fn(&ItemsNamed) -> &[Ident], name: &Ident| {
        named
            .iter()
            .any(|named| names(named).iter().any(|n| n.value == name.value))
    };
    dyn_visit::visit_expressions(&query, |e| match e {
        SQLExpr::Identifier(ident) if has(|named| &named.names, ident) => ControlFlow::Break(()),
        SQLExpr::CompoundIdentifier(parts) if has(|named| &named.roots, &parts[0]) => {
            ControlFlow::Break(())
        },
        _ => ControlFlow::Continue(()),
    })
    .is_break()
}

/// The clauses of `select`, a query block of the derived table with the ORDER BY `order_by`.
/// The FROM items in a nested join also read that join.
fn block_clauses(select: &Select, order_by: Option<&OrderBy>) -> Clauses {
    let factors: Vec<&TableFactor> = select
        .from
        .iter()
        .flat_map(|tbl| {
            std::iter::once(&tbl.relation).chain(tbl.joins.iter().map(|join| &join.relation))
        })
        .collect();
    let count = factors.len();
    let mut indexed = Vec::with_capacity(count);
    for (index, factor) in factors.into_iter().enumerate() {
        indexed.push((index, factor));
        let mut nested = Vec::new();
        if let TableFactor::NestedJoin {
            table_with_joins, ..
        } = factor
        {
            table_factors(table_with_joins, &mut nested);
        }
        indexed.extend(nested.into_iter().map(|factor| (index + 1, factor)));
    }
    let mut clauses = Clauses::new(count);
    clauses.add_select(select, 0, count, indexed);
    if let Some(order_by) = order_by {
        clauses.add_order_by(order_by, false);
    }
    clauses
}

/// Replaces each aggregate by a column of the domain table, and collects the aggregates,
/// named after those columns. A name in `aliases` is replaced by the SELECT item it names.
struct AggregateColumns<'a> {
    ctx: &'a SQLContext,
    domain_name: &'a Ident,
    prefix: &'a str,
    aggregates: Vec<SelectItem>,
    aliases: Vec<(String, SQLExpr)>,
    query_depth: usize,
}

impl VisitorMut for AggregateColumns<'_> {
    type Break = ();

    fn pre_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.query_depth -= 1;
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if self.query_depth > 0 {
            return ControlFlow::Continue(());
        }
        if let SQLExpr::Identifier(ident) = expr
            && let Some((_, item)) = self.aliases.iter().find(|(name, _)| *name == ident.value)
        {
            *expr = SQLExpr::Nested(Box::new(item.clone()));
        } else if is_aggregate_call(self.ctx, expr) {
            let name = Ident::new(format!("{}_A{}", self.prefix, self.aggregates.len()));
            let column = SQLExpr::CompoundIdentifier(vec![self.domain_name.clone(), name.clone()]);
            self.aggregates.push(SelectItem::ExprWithAlias {
                expr: std::mem::replace(expr, column),
                alias: name,
            });
        }
        ControlFlow::Continue(())
    }
}

/// Whether an aggregate is 0 over no rows rather than NULL.
fn zero_over_no_rows(ctx: &SQLContext, aggregate: &SQLExpr) -> bool {
    let SQLExpr::Function(function) = aggregate else {
        return false;
    };
    PolarsSQLFunctions::try_from_sql(function, ctx)
        .is_ok_and(|f| f.value_over_no_rows() == Some(ValueOverNoRows::Zero))
}

/// Puts the domain table in front of the first FROM item.
fn read_domain(from: &mut Vec<TableWithJoins>, domain_name: &Ident) {
    match from.first_mut() {
        None => from.push(TableWithJoins {
            relation: table(domain_name),
            joins: vec![],
        }),
        Some(first) => {
            let relation = std::mem::replace(&mut first.relation, table(domain_name));
            first.joins.insert(
                0,
                Join {
                    relation,
                    global: false,
                    join_operator: JoinOperator::CrossJoin(JoinConstraint::None),
                },
            );
        },
    }
}

fn table(name: &Ident) -> TableFactor {
    TableFactor::Table {
        name: ObjectName::from(vec![name.clone()]),
        alias: None,
        args: None,
        with_hints: vec![],
        version: None,
        with_ordinality: false,
        partitions: vec![],
        json_path: None,
        sample: None,
        index_hints: vec![],
    }
}

/// Writes the `*` of `select` as the qualified wildcards of its FROM items, which select the
/// same columns. Leaves it if a FROM item has no name or a join merges or hides columns.
fn qualify_wildcard(select: &mut Select) {
    let is_wildcard = |item: &SelectItem| matches!(item, SelectItem::Wildcard(options) if *options == WildcardAdditionalOptions::default());
    let Some(index) = select.projection.iter().position(is_wildcard) else {
        return;
    };
    let mut items = Vec::new();
    for tbl in &select.from {
        let joins = tbl
            .joins
            .iter()
            .map(|join| (&join.relation, Some(&join.join_operator)));
        for (factor, join_operator) in std::iter::once((&tbl.relation, None)).chain(joins) {
            match join_operator {
                None => {},
                Some(
                    JoinOperator::Join(constraint)
                    | JoinOperator::Inner(constraint)
                    | JoinOperator::Left(constraint)
                    | JoinOperator::LeftOuter(constraint)
                    | JoinOperator::CrossJoin(constraint),
                ) if matches!(constraint, JoinConstraint::On(_) | JoinConstraint::None) => {},
                Some(_) => return,
            }
            let name = match factor {
                TableFactor::Table {
                    alias: Some(alias), ..
                }
                | TableFactor::Derived {
                    alias: Some(alias), ..
                } => ObjectName::from(vec![alias.name.clone()]),
                TableFactor::Table {
                    name, alias: None, ..
                } => name.clone(),
                _ => return,
            };
            items.push(SelectItem::QualifiedWildcard(
                SelectItemQualifiedWildcardKind::ObjectName(name),
                WildcardAdditionalOptions::default(),
            ));
        }
    }
    select.projection.splice(index..=index, items);
}

/// Whether a derived table among the FROM items of `select`, not a LATERAL one, reads a name
/// that none of its own relations or SELECT items has.
fn reads_outside_in_from(ctx: &SQLContext, select: &Select) -> bool {
    struct ReadsOutside<'a> {
        nested: NestedScopes<'a>,
    }

    impl Visitor for ReadsOutside<'_> {
        type Break = ();

        fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
            self.nested.enter(query);
            ControlFlow::Continue(())
        }

        fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
            self.nested.leave();
            ControlFlow::Continue(())
        }

        fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
            self.nested.at_factor(factor);
            ControlFlow::Continue(())
        }

        fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
            self.nested.at_expr(expr);
            let outside = match expr {
                SQLExpr::Identifier(ident) => self.nested.is_outside_name(&ident.value),
                SQLExpr::CompoundIdentifier(parts) => self.nested.is_outside(parts),
                _ => false,
            };
            if outside {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }
    }

    select
        .from
        .iter()
        .flat_map(|tbl| std::iter::once(&tbl.relation).chain(tbl.joins.iter().map(|j| &j.relation)))
        .any(|factor| match factor {
            TableFactor::Derived {
                lateral: false,
                subquery,
                ..
            } => {
                let mut reads = ReadsOutside {
                    nested: NestedScopes::new(ctx, 0),
                };
                dyn_visit::visit(subquery.as_ref(), &mut reads).is_break()
            },
            _ => false,
        })
}

/// A call of `generate_series` or `range` in FROM, which may read the relations before it.
pub(crate) struct SeriesCall<'a> {
    function_name: String,
    /// The name as written, which names the relation without an alias.
    spelled: &'a Ident,
    args: &'a [FunctionArg],
    alias: Option<&'a TableAlias>,
}

/// `relation` as a call of `generate_series` or `range` with positional arguments that hold
/// no subquery, or `None`.
pub(crate) fn series_call(relation: &TableFactor) -> Option<SeriesCall<'_>> {
    let (name, args, alias) = match relation {
        TableFactor::Table {
            name,
            alias,
            args:
                Some(TableFunctionArgs {
                    args,
                    settings: None,
                }),
            with_hints,
            version: None,
            with_ordinality: false,
            partitions,
            json_path: None,
            sample: None,
            index_hints,
        } if with_hints.is_empty() && partitions.is_empty() && index_hints.is_empty() => {
            (name, args, alias)
        },
        TableFactor::Function {
            name,
            args,
            with_ordinality: false,
            alias,
            ..
        } => (name, args, alias),
        _ => return None,
    };
    let [function_name] = name.0.as_slice() else {
        return None;
    };
    let spelled = function_name.as_ident()?;
    let function_name = spelled.value.to_lowercase();
    let is_series = matches!(
        function_name.parse::<PolarsTableFunctions>(),
        Ok(PolarsTableFunctions::GenerateSeries | PolarsTableFunctions::Range)
    );
    let plain_args = args.iter().all(|arg| {
        matches!(arg, FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) if !expr_contains_subquery(e))
    });
    let plain_alias = alias.as_ref().is_none_or(|alias| {
        alias.columns.len() <= 1 && alias.columns.iter().all(|c| c.data_type.is_none())
    });
    (is_series && plain_args && plain_alias).then(|| SeriesCall {
        function_name,
        spelled,
        args,
        alias: alias.as_ref(),
    })
}

impl SeriesCall<'_> {
    /// The call as the derived table `(SELECT UNNEST(f(args)) AS c) AS name(column)`, and its
    /// `UNNEST` call. Without a name, both are named after the function, as when the arguments
    /// are constant.
    fn derived_table(&self) -> Option<(TableFactor, SQLExpr)> {
        let series = SQLExpr::Function(sql_function(&self.function_name, self.args.to_vec()));
        let unnest = SQLExpr::Function(sql_function(
            "UNNEST",
            vec![FunctionArg::Unnamed(FunctionArgExpr::Expr(series))],
        ));
        // The item is renamed by the alias, so that its name doesn't hide an argument.
        let query = select_values([(unnest.clone(), "__POLARS_SERIES")]).ok()?;
        let (name, column) = match self.alias {
            None => (self.spelled.clone(), None),
            Some(alias) => (alias.name.clone(), alias.columns.first().cloned()),
        };
        let column = column.unwrap_or_else(|| TableAliasColumnDef {
            name: Ident::new(&self.function_name),
            data_type: None,
        });
        let table = TableFactor::Derived {
            lateral: true,
            subquery: Box::new(query),
            alias: Some(TableAlias {
                explicit: true,
                name,
                columns: vec![column],
                at: None,
            }),
            sample: None,
        };
        Some((table, unnest))
    }
}

/// The operator of a join on `constraint`, of the same kind as `op`, or `None` for a kind
/// the rewrite doesn't support. A cross join becomes an inner join.
fn with_constraint(op: &JoinOperator, constraint: JoinConstraint) -> Option<JoinOperator> {
    Some(match op {
        JoinOperator::Join(_) => JoinOperator::Join(constraint),
        JoinOperator::Inner(_) | JoinOperator::CrossJoin(JoinConstraint::None) => {
            JoinOperator::Inner(constraint)
        },
        JoinOperator::Left(_) => JoinOperator::Left(constraint),
        JoinOperator::LeftOuter(_) => JoinOperator::LeftOuter(constraint),
        _ => return None,
    })
}

impl SQLContext {
    /// Computes the aggregates of `query`, an aggregate query without GROUP BY, for each row
    /// of the domain table as columns of it, and rewrites `query` to read those columns. A row
    /// without inner rows gets each aggregate's value over no rows. Returns the domain table
    /// with the columns, or `None` if the query has an ORDER BY or an unnamed aggregate item.
    fn aggregate_per_domain_row(
        &mut self,
        query: &mut Query,
        domain: LazyFrame,
        domain_name: &Ident,
        id: &PlSmallStr,
        prefix: &str,
        inner_schema: &Schema,
    ) -> Option<LazyFrame> {
        if query.order_by.is_some() {
            return None;
        }
        let SetExpr::Select(select) = query.body.as_mut() else {
            unreachable!()
        };
        let mut columns = AggregateColumns {
            ctx: self,
            domain_name,
            prefix,
            aggregates: Vec::new(),
            aliases: Vec::new(),
            query_depth: 0,
        };
        for item in &mut select.projection {
            match item {
                SelectItem::UnnamedExpr(expr) if has_aggregate(self, expr) => return None,
                SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => {
                    let _ = dyn_visit::visit_mut(expr, &mut columns);
                },
                _ => {},
            }
        }
        // HAVING may name a SELECT item, if no input column has that name.
        columns.aliases = select
            .projection
            .iter()
            .filter_map(|item| match item {
                SelectItem::ExprWithAlias { expr, alias }
                    if !inner_schema.contains(&alias.value) =>
                {
                    Some((alias.value.clone(), expr.clone()))
                },
                _ => None,
            })
            .collect();
        let mut having = select.having.take();
        let _ = dyn_visit::visit_mut(&mut having, &mut columns);
        let aggregates = columns.aggregates;
        let fills: Vec<Expr> = aggregates
            .iter()
            .filter_map(|item| match item {
                SelectItem::ExprWithAlias { expr, alias } if zero_over_no_rows(self, expr) => {
                    Some(col(alias.value.as_str()).fill_null(lit(0)))
                },
                _ => None,
            })
            .collect();

        let id_column =
            SQLExpr::CompoundIdentifier(vec![domain_name.clone(), Ident::new(id.as_str())]);
        let mut grouped = query.clone();
        let SetExpr::Select(grouped_select) = grouped.body.as_mut() else {
            unreachable!()
        };
        grouped_select.distinct = None;
        grouped_select.projection = aggregates;
        grouped_select
            .projection
            .push(SelectItem::UnnamedExpr(id_column.clone()));
        grouped_select.group_by = GroupByExpr::Expressions(vec![id_column], vec![]);
        read_domain(&mut grouped_select.from, domain_name);
        let grouped = self
            .execute_isolated(|ctx| {
                ctx.table_map
                    .write()
                    .unwrap()
                    .insert(domain_name.value.clone(), domain.clone());
                ctx.execute_query(&grouped)
            })
            .ok()?;

        let SetExpr::Select(select) = query.body.as_mut() else {
            unreachable!()
        };
        select.from.clear();
        select.selection = having;
        domain
            .join_builder()
            .with(grouped)
            .left_on([col(id.clone())])
            .right_on([col(id.clone())])
            .how(JoinType::Left)
            .coalesce(JoinCoalesce::CoalesceColumns)
            .finish()
            .ok()
            .map(|lf| lf.with_columns(fills))
    }

    /// `subquery`, a scalar subquery of the query over `lf` that has at most one row, joined
    /// to `lf` as a LEFT JOIN LATERAL, and the column of its value. Only for a subquery with
    /// a derived table that reads this query, which the other lowerings of a scalar subquery
    /// don't read; `None` for any other.
    pub(crate) fn scalar_lateral_join(
        &mut self,
        lf: &LazyFrame,
        subquery: &Query,
    ) -> Option<(LazyFrame, PlSmallStr)> {
        let SetExpr::Select(select) = subquery.body.as_ref() else {
            return None;
        };
        let aggregate = matches!(&select.group_by, GroupByExpr::Expressions(keys, _) if keys.is_empty())
            && builtin_aggregate_call(self, &select.projection).is_some();
        let one_row =
            aggregate || matches!(literal_row_range(subquery)?, Some((_, count)) if count <= 1);
        if !one_row || select.projection.len() != 1 || !reads_outside_in_from(self, select) {
            return None;
        }
        let name = format_pl_smallstr!("__POLARS_SCALAR_{}", unique_column_name());
        // An aggregate per outer row needs a name. Other items keep theirs, which ORDER BY
        // may read.
        let mut subquery = subquery.clone();
        let SetExpr::Select(select) = subquery.body.as_mut() else {
            unreachable!()
        };
        if aggregate && let SelectItem::UnnamedExpr(expr) = &select.projection[0] {
            select.projection[0] = SelectItem::ExprWithAlias {
                expr: expr.clone(),
                alias: Ident::new(name.as_str()),
            };
        }
        let relation = TableFactor::Derived {
            lateral: true,
            subquery: Box::new(subquery),
            alias: Some(TableAlias {
                explicit: true,
                name: Ident::new(name.as_str()),
                columns: vec![TableAliasColumnDef {
                    name: Ident::new(name.as_str()),
                    data_type: None,
                }],
                at: None,
            }),
            sample: None,
        };
        let join_operator =
            JoinOperator::Left(JoinConstraint::On(SQLExpr::value(SQLValue::Boolean(true))));
        let from_item_frames = self.from_item_frames.clone();
        let lateral = self.lateral_join(&relation, &join_operator, lf);
        self.from_item_frames = from_item_frames;
        let LateralJoin {
            left,
            right,
            keys: [left_key, right_key],
            ..
        } = lateral?;
        let joined = left
            .join_builder()
            .with(right)
            .left_on([col(left_key.clone())])
            .right_on([col(right_key.clone())])
            .how(JoinType::Left)
            .coalesce(JoinCoalesce::KeepColumns)
            .maintain_order(MaintainOrderJoin::Left)
            .finish()
            .ok()?
            .drop(Selector::ByName {
                names: [left_key, right_key].into(),
                strict: true,
            });
        Some((joined, name))
    }

    /// The relations of `select`, a query block of a derived table read by a LATERAL join of
    /// `lf`, or `None` if it has a shape the rewrite doesn't support. `order_by` is the ORDER
    /// BY of the derived table if `select` is its only query block.
    fn lateral_block(
        &mut self,
        select: &Select,
        order_by: Option<&OrderBy>,
        lf: &LazyFrame,
    ) -> Option<LateralBlock> {
        let GroupByExpr::Expressions(group_by, modifiers) = &select.group_by else {
            return None;
        };
        let empty_group = group_by.is_empty()
            && (select.having.is_some()
                || has_aggregate(self, &select.projection)
                || order_by.is_some_and(|order_by| has_aggregate(self, order_by)));
        // Only known aggregates are computed per outer row.
        if empty_group
            && (calls_unknown_function(self, &select.projection)
                || calls_unknown_function(self, &select.having)
                || order_by.is_some_and(|order_by| calls_unknown_function(self, order_by)))
        {
            return None;
        }
        if !modifiers.is_empty()
            || group_by.iter().any(|key| {
                matches!(
                    strip_nested(key),
                    SQLExpr::Rollup(_) | SQLExpr::Cube(_) | SQLExpr::GroupingSets(_)
                ) || matches!(key, SQLExpr::Tuple(keys) if keys.is_empty())
            })
            || matches!(select.distinct, Some(Distinct::On(_)))
            || select.top.is_some()
            || select.qualify.is_some()
            || !select.named_window.is_empty()
            || !select.lateral_views.is_empty()
            || select.value_table_mode.is_some()
            || select.select_modifiers.is_some()
        {
            return None;
        }
        // The domain table joins before the first FROM item, so a RIGHT or FULL join would
        // add rows without an outer value, and a positional join would pair the rows of the
        // domain.
        if select.from.first().is_some_and(|tbl| {
            tbl.joins.iter().any(|join| {
                is_positional_join(&join.join_operator)
                    || matches!(
                        join.join_operator,
                        JoinOperator::Right(_)
                            | JoinOperator::RightOuter(_)
                            | JoinOperator::FullOuter(_)
                            | JoinOperator::RightSemi(_)
                            | JoinOperator::RightAnti(_)
                    )
            })
        }) {
            return None;
        }
        // An ordinal past the SELECT items would read the added id column.
        let order_by_items = match order_by {
            Some(OrderBy {
                kind: OrderByKind::Expressions(items),
                ..
            }) => items.iter().map(|item| &item.expr).collect(),
            Some(_) => return None,
            None => vec![],
        };
        let has_qualified_wildcard = select
            .projection
            .iter()
            .any(|item| matches!(item, SelectItem::QualifiedWildcard(..)));
        let invalid_ordinal = |e: &SQLExpr| match e {
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::Number(n, _),
                ..
            }) => {
                has_qualified_wildcard
                    || n.parse::<usize>()
                        .map_or(true, |n| n > select.projection.len())
            },
            _ => false,
        };
        if group_by.iter().chain(order_by_items).any(invalid_ordinal) {
            return None;
        }

        // The columns of the derived table's own relations.
        let factors: Vec<&TableFactor> = select
            .from
            .iter()
            .flat_map(|tbl| {
                std::iter::once(&tbl.relation).chain(tbl.joins.iter().map(|j| &j.relation))
            })
            .collect();
        // The join of each FROM item, if it joins one before it.
        let joins: Vec<Option<&JoinOperator>> = select
            .from
            .iter()
            .flat_map(|tbl| {
                std::iter::once(None).chain(tbl.joins.iter().map(|j| Some(&j.join_operator)))
            })
            .collect();
        let names: Vec<RelationName> = factors
            .iter()
            .filter_map(|factor| {
                Some(relation_name(factor)?.spelled(factor, self.catalog_spellings()))
            })
            .collect();
        let mut schema = Schema::default();
        let mut preceding = Vec::with_capacity(factors.len() + 1);
        let mut name_count = 0;
        let mut ctx = self.isolated();
        for (factor, join) in factors.iter().zip(joins) {
            preceding.push((name_count, schema.len()));
            let mut table_name = relation_name(factor).map(|name| name.key());
            name_count += usize::from(table_name.is_some());
            let factor_schema = match ctx.get_table(factor) {
                Ok((name, mut frame)) => {
                    table_name = Some(name);
                    ctx.get_frame_schema(&mut frame).ok()?
                },
                // A derived table that reads a query further out, whose columns are named by
                // its SELECT items. Only their names are read.
                Err(_) if let Some(names) = derived_column_names(self, factor) => Arc::new(
                    Schema::from_iter_check_duplicates(
                        names
                            .into_iter()
                            .map(|name| Field::new(name, DataType::Unknown(Default::default()))),
                    )
                    .ok()?,
                ),
                // A derived table that reads the relations of `lf` is a LATERAL join itself.
                Err(_) => {
                    let from_item_frames = self.from_item_frames.clone();
                    let nested = self.lateral_join(
                        factor,
                        &JoinOperator::CrossJoin(JoinConstraint::None),
                        lf,
                    );
                    self.from_item_frames = from_item_frames;
                    let mut nested = nested?;
                    let [_, right_key] = &nested.keys;
                    let mut nested_schema =
                        (*self.get_frame_schema(&mut nested.right).ok()?).clone();
                    nested_schema.shift_remove(right_key);
                    Arc::new(nested_schema)
                },
            };
            // A join renames the right columns the left has, other than those a NATURAL join
            // merges. A semi or anti join adds no columns.
            let renames = !matches!(
                join,
                Some(
                    JoinOperator::Semi(_)
                        | JoinOperator::LeftSemi(_)
                        | JoinOperator::RightSemi(_)
                        | JoinOperator::Anti(_)
                        | JoinOperator::LeftAnti(_)
                        | JoinOperator::RightAnti(_)
                        | JoinOperator::Join(JoinConstraint::Natural)
                        | JoinOperator::Inner(JoinConstraint::Natural)
                        | JoinOperator::Left(JoinConstraint::Natural)
                        | JoinOperator::LeftOuter(JoinConstraint::Natural)
                        | JoinOperator::Right(JoinConstraint::Natural)
                        | JoinOperator::RightOuter(JoinConstraint::Natural)
                        | JoinOperator::FullOuter(JoinConstraint::Natural)
                )
            );
            for (name, dtype) in factor_schema.iter() {
                if renames
                    && schema.contains(name)
                    && let Some(table_name) = &table_name
                {
                    schema.with_column(format_pl_smallstr!("{name}:{table_name}"), dtype.clone());
                }
            }
            schema.merge((*factor_schema).clone());
        }
        preceding.push((name_count, schema.len()));
        let aliases: Vec<Ident> = select
            .projection
            .iter()
            .filter_map(|item| match item {
                SelectItem::ExprWithAlias { alias, .. } => Some(alias.clone()),
                _ => None,
            })
            .collect();
        // A wildcard would also select the columns of the domain table, and one that renames
        // or replaces columns names columns that are not inner.
        for item in &select.projection {
            match item {
                SelectItem::Wildcard(_) => return None,
                SelectItem::QualifiedWildcard(_, options)
                    if options.opt_rename.is_some() || options.opt_replace.is_some() =>
                {
                    return None;
                },
                SelectItem::QualifiedWildcard(
                    SelectItemQualifiedWildcardKind::ObjectName(name),
                    _,
                ) => {
                    let parts: Vec<Ident> = name
                        .0
                        .iter()
                        .filter_map(|p| p.as_ident().cloned())
                        .collect();
                    if !names.iter().any(|n| n.named_by(&parts, false)) {
                        return None;
                    }
                },
                SelectItem::QualifiedWildcard(..) => return None,
                _ => {},
            }
        }
        Some(LateralBlock {
            names,
            schema,
            aliases,
            item_names: Vec::new(),
            item_roots: Vec::new(),
            order_by_names: Vec::new(),
            group_by_names: Vec::new(),
            having_names: Vec::new(),
            preceding,
            empty_group,
        })
    }

    /// The names of `item_names` that a SELECT item of `select`, a query block of `query`,
    /// has, as the planner names it. The items that are one of those outer columns don't
    /// count. The query reads the domain table `domain`.
    fn items_named(
        &self,
        query: &Query,
        select: &Select,
        item_names: &ItemNames,
        domain_name: &Ident,
        domain: &LazyFrame,
    ) -> PolarsResult<ItemsNamed> {
        if item_names.names.is_empty() {
            return Ok(ItemsNamed::default());
        }
        let mut select = select.clone();
        for &i in &item_names.outer_items {
            if let SelectItem::UnnamedExpr(expr) = &select.projection[i] {
                select.projection[i] = SelectItem::ExprWithAlias {
                    expr: expr.clone(),
                    alias: Ident::new(format!("__POLARS_OUTER_ITEM_{i}")),
                };
            }
        }
        let reads_domain = |expr: &SQLExpr| {
            dyn_visit::visit_expressions(expr, |e| match e {
                SQLExpr::CompoundIdentifier(parts) if parts[0] == *domain_name => {
                    ControlFlow::Break(())
                },
                _ => ControlFlow::Continue(()),
            })
            .is_break()
        };
        let columns: Vec<Ident> = select
            .projection
            .iter()
            .filter_map(|item| match item {
                SelectItem::UnnamedExpr(expr) if !reads_domain(expr) => {
                    column_item_name(expr).cloned()
                },
                _ => None,
            })
            .collect();
        let mut probe = query.clone();
        probe.order_by = None;
        *probe.body = SetExpr::Select(Box::new(select));
        let mut ctx = self.isolated();
        ctx.table_map
            .write()
            .unwrap()
            .insert(domain_name.value.clone(), domain.clone());
        let mut lf = ctx.execute_query(&probe)?;
        let schema = ctx.get_frame_schema(&mut lf)?;
        Ok(ItemsNamed {
            columns,
            ..item_names.named(|name| schema.contains(name))
        })
    }

    /// The inputs of the join of `lf` with `relation`, a derived table that reads columns of
    /// `lf` (see the module docs), or `None` if it has another shape.
    pub(crate) fn lateral_join(
        &mut self,
        relation: &TableFactor,
        join_operator: &JoinOperator,
        lf: &LazyFrame,
    ) -> Option<LateralJoin> {
        self.lateral_join_reading_items(relation, join_operator, lf, None)
    }

    /// [`Self::lateral_join`], where ORDER BY, GROUP BY and HAVING of each query block read
    /// the SELECT items of the names `item_names` has for it. The flag tells whether other
    /// clauses read these names too.
    fn lateral_join_reading_items(
        &mut self,
        relation: &TableFactor,
        join_operator: &JoinOperator,
        lf: &LazyFrame,
        item_names: Option<(&[ItemsNamed], bool)>,
    ) -> Option<LateralJoin> {
        let (factor, input) = (relation, lf);
        let series = series_call(relation).and_then(|call| call.derived_table());
        let (relation, unnest) = match &series {
            Some((table, unnest)) => (table, Some(unnest)),
            None => (relation, None),
        };
        let TableFactor::Derived {
            subquery,
            alias: Some(alias),
            sample: None,
            ..
        } = relation
        else {
            return None;
        };
        let on = match join_operator {
            JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::CrossJoin(constraint) => match constraint {
                JoinConstraint::On(on) => Some(on),
                JoinConstraint::None => None,
                _ => return None,
            },
            _ => return None,
        };
        let row_range = match &subquery.limit_clause {
            Some(LimitClause::LimitOffset {
                limit: None,
                offset: Some(offset),
                limit_by,
            }) if limit_by.is_empty() && subquery.fetch.is_none() => {
                Some((literal_count(&offset.value)?, u64::MAX))
            },
            _ => literal_row_range(subquery)?,
        };
        // A CTE of the derived table may hide a relation whose columns would be read instead.
        if alias.columns.iter().any(|c| c.data_type.is_some())
            || subquery.with.is_some()
            || !subquery.locks.is_empty()
            || subquery.for_clause.is_some()
            || subquery.settings.is_some()
            || subquery.format_clause.is_some()
            || !subquery.pipe_operators.is_empty()
        {
            return None;
        }
        // A set operation is planned per query block. Its ORDER BY reads its result columns.
        let is_set_operation = matches!(subquery.body.as_ref(), SetExpr::SetOperation { .. });
        if is_set_operation && (subquery.order_by.is_some() || unnest.is_some()) {
            return None;
        }
        // A `*` would also select the columns of the domain table.
        let mut query = subquery.as_ref().clone();
        for select in query_blocks_mut(&mut query.body)? {
            qualify_wildcard(select);
        }
        let selects = query_blocks(&query.body)?;
        let order_by = query.order_by.as_ref();
        let mut blocks = selects
            .iter()
            .map(|select| self.lateral_block(select, order_by, lf))
            .collect::<Option<Vec<_>>>()?;
        if let Some((item_names, read_elsewhere)) = item_names {
            for (block, named) in blocks.iter_mut().zip(item_names) {
                let columns: Vec<Ident> = named
                    .names
                    .iter()
                    .filter(|name| {
                        named
                            .columns
                            .iter()
                            .any(|column| column.value == name.value)
                    })
                    .cloned()
                    .collect();
                // A name that is also read elsewhere is the outer column, but ORDER BY reads
                // a column or field of the name first.
                block.item_names = named.names.clone();
                if read_elsewhere {
                    block.order_by_names = columns;
                } else {
                    block.item_roots = named.roots.clone();
                    block.order_by_names = named.names.clone();
                    block.group_by_names = named.names.clone();
                    block.having_names = columns;
                }
            }
        }
        // An empty group yields a row for an outer row without inner rows.
        let empty_group = match blocks.as_slice() {
            [block] => block.empty_group,
            _ if blocks.iter().any(|block| block.empty_group) => return None,
            _ => false,
        };

        // The domain and the left input must see the same rows.
        let mut lf = lf.clone().cache();
        let left_schema = self.get_frame_schema(&mut lf).ok()?;

        // The outer columns that each query block reads.
        let mut found_per_block = Vec::with_capacity(blocks.len());
        let mut item_names_per_block = Vec::with_capacity(blocks.len());
        for (select, block) in selects.iter().zip(&blocks) {
            let mut outer = OuterColumns {
                ctx: self,
                outer_schema: &left_schema,
                unnest,
                scope: LateralScope::new(
                    self,
                    block,
                    block_clauses(select, order_by),
                    if is_set_operation { 0 } else { 1 },
                    &alias.name,
                ),
                found: Vec::new(),
            };
            item_names_per_block.push(outer.item_names(order_by, select));
            let visited = if is_set_operation {
                dyn_visit::visit(*select, &mut outer)
            } else {
                dyn_visit::visit(&query, &mut outer)
            };
            if visited.is_break() {
                return None;
            }
            found_per_block.push(outer.found);
        }

        let prefix = format!("__POLARS_LATERAL_{}", unique_column_name());
        let domain_name = Ident::new(&prefix);
        let id = format_pl_smallstr!("{prefix}_ID");
        let left_key = format_pl_smallstr!("{prefix}_L");
        let right_key = format_pl_smallstr!("{prefix}_R");
        let mut outer_exprs: Vec<Expr> = Vec::new();
        // The name of each outer value, as the derived table would name a column of it.
        let mut value_names: Vec<PlSmallStr> = Vec::new();
        // Per query block, its outer columns and the domain columns that replace them.
        let mut columns_per_block: Vec<Vec<DomainColumn>> = Vec::new();
        for found in found_per_block {
            let mut columns = Vec::new();
            for sql_expr in found {
                let name = match &sql_expr {
                    SQLExpr::Identifier(ident) => {
                        // A name of several relations joined before is ambiguous.
                        let joined_name = format!("{}:", ident.value);
                        if left_schema
                            .iter_names()
                            .any(|name| name.starts_with(&joined_name))
                        {
                            return None;
                        }
                        &ident.value
                    },
                    SQLExpr::CompoundIdentifier(parts) => &parts.last()?.value,
                    _ => unreachable!(),
                };
                let Ok(Some(expr)) = self.try_parse_outer_only_expr(&sql_expr, &left_schema) else {
                    continue;
                };
                let index = match outer_exprs.iter().position(|e| *e == expr) {
                    Some(index) => index,
                    None => {
                        outer_exprs.push(expr);
                        value_names.push(name.into());
                        outer_exprs.len() - 1
                    },
                };
                columns.push(DomainColumn {
                    outer: sql_expr,
                    column: SQLExpr::CompoundIdentifier(vec![
                        domain_name.clone(),
                        Ident::new(format!("{prefix}_V{index}")),
                    ]),
                    field: SQLExpr::CompoundIdentifier(vec![
                        domain_name.clone(),
                        Ident::new(format!("{prefix}_S{index}")),
                        Ident::with_quote('"', value_names[index].as_str()),
                    ]),
                });
            }
            columns_per_block.push(columns);
        }
        if outer_exprs.is_empty() {
            return None;
        }

        let values: Vec<PlSmallStr> = (0..outer_exprs.len())
            .map(|i| format_pl_smallstr!("{prefix}_V{i}"))
            .collect();
        let domain = row_indexed_once(
            lf.clone()
                .select(
                    outer_exprs
                        .iter()
                        .zip(&values)
                        .map(|(e, name)| e.clone().alias(name.clone()))
                        .collect::<Vec<_>>(),
                )
                .unique(None, UniqueKeepStrategy::Any),
            id.clone(),
        )
        .with_columns(
            values
                .iter()
                .zip(&value_names)
                .enumerate()
                .map(|(i, (value, name))| {
                    as_struct(vec![col(value.clone()).alias(name.clone())])
                        .alias(format_pl_smallstr!("{prefix}_S{i}"))
                })
                .collect::<Vec<_>>(),
        );
        let left = lf
            .join_builder()
            .with(
                domain.clone().select(
                    values
                        .iter()
                        .map(|name| col(name.clone()))
                        .chain(std::iter::once(col(id.clone()).alias(left_key.clone())))
                        .collect::<Vec<_>>(),
                ),
            )
            .left_on(outer_exprs)
            .right_on(
                values
                    .iter()
                    .map(|name| col(name.clone()))
                    .collect::<Vec<_>>(),
            )
            .how(JoinType::Left)
            .join_nulls(true)
            .coalesce(JoinCoalesce::KeepColumns)
            .maintain_order(MaintainOrderJoin::Left)
            .finish()
            .ok()?
            .drop(Selector::ByName {
                names: values.iter().cloned().collect(),
                strict: true,
            });

        // The derived table reads the domain table, and keeps the id of the outer values.
        query.limit_clause = None;
        query.fetch = None;
        if is_set_operation {
            let selects = query_blocks_mut(&mut query.body)?;
            for ((select, columns), block) in
                selects.into_iter().zip(&columns_per_block).zip(&blocks)
            {
                let clauses = block_clauses(select, None);
                let mut reader = ReadDomain {
                    columns,
                    scope: LateralScope::new(self, block, clauses, 0, &alias.name),
                };
                reader.read_fields(select);
                let _ = dyn_visit::visit_mut(select, &mut reader);
            }
        } else {
            let clauses = block_clauses(query.body.as_select()?, query.order_by.as_ref());
            let mut reader = ReadDomain {
                columns: &columns_per_block[0],
                scope: LateralScope::new(self, &blocks[0], clauses, 1, &alias.name),
            };
            let _ = dyn_visit::visit_mut(&mut query, &mut reader);
        }
        let domain = if empty_group {
            self.aggregate_per_domain_row(
                &mut query,
                domain,
                &domain_name,
                &id,
                &prefix,
                &blocks[0].schema,
            )?
        } else {
            domain
        };
        let domain_column =
            |name: &str| SQLExpr::CompoundIdentifier(vec![domain_name.clone(), Ident::new(name)]);
        for select in query_blocks_mut(&mut query.body)? {
            read_domain(&mut select.from, &domain_name);
            select.projection.push(SelectItem::ExprWithAlias {
                expr: domain_column(&id),
                alias: Ident::new(right_key.as_str()),
            });
            if let GroupByExpr::Expressions(group_by, _) = &mut select.group_by
                && !group_by.is_empty()
            {
                group_by.extend(
                    std::iter::once(id.as_str())
                        .chain(values.iter().map(|v| v.as_str()))
                        .map(domain_column),
                );
                group_by.extend(
                    columns_per_block
                        .iter()
                        .flatten()
                        .map(|column| column.field.clone()),
                );
            }
        }
        // ORDER BY, GROUP BY and HAVING read a SELECT item of the name first.
        let items_named = query_blocks(&query.body)?
            .into_iter()
            .zip(&item_names_per_block)
            .map(|(select, names)| self.items_named(&query, select, names, &domain_name, &domain))
            .collect::<PolarsResult<Vec<_>>>()
            .ok()?;
        if items_named.iter().any(|named| !named.names.is_empty()) {
            if item_names.is_some() {
                return None;
            }
            let read_elsewhere = reads_outside_clauses(subquery, &items_named);
            return self.lateral_join_reading_items(
                factor,
                join_operator,
                input,
                Some((&items_named, read_elsewhere)),
            );
        }
        let mut right = self
            .execute_isolated(|ctx| {
                ctx.table_map
                    .write()
                    .unwrap()
                    .insert(domain_name.value.clone(), domain);
                ctx.execute_query(&query)
            })
            .ok()?;
        if !alias.columns.is_empty() {
            let right_schema = self.get_frame_schema(&mut right).ok()?;
            let items: Vec<PlSmallStr> = right_schema
                .iter_names()
                .filter(|name| **name != right_key)
                .cloned()
                .collect();
            if items.len() != alias.columns.len() {
                return None;
            }
            let names = alias.columns.iter().map(|c| c.name.value.as_str());
            right = right.rename(items, names, true);
        }
        // The LIMIT and OFFSET apply to the rows of each outer value.
        if let Some((offset, n)) = row_range {
            let row = int_range(lit(0), len(), 1, IDX_DTYPE)
                .over([col(right_key.clone())])
                .ok()?;
            right = right.filter(
                row.clone()
                    .gt_eq(lit(offset))
                    .and(row.lt(lit(offset.saturating_add(n)))),
            );
        }

        let key_condition = SQLExpr::BinaryOp {
            left: Box::new(SQLExpr::Identifier(Ident::new(left_key.as_str()))),
            op: SQLBinaryOperator::Eq,
            right: Box::new(SQLExpr::Identifier(Ident::new(right_key.as_str()))),
        };
        let condition = match on {
            None
            | Some(SQLExpr::Value(ValueWithSpan {
                value: SQLValue::Boolean(true),
                ..
            })) => key_condition,
            Some(on) => SQLExpr::BinaryOp {
                left: Box::new(on.clone()),
                op: SQLBinaryOperator::And,
                right: Box::new(key_condition),
            },
        };
        let name = alias.name.value.clone();
        self.from_item_frames.insert(
            name.clone(),
            right.clone().drop(Selector::ByName {
                names: [right_key.clone()].into(),
                strict: true,
            }),
        );
        Some(LateralJoin {
            left,
            name,
            right,
            join_operator: with_constraint(join_operator, JoinConstraint::On(condition))?,
            keys: [left_key, right_key],
        })
    }
}
