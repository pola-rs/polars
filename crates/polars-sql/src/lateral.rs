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
//!
//! Rows of `l` with the same value may not share the values that `RANDOM()` draws, so with
//! `RANDOM()` in the derived table `dom` holds every row of `l`.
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
    Value as SQLValue, ValueWithSpan, VisitMut, Visitor, VisitorMut, WildcardAdditionalOptions,
};

use crate::context::CORRELATED_COL_PREFIX;
use crate::functions::PolarsSQLFunctions;
use crate::group_context::ValueOverNoRows;
use crate::positional_join::is_positional_join;
use crate::sql_visitors::{expr_contains_subquery, is_column_selector, selects_columns};
use crate::subquery::{
    Declared, column_item_name, is_correlated_subquery, item_name, literal_count,
    literal_row_range, row_indexed_once, select_relations, sql_name, strip_nested,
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

/// Gives the SELECT items of `query` that SQL doesn't name after a column a name of their own.
/// ORDER BY would otherwise read `ABS(k)` as `k`, and an aggregate per outer row needs a name.
pub(crate) fn name_items(query: &mut Query) {
    for select in query_blocks_mut(&mut query.body).into_iter().flatten() {
        for item in &mut select.projection {
            if let SelectItem::UnnamedExpr(expr) = item
                && column_item_name(expr).is_none()
                && !selects_columns(expr)
            {
                *item = SelectItem::ExprWithAlias {
                    expr: expr.clone(),
                    alias: Ident::new(unique_column_name()),
                };
            }
        }
    }
}

/// The columns the derived table reads outside its own relations, or `Break` if it reads the
/// query in a way the rewrite can't keep: a window or ranking function, a column selector, or
/// an aggregate of outer columns only, which aggregates the outer query. The `UNNEST` call
/// `unnest` is kept.
struct OuterColumns<'a> {
    ctx: &'a SQLContext,
    unnest: Option<&'a SQLExpr>,
    declared: Declared<'a>,
    query_depth: usize,
    found: Vec<SQLExpr>,
}

impl Visitor for OuterColumns<'_> {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        self.query_depth += 1;
        self.declared.enter_query(query);
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
        self.query_depth -= 1;
        self.declared.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &Select) -> ControlFlow<()> {
        self.declared.enter_select(select);
        ControlFlow::Continue(())
    }

    fn post_visit_select(&mut self, _select: &Select) -> ControlFlow<()> {
        self.declared.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
        if self.declared.is_outer(expr) {
            if !self.found.contains(expr) {
                self.found.push(expr.clone());
            }
            return ControlFlow::Continue(());
        }
        if self.query_depth > 0 || self.unnest == Some(expr) {
            return ControlFlow::Continue(());
        }
        match expr {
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
                        if self.declared.is_outer(e) {
                            reads_outer = true;
                        } else {
                            reads_inner = true;
                        }
                    }
                    ControlFlow::<()>::Continue(())
                });
                if reads_outer && !reads_inner {
                    return ControlFlow::Break(());
                }
            },
            _ if is_column_selector(expr) && !is_count_star(expr) => return ControlFlow::Break(()),
            _ => {},
        }
        ControlFlow::Continue(())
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
    declared: Declared<'a>,
}

impl VisitorMut for ReadDomain<'_> {
    type Break = ();

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.declared.enter_query(query);
        if let Some(OrderBy {
            kind: OrderByKind::Expressions(order_exprs),
            ..
        }) = &mut query.order_by
        {
            self.read_fields(order_exprs);
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.declared.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &mut Select) -> ControlFlow<()> {
        self.declared.enter_select(select);
        // GROUP BY and HAVING read the same fields as the SELECT items, so that they repeat
        // them.
        self.read_fields(&mut select.projection);
        self.read_fields(&mut select.group_by);
        self.read_fields(&mut select.having);
        ControlFlow::Continue(())
    }

    fn post_visit_select(&mut self, _select: &mut Select) -> ControlFlow<()> {
        self.declared.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if let Some(column) = self.replacement(expr) {
            *expr = column.column.clone();
        }
        ControlFlow::Continue(())
    }
}

/// Gives the SELECT items that are an outer column the name of that column, which other clauses
/// may read.
fn name_outer_items(items: &mut [SelectItem], columns: &[DomainColumn]) {
    let names: Vec<Option<String>> = items
        .iter()
        .map(|item| match item {
            SelectItem::UnnamedExpr(expr) => Some(sql_name(expr)?.value.clone()),
            item => Some(item_name(item)?.value.clone()),
        })
        .collect();
    for (i, item) in items.iter_mut().enumerate() {
        if let SelectItem::UnnamedExpr(expr) = item
            && columns
                .iter()
                .any(|column| column.outer == *strip_nested(expr))
            && let Some(name) = &names[i]
            && names.iter().filter(|other| *other == &names[i]).count() == 1
        {
            *item = SelectItem::ExprWithAlias {
                expr: expr.clone(),
                alias: Ident::with_quote('"', name),
            };
        }
    }
}

/// Replaces the outer columns an expression reads, outside its nested queries, by the fields
/// of the domain table.
struct ReadFields<'r, 'a> {
    domain: &'r ReadDomain<'a>,
    query_depth: usize,
}

impl VisitorMut for ReadFields<'_, '_> {
    type Break = ();

    fn pre_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.query_depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if self.query_depth == 0
            && let Some(column) = self.domain.replacement(expr)
        {
            *expr = column.field.clone();
        }
        ControlFlow::Continue(())
    }
}

impl<'a> ReadDomain<'a> {
    fn read_fields(&self, node: &mut impl VisitMut) {
        let mut fields = ReadFields {
            domain: self,
            query_depth: 0,
        };
        let _ = dyn_visit::visit_mut(node, &mut fields);
    }

    /// The domain column that replaces `expr` here, if it reads an outer column.
    fn replacement(&self, expr: &SQLExpr) -> Option<&'a DomainColumn> {
        let column = self.columns.iter().find(|column| column.outer == *expr)?;
        self.declared.is_outer(expr).then_some(column)
    }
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
    aggregate_depth: usize,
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

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if self.query_depth == 0 && is_aggregate_call(self.ctx, expr) {
            self.aggregate_depth += 1;
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if self.query_depth > 0 {
            return ControlFlow::Continue(());
        }
        if let SQLExpr::Identifier(ident) = expr
            // An aggregate reads a column.
            && self.aggregate_depth == 0
            && let Some((_, item)) = self.aliases.iter().find(|(name, _)| *name == ident.value)
        {
            *expr = SQLExpr::Nested(Box::new(item.clone()));
        } else if is_aggregate_call(self.ctx, expr) {
            self.aggregate_depth -= 1;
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
            relation: table_factor(domain_name),
            joins: vec![],
        }),
        Some(first) => {
            let relation = std::mem::replace(&mut first.relation, table_factor(domain_name));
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

pub(crate) fn table_factor(name: &Ident) -> TableFactor {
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
    /// The name of its column.
    pub(crate) fn column_name(&self) -> PlSmallStr {
        let column = self.alias.and_then(|alias| alias.columns.first());
        column
            .map_or(self.function_name.as_str(), |c| c.name.value.as_str())
            .into()
    }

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
            aggregate_depth: 0,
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
        // HAVING may name a SELECT item.
        columns.aliases = select
            .projection
            .iter()
            .filter_map(|item| match item {
                SelectItem::ExprWithAlias { expr, alias } => {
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

    /// `subquery`, a scalar subquery of the query over `lf`, joined to `lf` as a LEFT JOIN
    /// LATERAL, and the column of its value. It raises if an outer row has several values.
    pub(crate) fn scalar_lateral_join(
        &mut self,
        lf: &LazyFrame,
        subquery: &Query,
    ) -> Option<(LazyFrame, PlSmallStr)> {
        let aggregate = matches!(subquery.body.as_ref(), SetExpr::Select(select)
            if matches!(&select.group_by, GroupByExpr::Expressions(keys, _) if keys.is_empty())
                && builtin_aggregate_call(self, &select.projection).is_some());
        let one_row = aggregate
            || matches!(literal_row_range(subquery), Some(Some((_, count))) if count <= 1);
        let name = format_pl_smallstr!("{CORRELATED_COL_PREFIX}{}", unique_column_name());
        let relation = TableFactor::Derived {
            lateral: true,
            subquery: Box::new(subquery.clone()),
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
        let right = match one_row {
            true => right,
            false => right
                .group_by([col(right_key.clone())])
                .agg([col(name.clone()).item(true)]),
        };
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

    /// Whether `select`, a query block of a derived table read by a LATERAL join, is an aggregate
    /// without GROUP BY, or `None` if it has a shape the rewrite doesn't support. `order_by` is
    /// the ORDER BY of the derived table if `select` is its only query block.
    fn is_empty_group(&self, select: &Select, order_by: Option<&OrderBy>) -> Option<bool> {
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

        let names = select_relations(select, self.catalog_spellings());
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
        Some(empty_group)
    }

    /// Whether a relation of `from` calls `RANDOM()` but reads no other relation, so that all rows
    /// joined with it share the values it draws. The domain table joins the first FROM item, so
    /// the joins of the others do not see it.
    fn draws_once(&self, from: &TableWithJoins, is_first: bool) -> bool {
        if !is_first
            && from
                .joins
                .iter()
                .any(|join| self.draws_random(&join.join_operator))
        {
            return true;
        }
        std::iter::once(&from.relation)
            .chain(from.joins.iter().map(|join| &join.relation))
            .any(|relation| match relation {
                TableFactor::Derived { subquery, .. } => {
                    self.draws_random(subquery)
                        && !is_correlated_subquery(subquery, self.catalog_spellings())
                },
                relation => self.draws_random(relation),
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
        let empty_groups = selects
            .iter()
            .map(|select| self.is_empty_group(select, order_by))
            .collect::<Option<Vec<_>>>()?;
        // An empty group yields a row for an outer row without inner rows.
        let empty_group = match empty_groups.as_slice() {
            [empty_group] => *empty_group,
            _ if empty_groups.contains(&true) => return None,
            _ => false,
        };

        let per_row = self.draws_random(&query);
        if per_row
            && selects.iter().any(|select| {
                let mut from = select.from.iter().enumerate();
                from.any(|(i, from)| self.draws_once(from, i == 0))
            })
        {
            return None;
        }

        // The domain and the left input must see the same rows.
        let mut lf = lf.clone().cache();
        let left_schema = self.get_frame_schema(&mut lf).ok()?;

        // The outer columns that each query block reads.
        let mut found_per_block = Vec::with_capacity(selects.len());
        for select in &selects {
            let mut outer = OuterColumns {
                ctx: self,
                unnest,
                declared: Declared::new(self.catalog_spellings()),
                query_depth: 0,
                found: Vec::new(),
            };
            if dyn_visit::visit(*select, &mut outer).is_break() {
                return None;
            }
            if let Some(order_by) = order_by {
                outer.declared.enter_select(select);
                if dyn_visit::visit(order_by, &mut outer).is_break() {
                    return None;
                }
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
                let SQLExpr::CompoundIdentifier(parts) = &sql_expr else {
                    unreachable!()
                };
                let name = &parts.last()?.value;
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
        let mut outer_values: Vec<Expr> = outer_exprs
            .iter()
            .zip(&values)
            .map(|(e, name)| e.clone().alias(name.clone()))
            .collect();
        let domain = if per_row {
            lf = row_indexed_once(lf, left_key.clone());
            outer_values.push(col(left_key.clone()).alias(id.clone()));
            lf.clone().select(outer_values)
        } else {
            let distinct = lf
                .clone()
                .select(outer_values)
                .unique(None, UniqueKeepStrategy::Any);
            row_indexed_once(distinct, id.clone())
        }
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
        let left = if per_row {
            lf
        } else {
            lf.join_builder()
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
                })
        };

        // The derived table reads the domain table, and keeps the id of the outer values.
        query.limit_clause = None;
        query.fetch = None;
        for (select, columns) in query_blocks_mut(&mut query.body)?
            .into_iter()
            .zip(&columns_per_block)
        {
            name_outer_items(&mut select.projection, columns);
            let mut reader = ReadDomain {
                columns,
                declared: Declared::new(self.catalog_spellings()),
            };
            reader.declared.enter_select(select);
            if let Some(OrderBy {
                kind: OrderByKind::Expressions(order_exprs),
                ..
            }) = &mut query.order_by
            {
                reader.read_fields(order_exprs);
            }
            let _ = dyn_visit::visit_mut(&mut query.order_by, &mut reader);
            reader.declared.leave();
            let _ = dyn_visit::visit_mut(select, &mut reader);
        }
        let domain = if empty_group {
            self.aggregate_per_domain_row(&mut query, domain, &domain_name, &id, &prefix)?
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
