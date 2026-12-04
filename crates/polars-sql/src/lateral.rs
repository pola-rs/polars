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
    BinaryOperator as SQLBinaryOperator, Distinct, Expr as SQLExpr, Function, FunctionArg,
    FunctionArgExpr, FunctionArgumentList, FunctionArguments, GroupByExpr, Ident, Join,
    JoinConstraint, JoinOperator, LimitClause, ObjectName, OrderBy, OrderByKind, Query, SelectItem,
    SelectItemQualifiedWildcardKind, SetExpr, TableAlias, TableAliasColumnDef, TableFactor,
    TableFunctionArgs, TableWithJoins, Value as SQLValue, ValueWithSpan, Visitor, VisitorMut,
};

use crate::catalog::CatalogSpellings;
use crate::context::{RelationName, match_qualifier, relation_name};
use crate::functions::PolarsSQLFunctions;
use crate::positional_join::is_positional_join;
use crate::sql_visitors::{expr_contains_subquery, is_column_selector};
use crate::subquery::{
    block_factors, declared_in_block, literal_count, literal_row_range, row_indexed_once,
    strip_nested,
};
use crate::subquery_group_by::{is_aggregate_call, is_count_star};
use crate::subquery_outer_select::calls_query_function;
use crate::subquery_pull_up::{has_aggregate, select_values};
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

/// The columns of the relations of the derived table, whose names bind to them first.
struct Inner<'a> {
    names: &'a [RelationName],
    schema: &'a Schema,
    aliases: &'a [Ident],
}

impl Inner<'_> {
    fn binds(&self, expr: &SQLExpr) -> bool {
        match expr {
            SQLExpr::Identifier(ident) => {
                self.schema.contains(&ident.value)
                    || self.aliases.iter().any(|a| a.value == ident.value)
            },
            SQLExpr::CompoundIdentifier(parts) => {
                match_qualifier(parts, self.names.iter()).is_some()
                    || self.schema.contains(&parts[0].value)
            },
            _ => false,
        }
    }
}

/// The columns the derived table reads outside its own relations, or `Break` if it reads the
/// query in a way the rewrite can't keep: a window or ranking function, a column selector, or
/// an aggregate of outer columns only, which aggregates the outer query. The `UNNEST` call
/// `unnest` is kept. A nested query reads an outer column by a qualified name that names
/// neither a relation nor a column of the nested queries around it; `nested` holds those,
/// with `None` for columns that are not known. `local` collects the names that may read a
/// column of a nested query.
struct OuterColumns<'a, 'b> {
    ctx: &'a SQLContext,
    inner: &'a Inner<'b>,
    unnest: Option<&'a SQLExpr>,
    query_depth: usize,
    nested: Vec<(Vec<RelationName>, Option<Schema>)>,
    found: Vec<SQLExpr>,
    local: Vec<SQLExpr>,
}

impl OuterColumns<'_, '_> {
    /// The relations of the query blocks of `query`, and their columns if each of them can
    /// be planned on its own.
    fn block_scope(&self, query: &Query) -> (Vec<RelationName>, Option<Schema>) {
        let names = declared_in_block(query, self.ctx.catalog_spellings());
        let mut ctx = self.ctx.isolated();
        let mut schema = Schema::default();
        for factor in block_factors(query) {
            let Ok((_, mut frame)) = ctx.get_table(factor) else {
                return (names, None);
            };
            let Ok(frame_schema) = ctx.get_frame_schema(&mut frame) else {
                return (names, None);
            };
            schema.merge((*frame_schema).clone());
        }
        (names, Some(schema))
    }
}

impl Visitor for OuterColumns<'_, '_> {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        self.query_depth += 1;
        if self.query_depth > 1 {
            let scope = self.block_scope(query);
            self.nested.push(scope);
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
        if self.query_depth > 1 {
            self.nested.pop();
        }
        self.query_depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
        if self.query_depth > 1 {
            if let SQLExpr::CompoundIdentifier(parts) = expr {
                let mut local = false;
                for (names, schema) in self.nested.iter().rev() {
                    if match_qualifier(parts, names.iter()).is_some() {
                        return ControlFlow::Continue(());
                    }
                    local |= schema
                        .as_ref()
                        .is_none_or(|schema| schema.contains(&parts[0].value));
                }
                if local {
                    self.local.push(expr.clone());
                } else if !self.inner.binds(expr) && !self.found.contains(expr) {
                    self.found.push(expr.clone());
                }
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
                        if self.inner.binds(e) {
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
                if !self.inner.binds(expr) && !self.found.contains(expr) =>
            {
                self.found.push(expr.clone());
            },
            _ if is_column_selector(expr) && !is_count_star(expr) => return ControlFlow::Break(()),
            _ => {},
        }
        ControlFlow::Continue(())
    }
}

/// Whether `expr`, in a nested query, is a qualified name of a relation that none of the
/// nested queries around it declares.
fn names_no_nested_relation(expr: &SQLExpr, nested: &[Vec<RelationName>]) -> bool {
    matches!(expr, SQLExpr::CompoundIdentifier(parts)
        if nested.iter().all(|names| match_qualifier(parts, names.iter()).is_none()))
}

/// Replaces the outer columns of the derived table by the columns of the domain table, as
/// [`OuterColumns`] found them.
struct ReadDomain<'a> {
    columns: &'a [(SQLExpr, SQLExpr)],
    spellings: &'a CatalogSpellings,
    query_depth: usize,
    nested: Vec<Vec<RelationName>>,
}

impl VisitorMut for ReadDomain<'_> {
    type Break = ();

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.query_depth += 1;
        if self.query_depth > 1 {
            self.nested.push(declared_in_block(query, self.spellings));
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        if self.query_depth > 1 {
            self.nested.pop();
        }
        self.query_depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if (self.query_depth == 1 || names_no_nested_relation(expr, &self.nested))
            && let Some((_, column)) = self.columns.iter().find(|(outer, _)| outer == expr)
        {
            *expr = column.clone();
        }
        ControlFlow::Continue(())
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
    use PolarsSQLFunctions::*;
    let SQLExpr::Function(function) = aggregate else {
        return false;
    };
    match PolarsSQLFunctions::try_from_sql(function, ctx) {
        Ok(Count | CountIf | Total) => true,
        #[cfg(feature = "approx_unique")]
        Ok(ApproxCountDistinct) => true,
        _ => false,
    }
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
        let call = |name: &str, args: Vec<FunctionArg>| {
            SQLExpr::Function(Function {
                name: ObjectName::from(vec![Ident::new(name)]),
                uses_odbc_syntax: false,
                parameters: FunctionArguments::None,
                args: FunctionArguments::List(FunctionArgumentList {
                    duplicate_treatment: None,
                    args,
                    clauses: vec![],
                }),
                filter: None,
                null_treatment: None,
                over: None,
                within_group: vec![],
            })
        };
        let series = call(&self.function_name, self.args.to_vec());
        let unnest = call(
            "UNNEST",
            vec![FunctionArg::Unnamed(FunctionArgExpr::Expr(series))],
        );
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
        // A CTE of the derived table may hide a relation whose columns would be read instead.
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
        let SetExpr::Select(select) = subquery.body.as_ref() else {
            return None;
        };
        let GroupByExpr::Expressions(group_by, modifiers) = &select.group_by else {
            return None;
        };
        // An empty group yields a row for an outer row without inner rows.
        let empty_group = group_by.is_empty()
            && (select.having.is_some()
                || has_aggregate(self, &select.projection)
                || has_aggregate(self, &subquery.order_by));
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
        let order_by_items = match &subquery.order_by {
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
        let names: Vec<RelationName> = factors
            .iter()
            .filter_map(|factor| {
                Some(relation_name(factor)?.spelled(factor, self.catalog_spellings()))
            })
            .collect();
        let mut schema = Schema::default();
        let mut ctx = self.isolated();
        for factor in &factors {
            let (_, mut frame) = ctx.get_table(factor).ok()?;
            schema.merge((*ctx.get_frame_schema(&mut frame).ok()?).clone());
        }
        let aliases: Vec<Ident> = select
            .projection
            .iter()
            .filter_map(|item| match item {
                SelectItem::ExprWithAlias { alias, .. } => Some(alias.clone()),
                _ => None,
            })
            .collect();
        let inner = Inner {
            names: &names,
            schema: &schema,
            aliases: &aliases,
        };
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

        let mut outer = OuterColumns {
            ctx: self,
            inner: &inner,
            unnest,
            query_depth: 0,
            nested: Vec::new(),
            found: Vec::new(),
            local: Vec::new(),
        };
        // A name that may read a column of a nested query is not replaced anywhere.
        if dyn_visit::visit(subquery.as_ref(), &mut outer).is_break()
            || outer.found.iter().any(|e| outer.local.contains(e))
        {
            return None;
        }
        let found = outer.found;

        // The domain and the left input must see the same rows.
        let mut lf = lf.clone().cache();
        let left_schema = self.get_frame_schema(&mut lf).ok()?;
        let prefix = format!("__POLARS_LATERAL_{}", unique_column_name());
        let domain_name = Ident::new(&prefix);
        let id = format_pl_smallstr!("{prefix}_ID");
        let left_key = format_pl_smallstr!("{prefix}_L");
        let right_key = format_pl_smallstr!("{prefix}_R");
        let mut outer_exprs: Vec<Expr> = Vec::new();
        // The name of each outer value, as the derived table would name a column of it.
        let mut value_names: Vec<PlSmallStr> = Vec::new();
        let mut columns: Vec<(SQLExpr, SQLExpr)> = Vec::new();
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
            let column = SQLExpr::CompoundIdentifier(vec![
                domain_name.clone(),
                Ident::new(format!("{prefix}_V{index}")),
            ]);
            columns.push((sql_expr, column));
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
        let mut query = subquery.as_ref().clone();
        query.limit_clause = None;
        query.fetch = None;
        let _ = dyn_visit::visit_mut(
            &mut query,
            &mut ReadDomain {
                columns: &columns,
                spellings: self.catalog_spellings(),
                query_depth: 0,
                nested: Vec::new(),
            },
        );
        let domain = if empty_group {
            self.aggregate_per_domain_row(&mut query, domain, &domain_name, &id, &prefix, &schema)?
        } else {
            domain
        };
        let SetExpr::Select(select) = query.body.as_mut() else {
            unreachable!()
        };
        let domain_column =
            |name: &str| SQLExpr::CompoundIdentifier(vec![domain_name.clone(), Ident::new(name)]);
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
        let right_schema = self.get_frame_schema(&mut right).ok()?;
        let (renamed, names): (Vec<_>, Vec<_>) = if alias.columns.is_empty() {
            // An unnamed SELECT item named after an outer column takes that column's name.
            values
                .iter()
                .zip(&value_names)
                .filter(|(value, _)| right_schema.contains(value))
                .map(|(value, name)| (value.clone(), name.clone()))
                .unzip()
        } else {
            let items: Vec<PlSmallStr> = right_schema
                .iter_names()
                .filter(|name| **name != right_key)
                .cloned()
                .collect();
            if items.len() != alias.columns.len() {
                return None;
            }
            let names = alias.columns.iter().map(|c| c.name.value.as_str().into());
            items.into_iter().zip(names).unzip()
        };
        let mut right = right.rename(renamed, names, true);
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
