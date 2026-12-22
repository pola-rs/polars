//! Binds the columns that a nested query reads from the queries around it, before planning:
//!
//! ```sql
//! SELECT (SELECT MAX(i.x) FROM i WHERE i.k = c) FROM o
//! -- SELECT (SELECT MAX(i.x) FROM i WHERE i.k = o.c) FROM o
//! ```
//!
//! After it a bare name in a nested query is a column of that query, and a qualified name reads
//! a query further out if and only if its qualifier names no relation of the queries in between.
//! A relation gets an internal alias where its own name can't tell it apart. A path `s.f` into a
//! struct column of the nested query itself becomes `(s).f`.
//!
//! A bare name is, in this order:
//! 1. a column of the query it is in, or a SELECT item if its clause reads those,
//! 2. a column of a query around it, the nearest first,
//! 3. a column whose name SQL doesn't give, but Polars does (`v` of `SELECT ABS(v)`), the
//!    nearest first.
//!
//! A name that is none of these is left to the planner, which reports it.
use std::cell::{OnceCell, RefCell};
use std::ops::ControlFlow;
use std::rc::Rc;
use std::sync::Arc;

use polars_core::prelude::*;
use polars_lazy::prelude::LazyFrame;
use polars_utils::format_pl_smallstr;
use sqlparser::ast::{
    ExcludeSelectItem, Expr as SQLExpr, FromTable, FunctionArg, FunctionArgExpr, FunctionArguments,
    GroupByExpr, Ident, Join, JoinConstraint, JoinOperator, ObjectName, ObjectNamePart, OrderBy,
    Query, Select, SelectFlavor, SelectItem, SelectItemQualifiedWildcardKind, SetExpr,
    SetQuantifier, Statement, TableAlias, TableFactor, TableObject, TableWithJoins, Visit,
    VisitMut, Visitor, VisitorMut, WildcardAdditionalOptions,
};

use crate::catalog::CatalogSpellings;
use crate::context::{
    RelationName, join_keeps_inputs, match_qualifier, recursive_cte_order, relation_name,
    rename_items,
};
use crate::lambda::field_access;
use crate::lateral::{series_call, table_factor};
use crate::sql_visitors::{ambiguous_column_err, has_column_selector, is_subquery_expr};
use crate::subquery::{column_item_name, select_relations, strip_nested};
use crate::subquery_pull_up::sql_function;
use crate::{SQLContext, dyn_visit};

/// The qualifier of a column that no relation has (see [`outer_name`]).
const OUTER: &str = "__POLARS_OUTER";

/// The prefix of the aliases that the binder gives to relations.
const ALIAS_PREFIX: &str = "__POLARS_FROM_";

impl SQLContext {
    /// Bind the columns that the nested queries of `stmt` read from the queries around them.
    pub(crate) fn bind_statement(&mut self, stmt: &mut Statement) -> PolarsResult<()> {
        self.bind(stmt, |binder, stmt| binder.statement(stmt))
    }

    /// As [`Self::bind_statement`], for a query on its own.
    pub(crate) fn bind_query(&mut self, query: &mut Query) -> PolarsResult<()> {
        self.bind(query, |binder, query| binder.query(query).map(|_| ()))
    }

    fn bind<T: Clone + Visit>(
        &mut self,
        node: &mut T,
        bind: impl Fn(&mut Binder, &mut T) -> PolarsResult<()>,
    ) -> PolarsResult<()> {
        if !reads_other_queries(node) {
            return Ok(());
        }
        // The planner converts the same tables, and finds them in the arenas.
        let mut ctx = self.isolated();
        // A statement may plan its views with other tables than those of now.
        ctx.view_frames = Default::default();
        std::mem::swap(&mut self.lp_arena, &mut ctx.lp_arena);
        std::mem::swap(&mut self.expr_arena, &mut ctx.expr_arena);
        let mut binder = Binder {
            ctx: RefCell::new(ctx),
            spellings: self.catalog_spellings(),
            blocks: Vec::new(),
            ctes: Vec::new(),
            tables: PlHashMap::new(),
            relation_count: 0,
            aliased: PlHashSet::new(),
            aliases_missing: false,
        };
        // A relation that turns out to need an alias gets it the next time around.
        let bound = loop {
            let mut bound = node.clone();
            binder.relation_count = 0;
            binder.aliases_missing = false;
            let result = bind(&mut binder, &mut bound);
            if result.is_err() || !binder.aliases_missing {
                break result.map(|()| bound);
            }
        };
        let mut ctx = binder.ctx.into_inner();
        std::mem::swap(&mut self.lp_arena, &mut ctx.lp_arena);
        std::mem::swap(&mut self.expr_arena, &mut ctx.expr_arena);
        *node = bound?;
        Ok(())
    }
}

/// Whether `node` has a query that may read the columns of a query or FROM item around it.
fn reads_other_queries(node: &impl Visit) -> bool {
    struct Finder;

    impl Visitor for Finder {
        type Break = ();

        fn pre_visit_select(&mut self, select: &Select) -> ControlFlow<()> {
            fn reads_siblings(tbl: &TableWithJoins, first: bool) -> bool {
                std::iter::once(&tbl.relation)
                    .chain(tbl.joins.iter().map(|join| &join.relation))
                    .enumerate()
                    .any(|(i, factor)| match factor {
                        TableFactor::Derived { .. } => !(first && i == 0),
                        TableFactor::NestedJoin {
                            table_with_joins, ..
                        } => reads_siblings(table_with_joins, first && i == 0),
                        factor => !(first && i == 0) && series_call(factor).is_some(),
                    })
            }
            if select
                .from
                .iter()
                .enumerate()
                .any(|(i, tbl)| reads_siblings(tbl, i == 0))
            {
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        }

        fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
            let is_subquery = is_subquery_expr(expr)
                || matches!(expr, SQLExpr::Function(f) if matches!(f.args, FunctionArguments::Subquery(_)));
            if is_subquery {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }
    }

    dyn_visit::visit(node, &mut Finder).is_break()
}

/// The columns of a relation or query.
#[derive(Default)]
struct Columns {
    /// The columns with a name that SQL gives, and their dtypes, if known.
    named: PlIndexMap<PlSmallStr, Option<DataType>>,
    /// The names that Polars may give to the other columns.
    inferred: PlHashSet<PlSmallStr>,
    /// Whether there are columns that only Polars names.
    unnamed: bool,
    /// Whether the columns are not known.
    unknown: bool,
}

impl Columns {
    fn from_schema(schema: &Schema) -> Self {
        Self {
            named: schema
                .iter()
                .map(|(name, dtype)| (name.clone(), Some(dtype.clone())))
                .collect(),
            ..Default::default()
        }
    }

    fn unknown() -> Self {
        Self {
            unknown: true,
            ..Default::default()
        }
    }

    /// Adds a column. The second `k` of a SELECT is named `k:1`.
    fn add(&mut self, name: PlSmallStr, dtype: Option<DataType>) {
        let name = match self.named.contains_key(&name) {
            false => name,
            true => (1..)
                .map(|n| format_pl_smallstr!("{name}:{n}"))
                .find(|name| !self.named.contains_key(name))
                .unwrap(),
        };
        self.named.insert(name, dtype);
    }

    /// Adds the columns of `other` that have no SQL name.
    fn add_unnamed(&mut self, other: &Self) {
        self.inferred.extend(other.inferred.iter().cloned());
        self.unnamed |= other.unnamed;
        self.unknown |= other.unknown;
    }

    fn extend(&mut self, other: &Self) {
        for (name, dtype) in &other.named {
            self.add(name.clone(), dtype.clone());
        }
        self.add_unnamed(other);
    }
}

/// Columns that are found when they are first asked for.
struct LazyColumns {
    source: Source,
    columns: OnceCell<Rc<Columns>>,
}

enum Source {
    Known,
    /// A FROM item that reads no other query.
    Table(Box<TableFactor>),
    /// The table of `TABLE t`.
    Named(ObjectName),
    /// The FROM items, and the SELECT items over them.
    Select(FromItems, Vec<SelectItem>, SelectFlavor),
    /// The FROM items of a join with an alias.
    Join(FromItems),
    /// The operands of a set operation by name.
    ByName(Rc<LazyColumns>, Rc<LazyColumns>),
}

impl LazyColumns {
    fn new(source: Source) -> Rc<Self> {
        Rc::new(Self {
            source,
            columns: OnceCell::new(),
        })
    }

    fn known(columns: Columns) -> Rc<Self> {
        Rc::new(Self {
            source: Source::Known,
            columns: OnceCell::from(Rc::new(columns)),
        })
    }

    /// The columns under the names that `alias` gives them, if it does.
    fn renamed(self: Rc<Self>, alias: Option<&TableAlias>) -> Rc<Self> {
        match alias {
            Some(alias) if !alias.columns.is_empty() => Self::known(Columns {
                named: alias
                    .columns
                    .iter()
                    .map(|column| (column.name.value.as_str().into(), None))
                    .collect(),
                ..Default::default()
            }),
            _ => self,
        }
    }
}

/// A relation of a FROM.
#[derive(Clone)]
struct Relation {
    /// The position of its FROM item in the statement.
    id: usize,
    name: Option<RelationName>,
    /// The alias the binder gave it.
    alias: Option<Ident>,
    /// Whether the binder can give it an alias.
    can_alias: bool,
    /// Whether the alias of a join around it hides it from nested queries.
    hidden: bool,
    columns: Rc<LazyColumns>,
}

impl Relation {
    /// `column` of this relation, or `None` if its name can't be written.
    fn column(&self, column: &[Ident]) -> Option<SQLExpr> {
        let mut parts = match (&self.alias, &self.name) {
            (Some(alias), _) => vec![alias.clone()],
            (None, Some(name)) => name.qualifier().iter().map(Ident::new).collect(),
            (None, None) => return None,
        };
        // Errors point at the name as it is written.
        for part in &mut parts {
            part.span = column[0].span;
        }
        parts.extend(column.iter().cloned());
        Some(SQLExpr::CompoundIdentifier(parts))
    }
}

/// The relations of a FROM, as far as it is joined.
#[derive(Clone, Default)]
struct FromItems {
    relations: Vec<Relation>,
    /// The relations of each USING or NATURAL key, whose first non-null value is the key.
    keys: PlHashMap<PlSmallStr, Vec<usize>>,
}

/// The SELECT items that a clause reads by name.
#[derive(Default)]
struct Items {
    aliases: PlHashSet<PlSmallStr>,
    /// The names that SQL gives to items without an alias.
    names: PlHashSet<PlSmallStr>,
    /// The names that Polars may give to items without an alias.
    inferred: PlHashSet<PlSmallStr>,
}

impl Items {
    fn has(&self, name: &str) -> bool {
        self.aliases.contains(name) || self.names.contains(name)
    }
}

/// A query block around the expression that is being bound, as its current clause sees it.
#[derive(Default)]
struct Block {
    from: FromItems,
    /// Whether these are the clauses of a PIVOT or UNPIVOT, which is no query of its own.
    is_pivot: bool,
    /// The names of all relations of its FROM.
    declared: Vec<RelationName>,
    items: Items,
    /// Whether the clause only reads the columns of its own operand.
    own_columns: bool,
}

/// The relations of a block that have a column.
enum Found {
    None,
    One(Relation),
    /// `k` of the relation for the name `k:relation`, which a join gives to the second `k`.
    Suffixed(Relation, String),
    /// The first non-null value of the column in these relations.
    Key(Vec<Relation>),
    Several(Vec<Relation>),
}

/// The CTEs of a WITH.
type Ctes = Vec<(String, Rc<LazyColumns>)>;

struct Binder<'a> {
    ctx: RefCell<SQLContext>,
    spellings: &'a CatalogSpellings,
    /// The blocks around the expression, the innermost last.
    blocks: Vec<Block>,
    ctes: Vec<Ctes>,
    tables: PlHashMap<ObjectName, Rc<LazyColumns>>,
    relation_count: usize,
    /// The relations that need an alias.
    aliased: PlHashSet<usize>,
    aliases_missing: bool,
}

impl Binder<'_> {
    fn statement(&mut self, stmt: &mut Statement) -> PolarsResult<()> {
        match stmt {
            Statement::Query(query) => {
                self.query(query)?;
            },
            Statement::Explain { statement, .. } => self.statement(statement)?,
            Statement::Insert(insert) => {
                if let Some(source) = &mut insert.source {
                    self.query(source)?;
                }
                if let TableObject::TableQuery(query) = &mut insert.table {
                    self.query(query)?;
                }
            },
            Statement::CreateTable(create) => {
                if let Some(query) = &mut create.query {
                    self.query(query)?;
                }
            },
            Statement::Copy {
                source: sqlparser::ast::CopySource::Query(query),
                ..
            } => {
                self.query(query)?;
            },
            Statement::Delete(delete) => {
                let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) =
                    &mut delete.from;
                self.blocks.push(Block::default());
                for tbl in from.iter_mut().chain(delete.using.iter_mut().flatten()) {
                    self.table_with_joins(tbl)?;
                }
                self.exprs(&mut delete.selection)?;
                self.blocks.pop();
            },
            Statement::Merge(merge) => {
                self.blocks.push(Block::default());
                self.factor(&mut merge.table)?;
                self.factor(&mut merge.source)?;
                self.exprs(merge.on.as_mut())?;
                self.exprs(&mut merge.clauses)?;
                self.blocks.pop();
            },
            Statement::Update(update) => {
                self.blocks.push(Block::default());
                self.table_with_joins(&mut update.table)?;
                self.exprs(&mut update.assignments)?;
                self.exprs(&mut update.selection)?;
                self.blocks.pop();
            },
            _ => {},
        }
        Ok(())
    }

    /// Binds `query`, and returns its columns.
    fn query(&mut self, query: &mut Query) -> PolarsResult<Rc<LazyColumns>> {
        self.ctes.push(Ctes::new());
        if let Some(with) = &mut query.with {
            let order = match with.recursive {
                true => recursive_cte_order(with)?.0,
                false => (0..with.cte_tables.len()).collect(),
            };
            for idx in order {
                let cte = &mut with.cte_tables[idx];
                let name = cte.alias.name.value.clone();
                let columns = match cte.query.body.as_mut() {
                    // The recursive operand reads the columns of the other one.
                    SetExpr::SetOperation { left, right, .. }
                        if with.recursive && cte.query.with.is_none() =>
                    {
                        let columns = self.set_expr(left, None)?.renamed(Some(&cte.alias));
                        self.ctes
                            .last_mut()
                            .unwrap()
                            .push((name.clone(), columns.clone()));
                        self.set_expr(right, None)?;
                        self.ctes.last_mut().unwrap().pop();
                        columns
                    },
                    _ => self.query(&mut cte.query)?.renamed(Some(&cte.alias)),
                };
                self.ctes.last_mut().unwrap().push((name, columns));
            }
        }
        let columns = self.set_expr(&mut query.body, query.order_by.as_mut())?;
        self.own_exprs(&mut query.limit_clause, None)?;
        self.ctes.pop();
        Ok(columns)
    }

    fn set_expr(
        &mut self,
        body: &mut SetExpr,
        order_by: Option<&mut OrderBy>,
    ) -> PolarsResult<Rc<LazyColumns>> {
        let columns = match body {
            SetExpr::Select(select) => return self.select(select, order_by),
            SetExpr::Query(query) => self.query(query)?,
            SetExpr::SetOperation {
                left,
                right,
                set_quantifier,
                ..
            } => {
                let left = self.set_expr(left, None)?;
                let right = self.set_expr(right, None)?;
                match set_quantifier {
                    SetQuantifier::ByName
                    | SetQuantifier::AllByName
                    | SetQuantifier::DistinctByName => {
                        LazyColumns::new(Source::ByName(left, right))
                    },
                    _ => left,
                }
            },
            SetExpr::Values(values) => {
                self.own_exprs(&mut values.rows, None)?;
                LazyColumns::known(Columns::unknown())
            },
            SetExpr::Table(table) => {
                let parts = table.schema_name.iter().chain(&table.table_name);
                let name = ObjectName::from(parts.map(Ident::new).collect::<Vec<_>>());
                self.table(&name, None)
            },
            SetExpr::Insert(stmt)
            | SetExpr::Update(stmt)
            | SetExpr::Delete(stmt)
            | SetExpr::Merge(stmt) => {
                self.statement(stmt)?;
                LazyColumns::known(Columns::unknown())
            },
        };
        if let Some(order_by) = order_by {
            self.own_exprs(order_by, Some(&columns))?;
        }
        Ok(columns)
    }

    fn select(
        &mut self,
        select: &mut Select,
        order_by: Option<&mut OrderBy>,
    ) -> PolarsResult<Rc<LazyColumns>> {
        self.blocks.push(Block {
            declared: select_relations(select, self.spellings),
            ..Default::default()
        });
        for tbl in &mut select.from {
            self.table_with_joins(tbl)?;
        }
        self.exprs(&mut select.selection)?;
        for item in &mut select.projection {
            self.exprs(item)?;
            self.qualified_wildcard(item);
            let aliases = self.item_aliases(item);
            let items = &mut self.blocks.last_mut().unwrap().items;
            items.aliases.extend(aliases);
        }
        // HAVING reads a column of a query further out before an item without an alias.
        self.exprs(&mut select.having)?;
        let mut names: Vec<&mut SQLExpr> = Vec::new();
        if let GroupByExpr::Expressions(keys, _) = &mut select.group_by {
            // So does a GROUP BY key that is more than a name.
            for key in keys {
                if matches!(strip_nested(key), SQLExpr::Identifier(_)) {
                    names.push(key);
                } else {
                    self.exprs(key)?;
                }
            }
        }
        let items = &mut self.blocks.last_mut().unwrap().items;
        for item in &select.projection {
            if let SelectItem::UnnamedExpr(expr) = item {
                let name = sql_name(expr);
                items
                    .names
                    .extend(name.map(|name| name.value.as_str().into()));
                items.inferred.extend(names_read(expr));
            }
        }
        self.exprs(&mut select.distinct)?;
        for name in names {
            self.exprs(name)?;
        }
        self.exprs(&mut select.qualify)?;
        self.exprs(&mut select.named_window)?;
        if let Some(order_by) = order_by {
            self.exprs(order_by)?;
        }
        let from = self.blocks.pop().unwrap().from;
        Ok(LazyColumns::new(Source::Select(
            from,
            select.projection.clone(),
            select.flavor.clone(),
        )))
    }

    /// The names that `item` gives to columns: its alias, those of RENAME, or struct fields.
    fn item_aliases(&self, item: &SelectItem) -> Vec<PlSmallStr> {
        match item {
            SelectItem::ExprWithAlias { alias, .. } => vec![alias.value.as_str().into()],
            SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options) => {
                let fields = match item {
                    SelectItem::QualifiedWildcard(
                        SelectItemQualifiedWildcardKind::ObjectName(name),
                        _,
                    ) => self.wildcard_fields(self.from(), name),
                    _ => None,
                };
                let fields = fields
                    .iter()
                    .flat_map(|fields| fields.iter_names().cloned());
                let renamed = rename_items(options).iter();
                fields
                    .chain(renamed.map(|rename| rename.alias.value.as_str().into()))
                    .collect()
            },
            _ => Vec::new(),
        }
    }

    /// Adds the relations of `tbl` to the innermost block.
    fn table_with_joins(&mut self, tbl: &mut TableWithJoins) -> PolarsResult<()> {
        let start = self.from().relations.len();
        self.factor(&mut tbl.relation)?;
        for Join {
            relation,
            join_operator,
            ..
        } in &mut tbl.joins
        {
            let right = self.from().relations.len();
            self.factor(relation)?;
            self.add_keys(join_operator, start, right);
            self.exprs(join_operator)?;
            let (keep_left, keep_right) = join_keeps_inputs(join_operator);
            let relations = &mut self.from_mut().relations;
            if !keep_right {
                relations.truncate(right);
            }
            if !keep_left {
                relations.drain(start..right);
            }
        }
        Ok(())
    }

    /// Adds the keys that a join of the relations `start..right` with those from `right` merges.
    fn add_keys(&mut self, join_operator: &JoinOperator, start: usize, right: usize) {
        let (is_full, is_right, constraint) = match join_operator {
            JoinOperator::FullOuter(constraint) => (true, false, constraint),
            JoinOperator::Right(constraint) | JoinOperator::RightOuter(constraint) => {
                (false, true, constraint)
            },
            JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::AsOf { constraint, .. } => (false, false, constraint),
            _ => return,
        };
        let from = self.from();
        let names: Vec<PlSmallStr> = match constraint {
            JoinConstraint::Using(names) => names
                .iter()
                .filter_map(|name| Some(name.0.last()?.as_ident()?.value.as_str().into()))
                .collect(),
            JoinConstraint::Natural => {
                let has_column = |relations: &[Relation], name: &PlSmallStr| {
                    relations
                        .iter()
                        .any(|relation| self.columns(&relation.columns).named.contains_key(name))
                };
                let (left, right) = from.relations[start..].split_at(right - start);
                left.iter()
                    .flat_map(|relation| {
                        let columns = self.columns(&relation.columns);
                        columns.named.keys().cloned().collect::<Vec<_>>()
                    })
                    .filter(|name| has_column(right, name))
                    .collect()
            },
            _ => return,
        };
        let relation_of = |name: &PlSmallStr, relations: &[Relation]| match relations {
            [relation] => Some(relation.id),
            relations => relations
                .iter()
                .find(|relation| self.columns(&relation.columns).named.contains_key(name))
                .map(|relation| relation.id),
        };
        let mut keys = Vec::new();
        for name in names {
            let left_ids = match from.keys.get(&name) {
                Some(ids) => ids.clone(),
                None => relation_of(&name, &from.relations[start..right])
                    .into_iter()
                    .collect(),
            };
            let right_ids = relation_of(&name, &from.relations[right..]);
            let ids = match (is_full, is_right) {
                (true, _) => left_ids.into_iter().chain(right_ids).collect(),
                (_, true) => right_ids.into_iter().collect(),
                _ => left_ids,
            };
            keys.push((name, ids));
        }
        self.from_mut().keys.extend(keys);
    }

    /// Adds the relation of `factor` to the innermost block.
    fn factor(&mut self, factor: &mut TableFactor) -> PolarsResult<()> {
        let id = self.relation_count;
        self.relation_count += 1;
        let first_child = self.from().relations.len();
        let columns = match factor {
            TableFactor::Derived {
                subquery, alias, ..
            } => self.query(subquery)?.renamed(alias.as_ref()),
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                self.table_with_joins(table_with_joins)?;
                let Some(alias) = alias else {
                    return Ok(());
                };
                let from = self.from_mut();
                let relations = from.relations[first_child..].to_vec();
                for relation in &mut from.relations[first_child..] {
                    relation.hidden = true;
                }
                let items = FromItems {
                    relations,
                    keys: from.keys.clone(),
                };
                LazyColumns::new(Source::Join(items)).renamed(Some(alias))
            },
            TableFactor::Pivot { table, .. } | TableFactor::Unpivot { table, .. } => {
                self.factor(table)?;
                let source = self.from_mut().relations.split_off(first_child);
                let names = source.iter().filter_map(|relation| relation.name.clone());
                self.blocks.push(Block {
                    declared: names.collect(),
                    from: FromItems {
                        relations: source,
                        ..Default::default()
                    },
                    is_pivot: true,
                    ..Default::default()
                });
                let source = std::mem::replace(table.as_mut(), table_factor(&Ident::new(OUTER)));
                let bound = match factor {
                    // The other names are those of new columns.
                    TableFactor::Unpivot { columns, .. } => self.exprs(columns),
                    _ => self.exprs(factor),
                };
                self.blocks.pop();
                let (TableFactor::Pivot { table, .. } | TableFactor::Unpivot { table, .. }) =
                    factor
                else {
                    unreachable!()
                };
                **table = source;
                bound?;
                LazyColumns::new(Source::Table(Box::new(factor.clone())))
            },
            TableFactor::Table {
                name, args: None, ..
            } => {
                let name = name.clone();
                self.table(&name, Some(factor))
            },
            _ => {
                if matches!(factor, TableFactor::UNNEST { .. }) || series_call(factor).is_some() {
                    // The arguments read the FROM items before it, as a nested query does.
                    self.blocks.push(Block::default());
                    self.exprs(factor)?;
                    self.blocks.pop();
                }
                LazyColumns::new(Source::Table(Box::new(factor.clone())))
            },
        };
        let name = relation_name(factor).map(|name| name.spelled(factor, self.spellings));
        let can_alias = factor_alias(factor).is_some();
        let alias = (self.aliased.contains(&id) && can_alias).then(|| {
            let ident = Ident::new(format!("{ALIAS_PREFIX}{id}"));
            let alias = factor_alias(factor).unwrap();
            match alias {
                Some(alias) => alias.name = ident.clone(),
                None => {
                    *alias = Some(TableAlias {
                        explicit: true,
                        name: ident.clone(),
                        columns: Vec::new(),
                        at: None,
                    })
                },
            }
            ident
        });
        self.from_mut().relations.push(Relation {
            id,
            name,
            alias,
            can_alias,
            hidden: false,
            columns,
        });
        Ok(())
    }

    /// The columns of the CTE or table `name`, which `factor` reads.
    fn table(&mut self, name: &ObjectName, factor: Option<&TableFactor>) -> Rc<LazyColumns> {
        if let [part] = name.0.as_slice()
            && let Some(ident) = part.as_ident()
        {
            for ctes in self.ctes.iter().rev() {
                let exact = ctes.iter().rev().find(|(cte, _)| *cte == ident.value);
                let ignoring_case = || {
                    ctes.iter()
                        .rev()
                        .find(|(cte, _)| cte.eq_ignore_ascii_case(&ident.value))
                };
                if let Some((_, columns)) = exact.or_else(ignoring_case) {
                    return columns.clone();
                }
            }
        }
        if let Some(columns) = self.tables.get(name) {
            return columns.clone();
        }
        let source = match factor {
            Some(factor) => {
                let mut factor = factor.clone();
                if let Some(alias) = factor_alias(&mut factor) {
                    *alias = None;
                }
                Source::Table(Box::new(factor))
            },
            None => Source::Named(name.clone()),
        };
        let columns = LazyColumns::new(source);
        self.tables.insert(name.clone(), columns.clone());
        columns
    }

    fn from(&self) -> &FromItems {
        &self.blocks.last().unwrap().from
    }

    fn from_mut(&mut self) -> &mut FromItems {
        &mut self.blocks.last_mut().unwrap().from
    }

    /// Binds the expressions of `node`, a clause of the innermost block.
    fn exprs(&mut self, node: &mut impl VisitMut) -> PolarsResult<()> {
        match dyn_visit::visit_mut(
            node,
            &mut ExprBinder {
                binder: self,
                query_depth: 0,
            },
        ) {
            ControlFlow::Break(err) => Err(err),
            ControlFlow::Continue(()) => Ok(()),
        }
    }

    /// Binds `node`, a clause that reads `columns` and no relation.
    fn own_exprs(
        &mut self,
        node: &mut (impl Visit + VisitMut),
        columns: Option<&LazyColumns>,
    ) -> PolarsResult<()> {
        let mut items = Items::default();
        if let Some(columns) = columns
            && dyn_visit::visit_expressions(node, |e| match is_subquery_expr(e) {
                true => ControlFlow::Break(()),
                false => ControlFlow::Continue(()),
            })
            .is_break()
        {
            items.aliases = self.columns(columns).named.keys().cloned().collect();
        }
        self.blocks.push(Block {
            own_columns: true,
            items,
            ..Default::default()
        });
        let result = self.exprs(node);
        self.blocks.pop();
        result
    }

    fn columns(&self, columns: &LazyColumns) -> Rc<Columns> {
        if let Some(columns) = columns.columns.get() {
            return columns.clone();
        }
        let schema_of = |table: PolarsResult<(String, LazyFrame)>, ctx: &mut SQLContext| {
            table
                .and_then(|(_, mut frame)| ctx.get_frame_schema(&mut frame))
                .map_or_else(
                    // The planner reports the error.
                    |_| Columns::unknown(),
                    |schema| Columns::from_schema(&schema),
                )
        };
        let found = match &columns.source {
            Source::Known => unreachable!("known columns are set"),
            Source::Table(factor) => {
                let mut ctx = self.ctx.borrow_mut();
                let table = ctx.get_table(factor);
                schema_of(table, &mut ctx)
            },
            Source::Named(name) => {
                let mut ctx = self.ctx.borrow_mut();
                let table = ctx.get_named_table(name);
                schema_of(table, &mut ctx)
            },
            Source::Select(from, items, SelectFlavor::FromFirstNoSelect) if items.is_empty() => {
                self.wildcard_columns(from)
            },
            Source::Select(from, items, _) => self.select_columns(from, items),
            Source::Join(from) => self.wildcard_columns(from),
            Source::ByName(left, right) => {
                let mut found = Columns::default();
                found.extend(&self.columns(left));
                let right = self.columns(right);
                for (name, dtype) in &right.named {
                    found
                        .named
                        .entry(name.clone())
                        .or_insert_with(|| dtype.clone());
                }
                found.add_unnamed(&right);
                found
            },
        };
        columns.columns.get_or_init(|| Rc::new(found)).clone()
    }

    /// The columns of `*`.
    fn wildcard_columns(&self, from: &FromItems) -> Columns {
        let mut found = Columns::default();
        for relation in from.relations.iter().filter(|relation| !relation.hidden) {
            let columns = self.columns(&relation.columns);
            for (name, dtype) in &columns.named {
                if !found.named.contains_key(name) {
                    found.add(name.clone(), dtype.clone());
                } else if !from.keys.contains_key(name)
                    && let Some(relation) = &relation.name
                {
                    let name = format_pl_smallstr!("{name}:{}", relation.key());
                    found.add(name, dtype.clone());
                }
            }
            found.add_unnamed(&columns);
        }
        found
    }

    fn select_columns(&self, from: &FromItems, items: &[SelectItem]) -> Columns {
        let mut found = Columns::default();
        for item in items {
            match item {
                SelectItem::ExprWithAlias { expr, alias } => {
                    found.add(alias.value.as_str().into(), self.column_dtype(from, expr))
                },
                SelectItem::UnnamedExpr(expr) if has_column_selector(expr) => found.unknown = true,
                SelectItem::UnnamedExpr(expr) => {
                    let name = sql_name(expr);
                    if let Some(name) = name {
                        found.add(name.value.as_str().into(), self.column_dtype(from, expr));
                    }
                    if name.is_none() || column_item_name(expr).is_none() {
                        found.unnamed = true;
                        found.inferred.extend(names_read(expr));
                    }
                },
                SelectItem::Wildcard(options) => {
                    found.extend(&with_options(self.wildcard_columns(from), options));
                },
                SelectItem::QualifiedWildcard(
                    SelectItemQualifiedWildcardKind::ObjectName(name),
                    options,
                ) => match relation_of_wildcard(from, name) {
                    Some(relation) => {
                        let mut columns = Columns::default();
                        columns.extend(&self.columns(&relation.columns));
                        found.extend(&with_options(columns, options));
                    },
                    None => match self.wildcard_fields(from, name) {
                        Some(fields) => {
                            for (name, dtype) in fields.iter() {
                                found.add(name.clone(), Some(dtype.clone()));
                            }
                        },
                        None => found.unknown = true,
                    },
                },
                _ => found.unknown = true,
            }
        }
        found
    }

    /// The fields that `name.*` selects, if `name` is a struct column of `from`.
    fn wildcard_fields(&self, from: &FromItems, name: &ObjectName) -> Option<Arc<Schema>> {
        if relation_of_wildcard(from, name).is_some() {
            return None;
        }
        let parts = name.0.iter().filter_map(ObjectNamePart::as_ident).cloned();
        match self.column_dtype(from, &SQLExpr::CompoundIdentifier(parts.collect()))? {
            DataType::Struct(fields) => Some(fields),
            _ => None,
        }
    }

    /// The dtype of `expr`, if it is a column of `from` or a field of one, and it is known.
    fn column_dtype(&self, from: &FromItems, expr: &SQLExpr) -> Option<DataType> {
        let all = || from.relations.iter().collect::<Vec<_>>();
        let (relations, path) = match strip_nested(expr) {
            SQLExpr::Identifier(name) => (all(), std::slice::from_ref(name)),
            SQLExpr::CompoundIdentifier(parts) => match match_relations(from, parts, true) {
                Some((relations, len)) => (relations, &parts[len..]),
                None => (all(), parts.as_slice()),
            },
            _ => return None,
        };
        let (name, fields) = path.split_first()?;
        let mut dtype = relations.into_iter().find_map(|relation| {
            let columns = self.columns(&relation.columns);
            columns.named.get(name.value.as_str()).cloned()
        })??;
        for name in fields {
            let DataType::Struct(fields) = dtype else {
                return None;
            };
            dtype = fields.get(name.value.as_str())?.clone();
        }
        Some(dtype)
    }

    /// The relations of `block` that have the column `name`.
    fn find_column(&self, block: &Block, name: &str) -> Found {
        let from = &block.from;
        let has_column_named = |relation: &Relation, name: &str| {
            !relation.hidden && self.columns(&relation.columns).named.contains_key(name)
        };
        let has_column = |relation: &&Relation| has_column_named(relation, name);
        let mut relations: Vec<Relation> =
            from.relations.iter().filter(has_column).cloned().collect();
        if relations.len() > 1
            && let Some(ids) = from.keys.get(name)
        {
            let mut key: Vec<Relation> = ids
                .iter()
                .filter_map(|id| relations.iter().find(|relation| relation.id == *id))
                .cloned()
                .collect();
            return match key.len() {
                0 => Found::Several(relations),
                1 => Found::One(key.pop().unwrap()),
                _ => Found::Key(key),
            };
        }
        match relations.len() {
            0 => {
                let mut relations = from.relations.iter().enumerate();
                let suffixed = relations.find_map(|(i, relation)| {
                    let column = suffixed_column(name, relation)?;
                    if from.keys.contains_key(column) {
                        return None;
                    }
                    let is_second = || {
                        let mut before = from.relations[..i].iter();
                        before.any(|relation| has_column_named(relation, column))
                    };
                    (has_column_named(relation, column) && is_second())
                        .then(|| (relation.clone(), column.into()))
                });
                match suffixed {
                    Some((relation, column)) => Found::Suffixed(relation, column),
                    None => Found::None,
                }
            },
            1 => Found::One(relations.pop().unwrap()),
            _ => Found::Several(relations),
        }
    }

    /// The bound form of the bare name `ident`, or `None` to leave it as it is. `qualify` also
    /// qualifies a column of the innermost block.
    fn bind_name(&mut self, ident: &Ident, qualify: bool) -> PolarsResult<Option<SQLExpr>> {
        let name = ident.value.as_str();
        let innermost = self.blocks.len() - 1;
        if self.blocks[innermost].own_columns || (innermost == 0 && !qualify) {
            return Ok(None);
        }
        for depth in (0..self.blocks.len()).rev() {
            let block = &self.blocks[depth];
            let is_own = depth == innermost;
            let found = self.find_column(block, name);
            if is_own && !matches!(found, Found::None) && !qualify {
                return Ok(None);
            }
            match found {
                Found::One(relation) => {
                    return Ok(self.outer_column(depth, &relation, std::slice::from_ref(ident)));
                },
                Found::Suffixed(relation, column) => {
                    let column = Ident::with_quote('"', column);
                    return Ok(self.outer_column(depth, &relation, &[column]));
                },
                Found::Key(relations) => {
                    let columns: Option<Vec<FunctionArg>> = relations
                        .iter()
                        .map(|relation| {
                            self.outer_column(depth, relation, std::slice::from_ref(ident))
                        })
                        .map(|column| Some(FunctionArg::Unnamed(FunctionArgExpr::Expr(column?))))
                        .collect();
                    return Ok(
                        columns.map(|args| SQLExpr::Function(sql_function("COALESCE", args)))
                    );
                },
                // The planner reports an ambiguous name of the block itself.
                Found::Several(_) if is_own => return Ok(None),
                Found::Several(relations) => {
                    let names = relations
                        .iter()
                        .filter_map(|relation| Some(relation.name.as_ref()?.parts().to_vec()));
                    return Err(ambiguous_column_err(name, names.collect()));
                },
                Found::None => {},
            }
            if block.items.has(name) {
                return Ok((!is_own).then(|| outer_name(ident)));
            }
            if self.is_unknown(block) {
                return Ok(None);
            }
        }
        // A name that only Polars gives, or that is not known here.
        for exact in [true, false] {
            for depth in (0..self.blocks.len()).rev() {
                let block = &self.blocks[depth];
                let is_own = depth == innermost;
                let mut relations = Vec::new();
                for relation in &block.from.relations {
                    let columns = self.columns(&relation.columns);
                    let may_have = if exact {
                        columns.inferred.contains(name)
                    } else {
                        columns.unnamed
                    };
                    if may_have && !relation.hidden {
                        relations.push(relation.clone());
                    }
                }
                if is_own && (!relations.is_empty() || block.items.inferred.contains(name)) {
                    return Ok(None);
                }
                if let [relation] = relations.as_slice() {
                    return Ok(self.outer_column(depth, relation, std::slice::from_ref(ident)));
                }
            }
        }
        Ok(None)
    }

    /// The bound form of the qualified name `parts`, or `None` to leave it as it is. `qualify`
    /// also qualifies a path into a struct column of the innermost block.
    fn bind_qualified(&mut self, parts: &[Ident], qualify: bool) -> Option<SQLExpr> {
        let innermost = self.blocks.len() - 1;
        let is_pivot = self.blocks[innermost].is_pivot;
        let is_nested = innermost > is_pivot as usize;
        // The fields of a column of the block.
        let own_path = |parts: &[Ident]| match parts {
            _ if !is_nested => None,
            [column] => Some(SQLExpr::Identifier(column.clone())),
            [column, fields @ ..] => {
                Some(field_access(SQLExpr::Identifier(column.clone()), fields))
            },
            [] => None,
        };
        if self.blocks[innermost].own_columns {
            return own_path(parts);
        }
        let root = parts[0].value.as_str();
        for depth in (0..self.blocks.len()).rev() {
            let block = &self.blocks[depth];
            let is_own = depth == innermost;
            if let Some((relations, len)) = match_relations(&block.from, parts, is_own) {
                // The planner reports an ambiguous qualifier.
                let [relation] = relations.as_slice() else {
                    return None;
                };
                // Its source is no relation of the query around it.
                if is_own && is_pivot {
                    return own_path(&parts[len..]);
                }
                let relation = (*relation).clone();
                let is_hidden = !is_own && self.is_hidden(depth, &parts[..len + 1]);
                return if relation.alias.is_some() || is_hidden {
                    self.outer_column(depth, &relation, &parts[len..])
                } else {
                    None
                };
            }
            let relation = match self.find_column(block, root) {
                Found::None => {
                    let is_item = block.items.has(root);
                    if (is_item || self.is_unknown(block)) && !self.is_relation(depth, parts) {
                        return match (is_item, is_own) {
                            (false, _) => None,
                            (true, true) => own_path(parts),
                            (true, false) => Some(field_access(outer_name(&parts[0]), &parts[1..])),
                        };
                    }
                    continue;
                },
                Found::One(relation) => relation,
                Found::Suffixed(..) | Found::Key(_) | Found::Several(_) if is_own => return None,
                Found::Suffixed(..) | Found::Key(_) | Found::Several(_) => continue,
            };
            // Only a struct column has fields.
            let columns = self.columns(&relation.columns);
            let is_struct = match columns.named.get(root) {
                Some(Some(dtype)) => dtype.is_struct(),
                _ => !self.is_relation(depth, parts),
            };
            if !is_struct {
                continue;
            }
            return if is_own && !qualify {
                own_path(parts)
            } else {
                self.outer_column(depth, &relation, parts)
            };
        }
        None
    }

    /// Whether `parts` is qualified by a relation of a block around the one at `depth`.
    fn is_relation(&self, depth: usize, parts: &[Ident]) -> bool {
        self.blocks[..depth]
            .iter()
            .any(|block| match_relations(&block.from, parts, false).is_some())
    }

    /// Whether a block inside of the one at `depth` has a relation that the qualified name
    /// `parts` reads.
    fn is_hidden(&self, depth: usize, parts: &[Ident]) -> bool {
        self.blocks[depth + 1..]
            .iter()
            .any(|block| match_qualifier(parts, block.declared.iter()).is_some())
    }

    /// Whether `block` has columns that are not known.
    fn is_unknown(&self, block: &Block) -> bool {
        block
            .from
            .relations
            .iter()
            .any(|relation| self.columns(&relation.columns).unknown)
    }

    /// `column` (a column, or a field of one) of `relation`, a relation of the block at `depth`.
    /// `None` if it can't be told apart from the columns of the blocks in between.
    fn outer_column(
        &mut self,
        depth: usize,
        relation: &Relation,
        column: &[Ident],
    ) -> Option<SQLExpr> {
        if let Some(bound) = relation.column(column) {
            let SQLExpr::CompoundIdentifier(parts) = &bound else {
                unreachable!()
            };
            let qualified = &parts[..parts.len() - column.len() + 1];
            let is_unique = matches!(
                match_relations(&self.blocks[depth].from, qualified, true),
                Some((relations, _)) if relations.len() == 1
            );
            if relation.alias.is_some() || (is_unique && !self.is_hidden(depth, qualified)) {
                return Some(bound);
            }
        }
        if !relation.can_alias {
            return match column {
                [column] => Some(outer_name(column)),
                [column, fields @ ..] => Some(field_access(outer_name(column), fields)),
                [] => None,
            };
        }
        if self.aliased.insert(relation.id) {
            self.aliases_missing = true;
        }
        None
    }

    /// Writes the alias that the binder gave to the relation of `item`, if it is a wildcard.
    fn qualified_wildcard(&self, item: &mut SelectItem) {
        if let SelectItem::QualifiedWildcard(SelectItemQualifiedWildcardKind::ObjectName(name), _) =
            item
        {
            self.object_name(name);
        }
    }

    fn object_name(&self, name: &mut ObjectName) {
        if let Some(relation) = relation_of_wildcard(self.from(), name)
            && let Some(alias) = &relation.alias
        {
            *name = ObjectName::from(vec![alias.clone()]);
        }
    }
}

/// Binds the names in the expressions of a clause, and the queries nested in them.
struct ExprBinder<'a, 'b> {
    binder: &'a mut Binder<'b>,
    query_depth: usize,
}

impl VisitorMut for ExprBinder<'_, '_> {
    type Break = PolarsError;

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<PolarsError> {
        if self.query_depth == 0
            && let Err(err) = self.binder.query(query)
        {
            return ControlFlow::Break(err);
        }
        self.query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<PolarsError> {
        self.query_depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<PolarsError> {
        if self.query_depth > 0 {
            return ControlFlow::Continue(());
        }
        match expr {
            // The planner moves the left operand into the subquery.
            SQLExpr::AnyOp { left, right, .. } | SQLExpr::AllOp { left, right, .. }
                if matches!(**right, SQLExpr::Subquery(_)) =>
            {
                let mut qualify = QualifyNames {
                    binder: self.binder,
                    query_depth: 0,
                };
                dyn_visit::visit_mut(left.as_mut(), &mut qualify)?;
            },
            SQLExpr::Function(function) => {
                if let FunctionArguments::List(list) = &mut function.args {
                    for arg in &mut list.args {
                        if let FunctionArg::Unnamed(FunctionArgExpr::QualifiedWildcard(name)) = arg
                        {
                            self.binder.object_name(name);
                        }
                    }
                }
            },
            _ => {},
        }
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<PolarsError> {
        if self.query_depth > 0 {
            return ControlFlow::Continue(());
        }
        bind_expr(self.binder, expr, false)
    }
}

/// Qualifies the names outside of nested queries.
struct QualifyNames<'a, 'b> {
    binder: &'a mut Binder<'b>,
    query_depth: usize,
}

impl VisitorMut for QualifyNames<'_, '_> {
    type Break = PolarsError;

    fn pre_visit_query(&mut self, _query: &mut Query) -> ControlFlow<PolarsError> {
        self.query_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<PolarsError> {
        self.query_depth -= 1;
        ControlFlow::Continue(())
    }

    fn post_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<PolarsError> {
        if self.query_depth > 0 {
            return ControlFlow::Continue(());
        }
        bind_expr(self.binder, expr, true)
    }
}

fn bind_expr(binder: &mut Binder, expr: &mut SQLExpr, qualify: bool) -> ControlFlow<PolarsError> {
    let bound = match expr {
        SQLExpr::Identifier(ident) => binder.bind_name(ident, qualify),
        SQLExpr::CompoundIdentifier(parts) => Ok(binder.bind_qualified(parts, qualify)),
        _ => Ok(None),
    };
    match bound {
        Ok(Some(bound)) => *expr = bound,
        Ok(None) => {},
        Err(err) => return ControlFlow::Break(err),
    }
    ControlFlow::Continue(())
}

/// The relations of `from` that qualify `parts` (see `match_qualifier`). `all` includes those
/// that the alias of a join hides.
fn match_relations<'a>(
    from: &'a FromItems,
    parts: &[Ident],
    all: bool,
) -> Option<(Vec<&'a Relation>, usize)> {
    let relations = || {
        from.relations
            .iter()
            .filter(move |relation| all || !relation.hidden)
    };
    if let Some(relation) =
        relations().find(|relation| relation.alias.as_ref() == Some(&parts[0]) && parts.len() > 1)
    {
        return Some((vec![relation], 1));
    }
    let names = relations().filter_map(|relation| relation.name.as_ref());
    let (matches, len) = match_qualifier(parts, names)?;
    let relations = relations()
        .filter(|relation| {
            let name = relation.name.as_ref();
            name.is_some_and(|name| matches.iter().any(|m| std::ptr::eq(*m, name)))
        })
        .collect();
    Some((relations, len))
}

/// `name` as a column of the rows of a query further out that no relation there has, such as a
/// SELECT item.
fn outer_name(name: &Ident) -> SQLExpr {
    SQLExpr::CompoundIdentifier(vec![Ident::new(OUTER), name.clone()])
}

/// Whether `name` is an alias that the binder gave to a relation.
pub(crate) fn is_bound_relation(name: &Ident) -> bool {
    name.value.starts_with(ALIAS_PREFIX)
}

/// The column `x` of the name that [`outer_name`] makes of `x`.
pub(crate) fn read_outer_name(parts: &[Ident]) -> Option<&Ident> {
    match parts {
        [qualifier, name] if qualifier.value == OUTER => Some(name),
        _ => None,
    }
}

/// `k` if `name` is `k:relation`.
fn suffixed_column<'a>(name: &'a str, relation: &Relation) -> Option<&'a str> {
    if !name.contains(':') {
        return None;
    }
    let relation = relation.name.as_ref()?.key();
    name.strip_suffix(relation.as_str())?.strip_suffix(':')
}

fn relation_of_wildcard<'a>(from: &'a FromItems, name: &ObjectName) -> Option<&'a Relation> {
    let parts = name.0.iter().filter_map(ObjectNamePart::as_ident).cloned();
    let parts: Vec<Ident> = parts.chain([Ident::new("*")]).collect();
    match match_relations(from, &parts, true)? {
        (relations, len) if len + 1 == parts.len() => relations.first().copied(),
        _ => None,
    }
}

/// `columns` of a wildcard with `options`.
fn with_options(mut columns: Columns, options: &WildcardAdditionalOptions) -> Columns {
    let last = |name: &ObjectName| {
        let ident = name.0.last().and_then(ObjectNamePart::as_ident);
        ident.map(|ident| ident.value.clone())
    };
    let mut excluded: Vec<String> = match &options.opt_exclude {
        Some(ExcludeSelectItem::Single(name)) => last(name).into_iter().collect(),
        Some(ExcludeSelectItem::Multiple(names)) => names.iter().filter_map(last).collect(),
        None => Vec::new(),
    };
    if let Some(except) = &options.opt_except {
        excluded.push(except.first_element.value.clone());
        excluded.extend(except.additional_elements.iter().map(|e| e.value.clone()));
    }
    for name in &excluded {
        columns.named.shift_remove(name.as_str());
    }
    if options.opt_ilike.is_some() {
        return Columns::unknown();
    }
    for replaced in options
        .opt_replace
        .iter()
        .flat_map(|replace| &replace.items)
    {
        if let Some(dtype) = columns.named.get_mut(replaced.column_name.value.as_str()) {
            *dtype = None;
        }
    }
    for rename in rename_items(options) {
        if let Some(dtype) = columns.named.shift_remove(rename.ident.value.as_str()) {
            columns.add(rename.alias.value.as_str().into(), dtype);
        }
    }
    columns
}

/// The name of the column that SQL names `expr`, a SELECT item without an alias, after.
pub(crate) fn sql_name(expr: &SQLExpr) -> Option<&Ident> {
    match expr {
        SQLExpr::Nested(expr) | SQLExpr::Cast { expr, .. } | SQLExpr::Collate { expr, .. } => {
            sql_name(expr)
        },
        SQLExpr::Case {
            else_result: Some(expr),
            ..
        } => sql_name(expr),
        SQLExpr::Subquery(query) => match query.body.as_select()?.projection.as_slice() {
            [SelectItem::ExprWithAlias { alias, .. }] => Some(alias),
            [SelectItem::UnnamedExpr(expr)] => sql_name(expr),
            _ => None,
        },
        expr => column_item_name(expr),
    }
}

/// The names of the columns and fields that `expr`, a SELECT item without an alias, reads. Polars
/// names the item after one of them.
fn names_read(expr: &SQLExpr) -> Vec<PlSmallStr> {
    let mut names = Vec::new();
    let _ = dyn_visit::visit_expressions(expr, |e| {
        let name = match e {
            SQLExpr::Identifier(ident) => Some(ident),
            SQLExpr::CompoundIdentifier(parts) => parts.last(),
            _ => None,
        };
        names.extend(name.map(|name| PlSmallStr::from(name.value.as_str())));
        ControlFlow::<()>::Continue(())
    });
    names
}

/// The alias of `factor`, if the binder can set it: one of `UNNEST` or a series also names the
/// column.
fn factor_alias(factor: &mut TableFactor) -> Option<&mut Option<TableAlias>> {
    if series_call(factor).is_some() {
        return None;
    }
    match factor {
        TableFactor::Table { alias, .. }
        | TableFactor::Derived { alias, .. }
        | TableFactor::Pivot { alias, .. }
        | TableFactor::Unpivot { alias, .. } => Some(alias),
        TableFactor::NestedJoin { alias, .. } if alias.is_some() => Some(alias),
        _ => None,
    }
}
