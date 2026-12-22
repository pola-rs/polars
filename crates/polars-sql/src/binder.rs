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
//! A path `x.f` that no relation `x` qualifies reads the struct columns `x` in that order too, but
//! a SELECT item `x` after the columns of the queries around it.
//!
//! A name that is none of these is left to the planner, which reports it.
use std::cell::{OnceCell, RefCell};
use std::hash::{BuildHasher, RandomState};
use std::ops::ControlFlow;
use std::rc::Rc;
use std::sync::{Arc, LazyLock};

use polars_core::prelude::*;
use polars_lazy::prelude::LazyFrame;
use polars_utils::format_pl_smallstr;
use sqlparser::ast::helpers::attached_token::AttachedToken;
use sqlparser::ast::{
    Cte as SQLCte, Distinct, Expr as SQLExpr, ExprWithAlias, FromTable, FunctionArg,
    FunctionArgExpr, FunctionArguments, GroupByExpr, Ident, Join, JoinConstraint, JoinOperator,
    ObjectName, ObjectNamePart, OrderBy, OrderByExpr, OrderByKind, PivotValueSource, Query, Select,
    SelectFlavor, SelectItem, SelectItemQualifiedWildcardKind, SetExpr, SetOperator, SetQuantifier,
    Statement, TableAlias, TableFactor, TableObject, TableWithJoins, Value as SQLValue, Visit,
    VisitMut, Visitor, VisitorMut, WildcardAdditionalOptions, With,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;

use crate::catalog::CatalogSpellings;
use crate::context::{
    RelationName, excluded_names, ilike_pattern, join_keeps_inputs, match_qualifier,
    recursive_cte_order, relation_name, rename_items, wildcard_parts,
};
use crate::lambda::field_access;
use crate::lateral::{series_call, table_factor};
use crate::sql_expr::to_sql_interface_err;
use crate::sql_visitors::{
    ambiguous_column_err, contains_subquery, is_subquery_expr, referenced_ctes, selects_columns,
};
use crate::subquery::{
    Declared, column_item_name, output_name, select_relations, sql_name, strip_nested,
};
use crate::subquery_pull_up::{query_of, select_values, sql_function};
use crate::{SQLContext, dyn_visit};

/// `name` with a part that is random for each process, so that a statement can't have the same
/// name.
pub(crate) fn internal_name(name: &str) -> String {
    static TOKEN: LazyLock<u64> = LazyLock::new(|| RandomState::new().hash_one(0));
    format!("{name}_{:016x}", *TOKEN)
}

/// The qualifier of a column that no relation has (see [`Binder::outer_name`]).
static OUTER: LazyLock<String> = LazyLock::new(|| internal_name("__POLARS_OUTER"));

/// The prefix of the aliases that the binder gives to relations.
static ALIAS_PREFIX: LazyLock<String> = LazyLock::new(|| internal_name("__POLARS_FROM"));

impl SQLContext {
    /// `stmt` with the columns bound that its nested queries read from the queries around them,
    /// or `None` if they read none.
    pub(crate) fn bind_statement(&mut self, stmt: &Statement) -> PolarsResult<Option<Statement>> {
        // A statement that writes a table may plan its views with other tables than those of now.
        let share_views = matches!(stmt, Statement::Query(_));
        self.bind(stmt, share_views, |binder, stmt| binder.statement(stmt))
    }

    /// As [`Self::bind_statement`], for a query on its own.
    pub(crate) fn bind_query(&mut self, query: &Query) -> PolarsResult<Option<Query>> {
        self.bind(query, true, |binder, query| {
            binder.query(query)?;
            Ok(())
        })
    }

    /// As [`Self::bind_statement`], for an expression on its own.
    pub(crate) fn bind_item(&mut self, item: &SelectItem) -> PolarsResult<Option<SelectItem>> {
        self.bind(item, true, |binder, item| binder.own_exprs(item, None))
    }

    fn bind<T: Clone + Visit>(
        &mut self,
        node: &T,
        share_views: bool,
        bind: impl Fn(&mut Binder, &mut T) -> PolarsResult<()>,
    ) -> PolarsResult<Option<T>> {
        if !reads_other_queries(node) {
            return Ok(None);
        }
        // The planner converts the same tables, and finds them in the arenas.
        let mut ctx = self.isolated();
        if !share_views {
            ctx.view_frames = Default::default();
        }
        std::mem::swap(&mut self.lp_arena, &mut ctx.lp_arena);
        std::mem::swap(&mut self.expr_arena, &mut ctx.expr_arena);
        let mut binder = Binder {
            ctx: RefCell::new(ctx),
            spellings: self.catalog_spellings(),
            blocks: Vec::new(),
            ctes: None,
            tables: PlHashMap::new(),
            relation_count: 0,
            aliased: PlHashSet::new(),
        };
        // A relation that turns out to need an alias gets it the next time around.
        let bound = loop {
            let mut bound = node.clone();
            binder.relation_count = 0;
            let aliased = binder.aliased.len();
            let result = bind(&mut binder, &mut bound);
            if result.is_err() || binder.aliased.len() == aliased {
                break result.map(|()| Some(bound));
            }
        };
        let mut ctx = binder.ctx.into_inner();
        std::mem::swap(&mut self.lp_arena, &mut ctx.lp_arena);
        std::mem::swap(&mut self.expr_arena, &mut ctx.expr_arena);
        bound
    }
}

fn reads_columns(node: &impl Visit) -> bool {
    dyn_visit::visit_expressions(node, |expr| match expr {
        SQLExpr::Identifier(_) | SQLExpr::CompoundIdentifier(_) => ControlFlow::Break(()),
        _ => ControlFlow::Continue(()),
    })
    .is_break()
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
                        factor => {
                            !(first && i == 0)
                                && series_call(factor).is_some()
                                && reads_columns(factor)
                        },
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

/// The dtype of a column whose dtype is not known.
const UNKNOWN: DataType = DataType::Unknown(UnknownKind::Any);

/// The columns of a relation or query. A name is either given by SQL, or only by Polars. Only the
/// first kind hides a column of a query further out.
#[derive(Clone, Default)]
struct Columns {
    /// The columns with a name that SQL gives. A dtype that is not known is `Unknown`.
    named: Arc<Schema>,
    /// The names that Polars may give to the other columns. `None` if SQL names all columns, empty
    /// if there are others but their names are not known.
    unnamed: Option<PlHashSet<PlSmallStr>>,
    certainty: Certainty,
}

/// How sure it is that a query has the columns that its SQL lists.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
enum Certainty {
    #[default]
    Exact,
    /// The planner may name some of them in another way.
    Names,
    /// There may be other columns.
    Incomplete,
}

impl Columns {
    fn from_schema(named: Arc<Schema>) -> Self {
        Self {
            named,
            ..Default::default()
        }
    }

    /// Columns with these names, whose dtypes are not known.
    fn from_names(names: impl IntoIterator<Item = PlSmallStr>) -> Self {
        let named: Schema = names.into_iter().map(|name| (name, UNKNOWN)).collect();
        Self::from_schema(Arc::new(named))
    }

    /// The `count` columns of a VALUES.
    fn values(count: usize) -> Self {
        Self {
            unnamed: (count > 0).then(|| {
                (0..count)
                    .map(|i| format_pl_smallstr!("column_{i}"))
                    .collect()
            }),
            ..Default::default()
        }
    }

    /// The columns `schema`, where `listed` is what the query tells about them. A name that it
    /// doesn't list is one that only Polars gives.
    fn from_planned(schema: Arc<Schema>, listed: &Self) -> Self {
        let is_named = |name: &PlSmallStr| {
            listed.named.contains(name) || (listed.is_incomplete() && !listed.may_be_unnamed(name))
        };
        let unnamed: PlHashSet<PlSmallStr> = schema
            .iter_names_cloned()
            .filter(|name| !is_named(name))
            .collect();
        let mut found = Self::from_schema(schema);
        if !unnamed.is_empty() {
            Arc::make_mut(&mut found.named).retain(|name, _| !unnamed.contains(name));
            found.unnamed = Some(unnamed);
        }
        found
    }

    fn unknown() -> Self {
        Self {
            certainty: Certainty::Incomplete,
            ..Default::default()
        }
    }

    fn is_incomplete(&self) -> bool {
        self.certainty == Certainty::Incomplete
    }

    /// Whether `name` may be the name that Polars gives to a column without one.
    fn may_be_unnamed(&self, name: &str) -> bool {
        self.unnamed
            .as_ref()
            .is_some_and(|names| names.contains(name))
    }

    /// Lowers the certainty to at most `certainty`.
    fn doubt(&mut self, certainty: Certainty) {
        self.certainty = self.certainty.max(certainty);
    }

    fn add_unnamed(&mut self, names: impl IntoIterator<Item = PlSmallStr>) {
        self.unnamed.get_or_insert_default().extend(names);
    }

    /// Adds a column. The second `k` of a SELECT is named `k:1`.
    fn add(&mut self, mut name: PlSmallStr, dtype: DataType) {
        if self.named.contains(&name) {
            self.doubt(Certainty::Names);
            name = (1..)
                .map(|n| format_pl_smallstr!("{name}:{n}"))
                .find(|name| !self.named.contains(name))
                .unwrap();
        }
        Arc::make_mut(&mut self.named).with_column(name, dtype);
    }

    /// Adds what is known of `other`, except for its named columns.
    fn extend_unnamed(&mut self, other: &Self) {
        if let Some(names) = &other.unnamed {
            self.add_unnamed(names.iter().cloned());
        }
        self.doubt(other.certainty);
    }

    fn extend(&mut self, other: &Self) {
        if self.named.is_empty() {
            self.named = other.named.clone();
        } else {
            for (name, dtype) in other.named.iter() {
                self.add(name.clone(), dtype.clone());
            }
        }
        self.extend_unnamed(other);
    }
}

/// Columns that are found when they are first asked for.
struct LazyColumns {
    source: Source,
    /// The names that an alias gives them.
    names: Vec<PlSmallStr>,
    planned: Option<Planned>,
    columns: OnceCell<Rc<Columns>>,
}

/// A FROM item that the planner can tell the columns of, where the query itself doesn't.
struct Planned {
    /// The relations of the queries around it that it may read have a lower id.
    id: usize,
    ctes: Ctes,
    /// The FROM items before it, which it may read, and the item.
    factors: Vec<Rc<TableFactor>>,
    name: Option<ObjectName>,
    schema: OnceCell<Option<Arc<Schema>>>,
    /// The schema of an item that reads the queries around it.
    correlated_schema: OnceCell<Option<Arc<Schema>>>,
}

impl Planned {
    fn new(id: usize, ctes: Ctes, factors: Vec<Rc<TableFactor>>, name: Option<ObjectName>) -> Self {
        Self {
            id,
            ctes,
            factors,
            name,
            schema: OnceCell::new(),
            correlated_schema: OnceCell::new(),
        }
    }
}

enum Source {
    Known(Rc<Columns>),
    /// Columns that only the planner knows.
    Unknown,
    /// The columns of a derived table or CTE, whose alias may rename them.
    Query(Rc<LazyColumns>),
    /// A FROM item that reads no other query.
    Table(Box<TableFactor>),
    /// The table of `TABLE t`.
    Named(ObjectName),
    /// The FROM items, the SELECT items over them, and the CTEs that they read.
    Select(FromItems, Vec<SelectItem>, Ctes),
    /// The FROM items of `*`, or of a join with an alias.
    Wildcard(FromItems),
    /// The FROM items of a PIVOT or UNPIVOT, and the names that it gives.
    Pivot(FromItems, Vec<PlSmallStr>),
    /// The operands of a set operation that give the names: the first one, or both if it is by
    /// name.
    SetOperation(Rc<LazyColumns>, Option<Rc<LazyColumns>>),
}

impl LazyColumns {
    fn new(source: Source) -> Rc<Self> {
        Self::with_plan(source, None, None)
    }

    fn with_plan(source: Source, alias: Option<&TableAlias>, planned: Option<Planned>) -> Rc<Self> {
        let names = alias.into_iter().flat_map(|alias| &alias.columns);
        Rc::new(Self {
            source,
            names: names
                .map(|column| column.name.value.as_str().into())
                .collect(),
            planned,
            columns: OnceCell::new(),
        })
    }

    /// The columns that the alias names. It names them all, but not the ordinality of `UNNEST`.
    fn aliased(&self) -> Option<Columns> {
        let is_unnest = matches!(&self.source, Source::Table(factor)
            if matches!(**factor, TableFactor::UNNEST { .. }));
        (!self.names.is_empty() && !is_unnest)
            .then(|| Columns::from_names(self.names.iter().cloned()))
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
    factor: Rc<TableFactor>,
    columns: Rc<LazyColumns>,
}

impl Relation {
    /// The name that qualifies its columns.
    fn qualifier(&self) -> Option<Vec<Ident>> {
        qualifier(self.alias.as_ref(), self.name.as_ref())
    }

    /// Whether it is an `UNNEST` of a column, which adds its columns to the relation before it.
    fn is_unnest_of_column(&self) -> bool {
        matches!(&*self.factor, TableFactor::UNNEST { array_exprs, .. }
            if !array_exprs.iter().all(|e| matches!(strip_nested(e), SQLExpr::Array(_))))
    }
}

/// A FROM item with one row, for a query without a FROM.
fn single_row() -> PolarsResult<TableWithJoins> {
    let name = internal_name("__POLARS_ROW");
    Parser::new(&GenericDialect)
        .try_with_sql(&format!("(VALUES (1)) AS {name}({name})"))
        .and_then(|mut parser| parser.parse_table_and_joins())
        .map_err(to_sql_interface_err)
}

/// The name that qualifies the columns of a relation with this alias of the binder and this name.
fn qualifier(alias: Option<&Ident>, name: Option<&RelationName>) -> Option<Vec<Ident>> {
    match alias {
        Some(alias) => Some(vec![alias.clone()]),
        None => Some(name?.qualifier().iter().map(Ident::new).collect()),
    }
}

/// The relations of a FROM, as far as it is joined.
#[derive(Clone, Default)]
struct FromItems {
    relations: Vec<Relation>,
    keys: Keys,
}

impl FromItems {
    /// Whether an `UNNEST` after the relation at `idx` replaces its column `name`.
    fn is_unnested(&self, idx: usize, name: &str) -> bool {
        self.relations[idx + 1..].iter().any(|relation| {
            let TableFactor::UNNEST { array_exprs, .. } = &*relation.factor else {
                return false;
            };
            array_exprs
                .iter()
                .any(|expr| column_item_name(expr).is_some_and(|column| column.value == name))
        })
    }
}

/// The relations that a USING or NATURAL key merges a column of.
type Keys = PlHashMap<PlSmallStr, Vec<usize>>;

/// The SELECT items that a clause reads by name.
#[derive(Default)]
struct Items {
    /// Whether there are items whose names are not known.
    unknown: bool,
    /// The names of the items that have one in SQL.
    names: PlHashSet<PlSmallStr>,
    /// Those of items that are a column of a query further out, maybe in a cast. It is the same
    /// for all rows, so the cast doesn't change an order or a group.
    outer: PlHashMap<PlSmallStr, SQLExpr>,
    /// The names that Polars may give to items without an alias.
    inferred: PlHashSet<PlSmallStr>,
}

/// A query block around the expression that is being bound, as its current clause sees it.
#[derive(Default)]
struct Block {
    from: FromItems,
    /// The id of the relation that a query without a FROM gets if a nested query reads its items.
    single_row_id: Option<usize>,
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
    Suffixed(Relation, PlSmallStr),
    /// The column that a join merges those of these relations into.
    Key(Vec<Relation>),
    Several(Vec<Relation>),
}

/// The CTEs in scope, the nearest one first.
type Ctes = Option<Rc<Cte>>;

struct Cte {
    name: String,
    /// The bound CTE, and whether its WITH is recursive. `None` for the recursive operand of the
    /// CTE itself.
    ast: Option<Rc<(SQLCte, bool)>>,
    columns: Rc<LazyColumns>,
    next: Ctes,
}

struct Binder<'a> {
    ctx: RefCell<SQLContext>,
    spellings: &'a CatalogSpellings,
    /// The blocks around the expression, the innermost last.
    blocks: Vec<Block>,
    ctes: Ctes,
    tables: PlHashMap<ObjectName, Rc<LazyColumns>>,
    relation_count: usize,
    /// The relations that need an alias. One that is added gets it the next time around.
    aliased: PlHashSet<usize>,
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
                    self.bind_from_item(tbl)?;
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
                self.bind_from_item(&mut update.table)?;
                self.exprs(&mut update.assignments)?;
                self.exprs(&mut update.selection)?;
                self.blocks.pop();
            },
            _ => {},
        }
        Ok(())
    }

    /// `query`, bound already, as a FROM item.
    fn planned_query(&self, query: Query) -> Planned {
        let table = TableFactor::Derived {
            lateral: false,
            subquery: Box::new(query),
            alias: None,
            sample: None,
        };
        Planned::new(
            self.relation_count,
            self.ctes.clone(),
            vec![Rc::new(table)],
            None,
        )
    }

    fn visible_ctes(ctes: &Ctes) -> impl Iterator<Item = &Cte> {
        std::iter::successors(ctes.as_deref(), |cte| cte.next.as_deref())
    }

    /// Binds `query`, and returns its columns.
    fn query(&mut self, query: &mut Query) -> PolarsResult<Rc<LazyColumns>> {
        self.ordered_query(query, None)
    }

    /// As [`Self::query`], where `order_by` is that of a query around the parentheses of `query`,
    /// which reads the same CTEs.
    fn ordered_query(
        &mut self,
        query: &mut Query,
        order_by: Option<&mut OrderBy>,
    ) -> PolarsResult<Rc<LazyColumns>> {
        let ctes = self.ctes.clone();
        if let Some(with) = &mut query.with {
            let count = with.cte_tables.len();
            let (order, reads_itself) = match with.recursive {
                true => recursive_cte_order(with)?,
                false => ((0..count).collect(), vec![false; count]),
            };
            for idx in order {
                let cte = &mut with.cte_tables[idx];
                let columns = match cte.query.body.as_mut() {
                    // The recursive operand reads the columns of the other one.
                    SetExpr::SetOperation { left, right, .. } if reads_itself[idx] => {
                        let columns = self.set_expr(left, None)?;
                        let first = query_of(left.as_ref().clone());
                        let first = LazyColumns::with_plan(
                            Source::Query(columns.clone()),
                            Some(&cte.alias),
                            Some(self.planned_query(first)),
                        );
                        let next = self.ctes.clone();
                        self.ctes = Some(Rc::new(Cte {
                            name: cte.alias.name.value.clone(),
                            ast: None,
                            columns: first,
                            next: next.clone(),
                        }));
                        self.set_expr(right, None)?;
                        self.ctes = next;
                        columns
                    },
                    _ => self.query(&mut cte.query)?,
                };
                let name = cte.alias.name.value.clone();
                let ast = Some(Rc::new((cte.clone(), with.recursive)));
                let ctes = Some(Rc::new(Cte {
                    name: name.clone(),
                    ast: ast.clone(),
                    columns: columns.clone(),
                    next: self.ctes.clone(),
                }));
                let factors = vec![Rc::new(table_factor(&cte.alias.name))];
                let planned = Planned::new(self.relation_count, ctes, factors, None);
                let columns =
                    LazyColumns::with_plan(Source::Query(columns), Some(&cte.alias), Some(planned));
                self.ctes = Some(Rc::new(Cte {
                    name,
                    ast,
                    columns,
                    next: self.ctes.take(),
                }));
            }
        }
        let mut columns = self.set_expr(&mut query.body, query.order_by.as_mut())?;
        self.own_exprs(&mut query.limit_clause, None)?;
        if let Some(order_by) = order_by {
            columns = self.output_order_by(order_by, columns, || query.clone())?;
        }
        self.ctes = ctes;
        Ok(columns)
    }

    fn set_expr(
        &mut self,
        body: &mut SetExpr,
        order_by: Option<&mut OrderBy>,
    ) -> PolarsResult<Rc<LazyColumns>> {
        let columns = match body {
            SetExpr::Select(select) => return self.select(select, order_by),
            SetExpr::Query(query) => return self.ordered_query(query, order_by),
            SetExpr::SetOperation {
                left,
                right,
                set_quantifier,
                op,
            } => {
                let left = self.set_expr(left, None)?;
                let right = self.set_expr(right, None)?;
                match set_quantifier {
                    SetQuantifier::ByName
                    | SetQuantifier::AllByName
                    | SetQuantifier::DistinctByName
                        if *op == SetOperator::Union =>
                    {
                        LazyColumns::new(Source::SetOperation(left, Some(right)))
                    },
                    _ => LazyColumns::new(Source::SetOperation(left, None)),
                }
            },
            SetExpr::Values(values) => {
                self.own_exprs(&mut values.rows, None)?;
                let count = values.rows.first().map_or(0, |row| row.len());
                LazyColumns::new(Source::Known(Rc::new(Columns::values(count))))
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
                LazyColumns::new(Source::Unknown)
            },
        };
        let Some(order_by) = order_by else {
            return Ok(columns);
        };
        self.output_order_by(order_by, columns, || query_of(body.clone()))
    }

    /// Binds `order_by`, which reads the output `columns` of `query`.
    fn output_order_by(
        &mut self,
        order_by: &mut OrderBy,
        columns: Rc<LazyColumns>,
        query: impl FnOnce() -> Query,
    ) -> PolarsResult<Rc<LazyColumns>> {
        if !contains_subquery(order_by) {
            self.own_exprs(order_by, None)?;
            return Ok(columns);
        }
        let planned = self.planned_query(query());
        let columns = LazyColumns::with_plan(Source::Query(columns), None, Some(planned));
        self.own_exprs(order_by, Some(&columns))?;
        Ok(columns)
    }

    fn select(
        &mut self,
        select: &mut Select,
        mut order_by: Option<&mut OrderBy>,
    ) -> PolarsResult<Rc<LazyColumns>> {
        let single_row_id = select.from.is_empty().then_some(self.relation_count);
        if let Some(id) = single_row_id {
            if self.aliased.contains(&id) {
                // Without a FROM a `*` has no columns. It must not select the column of the row.
                let is_wildcard = |item: &SelectItem| matches!(item, SelectItem::Wildcard(_));
                select.projection.retain(|item| !is_wildcard(item));
                for item in &select.projection {
                    if let SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } =
                        item
                    {
                        polars_ensure!(
                            !selects_columns(expr),
                            SQLInterface: "a column selector needs a FROM clause: {}", expr
                        );
                    }
                }
                select.from.push(single_row()?);
            } else {
                self.relation_count += 1;
            }
        }
        self.blocks.push(Block {
            declared: select_relations(select, self.spellings),
            single_row_id,
            ..Default::default()
        });
        for tbl in &mut select.from {
            self.bind_from_item(tbl)?;
        }
        self.exprs(&mut select.selection)?;
        for item in &mut select.projection {
            self.exprs(item)?;
            if let SelectItem::QualifiedWildcard(
                SelectItemQualifiedWildcardKind::ObjectName(name),
                _,
            ) = item
            {
                self.wildcard_name(name);
            }
            let aliases = self.item_aliases(item);
            let items = &mut self.blocks.last_mut().unwrap().items;
            items.unknown |= aliases.is_none();
            items.names.extend(aliases.into_iter().flatten());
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
        // ORDER BY and DISTINCT ON read the name of an item before a column.
        let computed = self.computed_names(&select.projection);
        if let Some(Distinct::On(keys)) = &mut select.distinct {
            for key in keys {
                self.name_to_position(key, &select.projection, false)?;
                self.name_to_column(key, &select.projection, &computed)?;
            }
        }
        if let Some(order_by) = order_by.as_deref_mut()
            && let is_all = is_order_by_all(order_by)
            && let OrderByKind::Expressions(keys) = &mut order_by.kind
        {
            for key in keys {
                self.name_to_position(&mut key.expr, &select.projection, false)?;
                // After DISTINCT only the items can be read.
                if !is_all && !matches!(select.distinct, Some(Distinct::Distinct)) {
                    self.name_to_column(&mut key.expr, &select.projection, &computed)?;
                }
            }
        }
        let block = self.blocks.last_mut().unwrap();
        let items = &mut block.items;
        for item in &select.projection {
            if let SelectItem::UnnamedExpr(expr) = item {
                let name = sql_name(expr);
                let column = strip_casts(expr);
                if let Some(name) = name
                    && let SQLExpr::CompoundIdentifier(parts) = column
                    && match_relations(&block.from, parts, true).is_none()
                {
                    items
                        .outer
                        .insert(name.value.as_str().into(), column.clone());
                }
                items
                    .names
                    .extend(name.map(|name| name.value.as_str().into()));
                items.inferred.extend(names_read(expr));
            }
        }
        self.exprs(&mut select.distinct)?;
        for name in names {
            self.name_to_position(name, &select.projection, true)?;
            self.exprs(name)?;
        }
        self.exprs(&mut select.qualify)?;
        self.exprs(&mut select.named_window)?;
        if let Some(order_by) = order_by
            && !is_order_by_all(order_by)
        {
            self.exprs(order_by)?;
        }
        let from = self.blocks.pop().unwrap().from;
        let has_no_items =
            select.projection.is_empty() && select.flavor == SelectFlavor::FromFirstNoSelect;
        Ok(LazyColumns::new(match has_no_items {
            true => Source::Wildcard(from),
            false => Source::Select(from, select.projection.clone(), self.ctes.clone()),
        }))
    }

    /// Replaces `key`, a clause of a nested query, by a position if it is only the name that SQL
    /// gives to one of `items` without an alias, or by the item itself if a wildcard is before it.
    /// Polars may name such an item in another way. `columns_first`, for GROUP BY, keeps the name
    /// of a column of the FROM.
    fn name_to_position(
        &self,
        key: &mut SQLExpr,
        items: &[SelectItem],
        columns_first: bool,
    ) -> PolarsResult<()> {
        let SQLExpr::Identifier(ident) = strip_nested(key) else {
            return Ok(());
        };
        if self.blocks.len() == 1 {
            return Ok(());
        }
        let name = ident.value.as_str();
        let mut found: Option<(usize, &SQLExpr)> = None;
        for (idx, item) in items.iter().enumerate() {
            match item {
                SelectItem::ExprWithAlias { alias, .. } if alias.value == name => return Ok(()),
                SelectItem::UnnamedExpr(expr) if output_name(expr).is_some_and(|n| n == name) => {
                    // The name of a column is right as it is, that of several items is ambiguous.
                    if column_item_name(expr).is_some() || found.is_some_and(|(_, e)| e != expr) {
                        return Ok(());
                    }
                    found.get_or_insert((idx, expr));
                },
                _ => {},
            }
        }
        let Some((idx, expr)) = found else {
            return Ok(());
        };
        let has_position = items[..idx].iter().all(|item| match item {
            SelectItem::ExprWithAlias { .. } => true,
            SelectItem::UnnamedExpr(expr) => !selects_columns(expr),
            _ => false,
        });
        let block = self.blocks.last().unwrap();
        if columns_first
            && (!matches!(self.find_column(block, name), Found::None) || self.is_unknown(block))
        {
            return Ok(());
        }
        if !has_position {
            polars_ensure!(
                !columns_first,
                SQLInterface: "`{}` is the name of a SELECT item after a wildcard; give the item an alias", ident
            );
            // The name is ambiguous if a wildcard gives it too.
            let wildcards: Vec<SelectItem> = items
                .iter()
                .filter(|item| match item {
                    SelectItem::ExprWithAlias { .. } => false,
                    SelectItem::UnnamedExpr(expr) => selects_columns(expr),
                    _ => true,
                })
                .cloned()
                .collect();
            let columns = self.select_columns(&block.from, &wildcards, &self.ctes);
            if !columns.named.contains(name) {
                *key = expr.clone();
            }
            return Ok(());
        }
        *key = SQLExpr::value(SQLValue::Number((idx + 1).to_string(), false));
        Ok(())
    }

    /// The names that Polars may give to those of `items`, of a nested query, that are neither a
    /// column nor have an alias.
    fn computed_names(&self, items: &[SelectItem]) -> PlHashSet<PlSmallStr> {
        if self.blocks.len() == 1 {
            return PlHashSet::new();
        }
        items
            .iter()
            .filter_map(|item| match item {
                SelectItem::UnnamedExpr(expr) if column_item_name(expr).is_none() => Some(expr),
                _ => None,
            })
            .flat_map(names_read)
            .collect()
    }

    /// Binds `key`, a clause of a nested query, to its column if it is only a name that Polars, but
    /// not SQL, may give to one of `items`. `computed` holds the names from `computed_names`.
    fn name_to_column(
        &mut self,
        key: &mut SQLExpr,
        items: &[SelectItem],
        computed: &PlHashSet<PlSmallStr>,
    ) -> PolarsResult<()> {
        let SQLExpr::Identifier(ident) = strip_nested(key) else {
            return Ok(());
        };
        let ident = ident.clone();
        let name = ident.value.as_str();
        let depth = self.blocks.len() - 1;
        let block = &self.blocks[depth];
        // SQL names a CASE and an operator like the last two.
        if !computed.contains(name)
            || block.items.unknown
            || block.items.names.contains(name)
            || matches!(name, "case" | "?column?")
        {
            return Ok(());
        }
        // A wildcard may give an unnamed column that SQL names like this.
        let relations = &block.from.relations;
        if relations
            .iter()
            .any(|relation| self.columns(&relation.columns).may_be_unnamed(name))
        {
            return Ok(());
        }
        // SQL reads a name without quotes in lower case.
        let is_name = |n: PlSmallStr| {
            n == name || (ident.quote_style.is_none() && n.eq_ignore_ascii_case(name))
        };
        // An item that is a column with this name, which a join may give to several relations.
        let mut column = None;
        let mut relation = None;
        for item in items {
            match item {
                SelectItem::UnnamedExpr(expr) if output_name(expr).is_some_and(is_name) => {
                    match strip_nested(expr) {
                        expr @ (SQLExpr::Identifier(_) | SQLExpr::CompoundIdentifier(_)) => {
                            column.get_or_insert(expr);
                        },
                        _ => return Ok(()),
                    }
                },
                SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options) => {
                    if let Some(replace) = &options.opt_replace
                        && replace.items.iter().any(|r| r.column_name.value == name)
                    {
                        return Ok(());
                    }
                    if let SelectItem::QualifiedWildcard(
                        SelectItemQualifiedWildcardKind::ObjectName(wildcard),
                        _,
                    ) = item
                        && let Some(found) = relation_of_wildcard(&block.from, wildcard)
                        && let columns = self.columns(&found.columns)
                        && columns.named.contains(name)
                        && with_options(Columns::clone(&columns), options)
                            .named
                            .contains(name)
                    {
                        relation.get_or_insert_with(|| found.clone());
                    }
                },
                _ => {},
            }
        }
        let bound = if let Some(column @ SQLExpr::CompoundIdentifier(_)) = column {
            Some(column.clone())
        } else if let Some(relation) = relation {
            self.outer_column(depth, &relation, std::slice::from_ref(&ident))
        } else if let Found::Key(_) = self.find_column(block, name) {
            // Not only a name, so that it is no item.
            let args = vec![FunctionArg::Unnamed(FunctionArgExpr::Expr(
                SQLExpr::Identifier(ident),
            ))];
            Some(SQLExpr::Function(sql_function("COALESCE", args)))
        } else {
            self.bind_name(&ident, true)?
        };
        if let Some(bound) = bound {
            *key = bound;
        }
        Ok(())
    }

    /// The names that `item` gives to columns: its alias, those of RENAME, or struct fields.
    /// `None` if they are not known.
    fn item_aliases(&self, item: &SelectItem) -> Option<Vec<PlSmallStr>> {
        let options = match item {
            SelectItem::ExprWithAlias { alias, .. } => {
                return Some(vec![alias.value.as_str().into()]);
            },
            SelectItem::QualifiedWildcard(
                SelectItemQualifiedWildcardKind::ObjectName(name),
                options,
            ) if relation_of_wildcard(self.from(), name).is_none() => {
                let columns = self.struct_columns(self.from(), name)?;
                let columns = with_options(columns, options);
                return Some(columns.named.iter_names_cloned().collect());
            },
            SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options) => options,
            _ => return Some(Vec::new()),
        };
        let renamed = rename_items(options).iter();
        Some(
            renamed
                .map(|rename| rename.alias.value.as_str().into())
                .collect(),
        )
    }

    /// Adds `tbl`, an item of a FROM, to the innermost block.
    fn bind_from_item(&mut self, tbl: &mut TableWithJoins) -> PolarsResult<()> {
        let keys = self.table_with_joins(tbl)?;
        self.current_from().keys.extend(keys);
        Ok(())
    }

    /// Adds the relations of `tbl` to the innermost block, and returns its keys.
    fn table_with_joins(&mut self, tbl: &mut TableWithJoins) -> PolarsResult<Keys> {
        let keys_before = self.from().keys.clone();
        let start = self.from().relations.len();
        let mut keys = self.factor(&mut tbl.relation)?;
        for Join {
            relation,
            join_operator,
            ..
        } in &mut tbl.joins
        {
            self.set_keys(&keys_before, &keys);
            let right = self.from().relations.len();
            let right_keys = self.factor(relation)?;
            let merged = self.merged_keys(join_operator, start, right, &keys, &right_keys);
            self.set_keys(&keys_before, &merged);
            self.exprs(join_operator)?;
            let relations = &mut self.current_from().relations;
            keys = match join_keeps_inputs(join_operator) {
                (true, true) => merged,
                (true, false) => {
                    relations.truncate(right);
                    keys
                },
                (false, _) => {
                    relations.drain(start..right);
                    right_keys
                },
            };
        }
        self.current_from().keys = keys_before;
        Ok(keys)
    }

    fn set_keys(&mut self, before: &Keys, keys: &Keys) {
        let mut all = before.clone();
        all.extend(keys.iter().map(|(name, key)| (name.clone(), key.clone())));
        self.current_from().keys = all;
    }

    /// The keys of a join of the relations `start..right` with those from `right`, which have
    /// the keys `left_keys` and `right_keys`.
    fn merged_keys(
        &self,
        join_operator: &JoinOperator,
        start: usize,
        right: usize,
        left_keys: &Keys,
        right_keys: &Keys,
    ) -> Keys {
        let mut keys = left_keys.clone();
        keys.extend(
            right_keys
                .iter()
                .map(|(name, key)| (name.clone(), key.clone())),
        );
        let constraint = match join_operator {
            JoinOperator::FullOuter(constraint)
            | JoinOperator::Right(constraint)
            | JoinOperator::RightOuter(constraint)
            | JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::AsOf { constraint, .. } => constraint,
            _ => return keys,
        };
        let (left, right) = self.from().relations[start..].split_at(right - start);
        let names_of = |relation: &Relation| -> Vec<PlSmallStr> {
            match self.unnamed_schema(&relation.columns) {
                Some(schema) => schema.iter_names_cloned().collect(),
                None => {
                    let columns = self.columns(&relation.columns);
                    columns.named.iter_names_cloned().collect()
                },
            }
        };
        let has_column =
            |relation: &Relation, name: &PlSmallStr| match self.unnamed_schema(&relation.columns) {
                Some(schema) => schema.contains(name),
                None => self.columns(&relation.columns).named.contains(name),
            };
        fn visible(relations: &[Relation]) -> impl Iterator<Item = &Relation> {
            relations.iter().filter(|relation| !relation.hidden)
        }
        let names: Vec<PlSmallStr> = match constraint {
            JoinConstraint::Using(names) => names
                .iter()
                .filter_map(|name| Some(name.0.last()?.as_ident()?.value.as_str().into()))
                .collect(),
            JoinConstraint::Natural => {
                let right: PlHashSet<PlSmallStr> = visible(right).flat_map(names_of).collect();
                let left = visible(left).flat_map(names_of);
                left.filter(|name| right.contains(name)).collect()
            },
            _ => return keys,
        };
        let key_of = |name: &PlSmallStr, keys: &Keys, relations: &[Relation]| {
            if let Some(key) = keys.get(name) {
                return key.clone();
            }
            let mut all = visible(relations);
            let id = match (all.next(), all.next()) {
                (Some(relation), None) => Some(relation.id),
                _ => visible(relations)
                    .find(|relation| has_column(relation, name))
                    .map(|relation| relation.id),
            };
            id.into_iter().collect()
        };
        for name in names {
            let mut key: Vec<usize> = key_of(&name, left_keys, left);
            key.extend(key_of(&name, right_keys, right));
            keys.insert(name, key);
        }
        keys
    }

    /// Adds the relation of `factor` to the innermost block, and returns the keys of a join
    /// without an alias.
    fn factor(&mut self, factor: &mut TableFactor) -> PolarsResult<Keys> {
        let id = self.relation_count;
        self.relation_count += 1;
        let first_child = self.from().relations.len();
        let mut is_path = false;
        let source = match factor {
            TableFactor::Derived { subquery, .. } => Source::Query(self.query(subquery)?),
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                let keys = self.table_with_joins(table_with_joins)?;
                if alias.is_none() {
                    return Ok(keys);
                }
                let from = self.current_from();
                let relations = from.relations[first_child..].to_vec();
                for relation in &mut from.relations[first_child..] {
                    relation.hidden = true;
                }
                Source::Wildcard(FromItems { relations, keys })
            },
            TableFactor::Pivot { table, .. } | TableFactor::Unpivot { table, .. } => {
                self.factor(table)?;
                let source = self.current_from().relations.split_off(first_child);
                let names = source.iter().filter_map(|relation| relation.name.clone());
                let declared = names.collect();
                let from = FromItems {
                    relations: source,
                    ..Default::default()
                };
                self.blocks.push(Block {
                    declared,
                    from: from.clone(),
                    is_pivot: true,
                    ..Default::default()
                });
                let bound = match factor {
                    // The other names are those of new columns.
                    TableFactor::Unpivot { columns, .. } => self.exprs(columns),
                    TableFactor::Pivot {
                        aggregate_functions,
                        value_column,
                        value_source,
                        default_on_null,
                        ..
                    } => self
                        .exprs(aggregate_functions)
                        .and_then(|()| self.exprs(value_column))
                        .and_then(|()| self.exprs(value_source))
                        .and_then(|()| self.exprs(default_on_null)),
                    _ => unreachable!(),
                };
                self.blocks.pop();
                bound?;
                Source::Pivot(from, pivot_names(factor))
            },
            TableFactor::Table {
                name, args: None, ..
            } => {
                let name = name.clone();
                is_path = self.ctx.borrow().quoted_file_path(&name)?.is_some();
                Source::Query(self.table(&name, Some(factor)))
            },
            _ => {
                if matches!(factor, TableFactor::UNNEST { .. }) {
                    // The arguments read the FROM items before it.
                    self.exprs(factor)?;
                } else if series_call(factor).is_some() {
                    // As above, but the planner makes a nested query of the call.
                    self.blocks.push(Block::default());
                    self.exprs(factor)?;
                    self.blocks.pop();
                } else {
                    self.own_exprs(factor, None)?;
                }
                match series_call(factor) {
                    Some(series) => {
                        Source::Known(Rc::new(Columns::from_names([series.column_name()])))
                    },
                    None => Source::Table(Box::new(factor.clone())),
                }
            },
        };
        let name = relation_name(factor).map(|name| name.spelled(factor, self.spellings));
        let can_alias = factor_alias(factor).is_some();
        let alias = (self.aliased.contains(&id) && can_alias).then(|| {
            let written = name.as_ref().map_or(String::new(), RelationName::key);
            let ident = Ident::new(format!("{}_{id}:{written}", *ALIAS_PREFIX));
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
        let table_alias = table_alias(factor).cloned();
        let is_table = matches!(factor, TableFactor::Table { .. }) && !is_path;
        let factor = Rc::new(factor.clone());
        let columns = match source {
            // The planner ignores the column names of an alias of a table.
            Source::Query(columns) if is_table => columns,
            source => {
                let before = self.from().relations.iter();
                let factors = before
                    .filter(|relation| !relation.hidden)
                    .map(|relation| relation.factor.clone())
                    .chain([factor.clone()])
                    .collect();
                let qualifier = qualifier(alias.as_ref(), name.as_ref()).map(ObjectName::from);
                let planned = Planned::new(id, self.ctes.clone(), factors, qualifier);
                LazyColumns::with_plan(source, table_alias.as_ref(), Some(planned))
            },
        };
        self.current_from().relations.push(Relation {
            id,
            name,
            alias,
            can_alias,
            hidden: false,
            factor,
            columns,
        });
        Ok(Keys::default())
    }

    /// The columns of the CTE or table `name`, which `factor` reads.
    fn table(&mut self, name: &ObjectName, factor: Option<&TableFactor>) -> Rc<LazyColumns> {
        if let [part] = name.0.as_slice()
            && let Some(ident) = part.as_ident()
        {
            let mut ctes = Self::visible_ctes(&self.ctes);
            if let Some(cte) = ctes.find(|cte| cte.name.eq_ignore_ascii_case(&ident.value)) {
                return cte.columns.clone();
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

    fn current_from(&mut self) -> &mut FromItems {
        &mut self.blocks.last_mut().unwrap().from
    }

    /// Binds the expressions of `node`, a clause of the innermost block.
    fn exprs(&mut self, node: &mut impl VisitMut) -> PolarsResult<()> {
        match dyn_visit::visit_mut(
            node,
            &mut ExprBinder {
                binder: self,
                query_depth: 0,
                qualify: false,
            },
        ) {
            ControlFlow::Break(err) => Err(err),
            ControlFlow::Continue(()) => Ok(()),
        }
    }

    /// Binds `node`, a clause that reads `columns` and no relation.
    fn own_exprs(
        &mut self,
        node: &mut impl VisitMut,
        columns: Option<&LazyColumns>,
    ) -> PolarsResult<()> {
        let mut items = Items::default();
        if let Some(columns) = columns {
            let found = self.columns(columns);
            items.names = found.named.iter_names_cloned().collect();
            items.inferred = match self.unnamed_schema(columns) {
                Some(schema) => schema.iter_names_cloned().collect(),
                None => found.unnamed.clone().unwrap_or_default(),
            };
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
        if let Some(found) = columns.aliased() {
            return columns.columns.get_or_init(|| Rc::new(found)).clone();
        }
        let schema_of = |table: PolarsResult<(String, LazyFrame)>, ctx: &mut SQLContext| {
            table
                .and_then(|(_, mut frame)| ctx.get_frame_schema(&mut frame))
                .map_or_else(
                    // The planner reports the error.
                    |_| Columns::unknown(),
                    Columns::from_schema,
                )
        };
        let mut found = match &columns.source {
            Source::Known(columns) => return columns.clone(),
            Source::Unknown => Columns::unknown(),
            Source::Query(query) => {
                let query = self.columns(query);
                if query.certainty == Certainty::Exact {
                    return query;
                }
                query.as_ref().clone()
            },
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
            Source::Select(from, items, ctes) => self.select_columns(from, items, ctes),
            Source::Wildcard(from) => self.wildcard_columns(from),
            Source::Pivot(from, names) => {
                let mut source = self.wildcard_columns(from);
                if let Some(unnamed) = &mut source.unnamed {
                    unnamed.retain(|name| !names.contains(name));
                }
                source.doubt(Certainty::Incomplete);
                source
            },
            Source::SetOperation(left, right) => {
                let mut found = Columns::default();
                for operand in std::iter::once(left).chain(right) {
                    let columns = self.columns(operand);
                    // Another operand may give the column another dtype.
                    let named = Arc::make_mut(&mut found.named);
                    for name in columns.named.iter_names_cloned() {
                        named.with_column(name, UNKNOWN);
                    }
                    found.extend_unnamed(&columns);
                }
                found
            },
        };
        if found.certainty > Certainty::Exact {
            if let Some(schema) = self.planned_schema(columns) {
                found = Columns::from_planned(schema, &found);
            } else if found.is_incomplete() && !columns.names.is_empty() {
                found = Columns::from_names(columns.names.iter().cloned());
            }
        }
        columns.columns.get_or_init(|| Rc::new(found)).clone()
    }

    /// The schema of `columns`, if there are columns that only Polars names, and it can be planned.
    fn unnamed_schema(&self, columns: &LazyColumns) -> Option<Arc<Schema>> {
        let has_unnamed = self.columns(columns).unnamed.is_some();
        has_unnamed.then(|| self.planned_schema(columns)).flatten()
    }

    /// The schema that the planner gives `item` over `factors`. A column of the queries around them
    /// is an error, or has the dtype that it has there if `outer_before` is the id that the
    /// relations of those queries are below.
    fn plan(
        &self,
        ctes: &Ctes,
        factors: &[Rc<TableFactor>],
        item: SelectItem,
        outer_before: Option<usize>,
    ) -> Option<Arc<Schema>> {
        let (first, others) = factors.split_first()?;
        let joins = others.iter().map(|factor| Join {
            relation: factor.as_ref().clone(),
            global: false,
            join_operator: JoinOperator::CrossJoin(JoinConstraint::None),
        });
        let mut query = select_values::<&str>([]).ok()?;
        let SetExpr::Select(select) = query.body.as_mut() else {
            unreachable!()
        };
        select.projection = vec![item];
        select.from = vec![TableWithJoins {
            relation: first.as_ref().clone(),
            joins: joins.collect(),
        }];
        for (recursive, mut cte_tables) in read_ctes(ctes, &query)? {
            cte_tables.reverse();
            query.with = Some(With {
                with_token: AttachedToken::empty(),
                recursive,
                cte_tables,
            });
            query = query_of(SetExpr::Query(Box::new(query)));
        }
        let mut outer = PlHashMap::new();
        if let Some(before) = outer_before {
            let mut visitor = OuterAsParams {
                binder: self,
                declared: Declared::new(self.spellings),
                before,
                params: outer,
            };
            if dyn_visit::visit_mut(&mut query, &mut visitor).is_break() {
                return None;
            }
            outer = visitor.params;
        }
        let mut ctx = self.ctx.borrow_mut();
        let mut frame = ctx
            .execute_isolated(|ctx| {
                ctx.strict_relations = true;
                if !outer.is_empty() {
                    Arc::make_mut(&mut ctx.params).extend(outer);
                }
                ctx.execute_query(&query)
            })
            .ok()?;
        ctx.get_frame_schema(&mut frame).ok()
    }

    /// The schema that the planner gives `columns`, if they can be planned without the queries
    /// around them.
    fn planned_schema(&self, columns: &LazyColumns) -> Option<Arc<Schema>> {
        let planned = columns.planned.as_ref()?;
        let plan = |factors: &[Rc<TableFactor>], item: SelectItem| {
            self.plan(&planned.ctes, factors, item, None)
        };
        let plan_after_others = || {
            let (last, before) = planned.factors.split_last()?;
            // `UNNEST` adds its columns to the relation before it.
            if matches!(**last, TableFactor::UNNEST { .. }) {
                let before = plan(before, wildcard())?;
                let mut schema = plan(&planned.factors, wildcard())?.as_ref().clone();
                schema.retain(|name, dtype| before.get(name) != Some(dtype));
                return Some(Arc::new(schema));
            }
            let item = SelectItem::QualifiedWildcard(
                SelectItemQualifiedWildcardKind::ObjectName(planned.name.clone()?),
                WildcardAdditionalOptions::default(),
            );
            plan(&planned.factors, item)
        };
        let schema = planned.schema.get_or_init(|| {
            let last = planned.factors.last().unwrap();
            plan(std::slice::from_ref(last), wildcard()).or_else(|| match planned.factors.len() {
                1 => None,
                _ => plan_after_others(),
            })
        });
        schema.clone()
    }

    /// The columns of `*`.
    fn wildcard_columns(&self, from: &FromItems) -> Columns {
        let mut found = Columns::default();
        for relation in from.relations.iter().filter(|relation| !relation.hidden) {
            let columns = self.columns(&relation.columns);
            if relation.is_unnest_of_column() {
                found.doubt(Certainty::Names);
            }
            if found.named.is_empty() {
                found.extend(&columns);
                continue;
            }
            for (name, dtype) in columns.named.iter() {
                if !found.named.contains(name) {
                    found.add(name.clone(), dtype.clone());
                    continue;
                }
                found.doubt(Certainty::Names);
                if !from.keys.contains_key(name)
                    && let Some(relation) = &relation.name
                {
                    let name = format_pl_smallstr!("{name}{}", join_suffix(&relation.key()));
                    found.add(name, dtype.clone());
                }
            }
            found.extend_unnamed(&columns);
        }
        found
    }

    fn select_columns(&self, from: &FromItems, items: &[SelectItem], ctes: &Ctes) -> Columns {
        let mut found = Columns::default();
        for item in items {
            match item {
                SelectItem::ExprWithAlias { expr, alias } => {
                    found.add(alias.value.as_str().into(), self.known_dtype(from, expr))
                },
                SelectItem::UnnamedExpr(expr) if selects_columns(expr) => {
                    match self.selector_columns(from, item, ctes) {
                        Some(columns) => found.extend(&columns),
                        None => found.doubt(Certainty::Incomplete),
                    }
                },
                SelectItem::UnnamedExpr(expr) => {
                    let name = sql_name(expr);
                    if let Some(name) = name {
                        found.add(name.value.as_str().into(), self.known_dtype(from, expr));
                    }
                    if column_item_name(strip_casts(expr)).is_none() {
                        found.add_unnamed(names_read(expr));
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
                        let columns = self.columns(&relation.columns).as_ref().clone();
                        found.extend(&with_options(columns, options));
                    },
                    None => match self.struct_columns(from, name) {
                        Some(columns) => found.extend(&with_options(columns, options)),
                        None => found.doubt(Certainty::Incomplete),
                    },
                },
                _ => found.doubt(Certainty::Incomplete),
            }
        }
        found
    }

    /// The columns of `item`, which has a column selector such as `COLUMNS('a.*')`. They have the
    /// names of the columns that it selects.
    fn selector_columns(
        &self,
        from: &FromItems,
        item: &SelectItem,
        ctes: &Ctes,
    ) -> Option<Columns> {
        let relations = from.relations.iter().filter(|relation| !relation.hidden);
        let factors: Vec<_> = relations.map(|relation| relation.factor.clone()).collect();
        let schema = self.plan(ctes, &factors, item.clone(), None)?;
        let mut listed = self.wildcard_columns(from);
        listed.doubt(Certainty::Incomplete);
        let mut found = Columns::from_planned(schema, &listed);
        found.doubt(Certainty::Names);
        Some(found)
    }

    /// The columns that `name.*` selects, where `name` is no relation of `from` but may be a
    /// struct column.
    fn struct_columns(&self, from: &FromItems, name: &ObjectName) -> Option<Columns> {
        let parts = name.0.iter().filter_map(ObjectNamePart::as_ident).cloned();
        match self.column_dtype(from, &SQLExpr::CompoundIdentifier(parts.collect()))? {
            DataType::Struct(fields) => Some(Columns::from_schema(fields)),
            _ => None,
        }
    }

    /// The dtype of the column `name` of `relation`, if it has the column, and if it is known.
    fn dtype_of(&self, relation: &Relation, name: &str) -> Option<Option<DataType>> {
        let dtype = self.columns(&relation.columns).named.get(name)?.clone();
        Some(match dtype.is_unknown() {
            true => self.planned_dtype(&relation.columns, name),
            false => Some(dtype),
        })
    }

    /// The dtype that the planner gives the column `name`, also if the query reads the queries
    /// around it.
    fn planned_dtype(&self, columns: &LazyColumns, name: &str) -> Option<DataType> {
        let schema = self.planned_schema(columns).or_else(|| {
            let planned = columns.planned.as_ref()?;
            let schema = planned.correlated_schema.get_or_init(|| {
                let last = planned.factors.last().map(std::slice::from_ref)?;
                self.plan(&planned.ctes, last, wildcard(), Some(planned.id))
            });
            schema.clone()
        })?;
        schema.get(name).cloned()
    }

    /// The dtype of the column `parts` of a query around the one that reads it, in a relation with
    /// an id below `before`.
    fn outer_dtype(&self, parts: &[Ident], before: usize) -> Option<DataType> {
        let is_outer_name = is_outer_name(parts);
        let parts = &parts[is_outer_name as usize..];
        self.blocks.iter().rev().find_map(|block| {
            let (relations, len) = match_relations(&block.from, parts, true)?;
            let is_before = |relation: &&Relation| relation.id < before;
            let relation = relations.into_iter().find(is_before)?;
            let (name, fields) = parts[len..].split_first()?;
            let dtype = match is_outer_name {
                false => self.dtype_of(relation, &name.value)??,
                true => {
                    let mut relations = block.from.relations.iter().filter(is_before);
                    relations.find_map(|relation| self.dtype_of(relation, &name.value))??
                },
            };
            field_dtype(dtype, fields)
        })
    }

    /// The dtype of `expr`, if it is a column of `from` or a field of one, and it is known.
    fn column_dtype(&self, from: &FromItems, expr: &SQLExpr) -> Option<DataType> {
        Self::dtype_in(from, expr, |relation, name| self.dtype_of(relation, name))
    }

    /// As [`Self::column_dtype`], without planning the relations. `Unknown` if it is not known.
    fn known_dtype(&self, from: &FromItems, expr: &SQLExpr) -> DataType {
        let dtype = Self::dtype_in(from, expr, |relation, name| {
            let columns = self.columns(&relation.columns);
            columns.named.get(name).cloned().map(Some)
        });
        dtype.unwrap_or(UNKNOWN)
    }

    fn dtype_in(
        from: &FromItems,
        expr: &SQLExpr,
        dtype_of: impl Fn(&Relation, &str) -> Option<Option<DataType>>,
    ) -> Option<DataType> {
        let all = || from.relations.iter().collect::<Vec<_>>();
        let (relations, path) = match strip_nested(expr) {
            SQLExpr::Identifier(name) => (all(), std::slice::from_ref(name)),
            SQLExpr::CompoundIdentifier(parts) => match match_relations(from, parts, false) {
                Some((relations, len)) => (relations, &parts[len..]),
                None => (all(), parts.as_slice()),
            },
            _ => return None,
        };
        let (name, fields) = path.split_first()?;
        let dtype = relations
            .into_iter()
            .find_map(|relation| dtype_of(relation, name.value.as_str()))??;
        field_dtype(dtype, fields)
    }

    /// The relation and column that the name `k:relation` reads, which a join gives to the
    /// second `k`.
    fn suffixed_column(&self, from: &FromItems, name: &str) -> Option<(Relation, PlSmallStr)> {
        if !name.contains(':') {
            return None;
        }
        from.relations.iter().enumerate().find_map(|(i, relation)| {
            let suffix = join_suffix(&relation.name.as_ref()?.key());
            let column = name.strip_suffix(suffix.as_str())?;
            let has_column = |relation: &Relation| {
                !relation.hidden && self.columns(&relation.columns).named.contains(column)
            };
            (has_column(relation) && from.relations[..i].iter().any(has_column))
                .then(|| (relation.clone(), column.into()))
        })
    }

    /// The relations of `block` that have the column `name`.
    fn find_column(&self, block: &Block, name: &str) -> Found {
        let from = &block.from;
        let has_column = |i: usize, relation: &Relation| {
            !relation.hidden
                && self.columns(&relation.columns).named.contains(name)
                && !from.is_unnested(i, name)
        };
        let mut relations: Vec<Relation> = from
            .relations
            .iter()
            .enumerate()
            .filter(|(i, relation)| has_column(*i, relation))
            .map(|(_, relation)| relation.clone())
            .collect();
        if let Some(key) = from.keys.get(name)
            && relations.iter().all(|relation| key.contains(&relation.id))
        {
            return Found::Key(relations);
        }
        match relations.len() {
            0 => {
                let suffixed = self
                    .suffixed_column(from, name)
                    .filter(|(_, column)| !from.keys.contains_key(column.as_str()));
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
                Found::Suffixed(relation, column) if is_own => {
                    let column = Ident::with_quote('"', column);
                    return Ok(self.outer_column(depth, &relation, &[column]));
                },
                Found::Suffixed(..) => return Ok(self.outer_name(depth, ident)),
                Found::Key(_) => {
                    return match is_own {
                        true => Ok(None),
                        false => Ok(self.outer_name(depth, ident)),
                    };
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
            if block.items.names.contains(name) {
                return match is_own {
                    true => Ok(block.items.outer.get(name).cloned()),
                    false => Ok(self.outer_name(depth, ident)),
                };
            }
            if self.is_unknown(block) {
                return Ok(None);
            }
        }
        // A name that only Polars gives. `exact` leaves out columns that can't be planned here.
        for exact in [true, false] {
            for depth in (0..self.blocks.len()).rev() {
                let block = &self.blocks[depth];
                let is_own = depth == innermost;
                let has_column = |relation: &&Relation| {
                    let columns = self.columns(&relation.columns);
                    if relation.hidden || columns.unnamed.is_none() {
                        return false;
                    }
                    match self.planned_schema(&relation.columns) {
                        Some(schema) => exact && schema.contains(name),
                        None if exact => columns.may_be_unnamed(name),
                        None => true,
                    }
                };
                let relations = block.from.relations.iter();
                let relations: Vec<Relation> = relations.filter(has_column).cloned().collect();
                if is_own && (!relations.is_empty() || block.items.inferred.contains(name)) {
                    return Ok(None);
                }
                if exact && relations.is_empty() && block.items.inferred.contains(name) {
                    return Ok(self.outer_name(depth, ident));
                }
                if let [relation] = relations.as_slice() {
                    return Ok(self.outer_column(depth, relation, std::slice::from_ref(ident)));
                }
                // The second column of a USING key.
                if exact && !is_own && self.suffixed_column(&block.from, name).is_some() {
                    return Ok(self.outer_name(depth, ident));
                }
            }
        }
        Ok(None)
    }

    /// The bound form of the qualified name `parts`, or `None` to leave it as it is. `qualify`
    /// also qualifies a path into a struct column of the innermost block.
    fn bind_qualified(&mut self, parts: &[Ident], qualify: bool) -> PolarsResult<Option<SQLExpr>> {
        let innermost = self.blocks.len() - 1;
        let is_pivot = self.blocks[innermost].is_pivot;
        let is_nested = innermost > is_pivot as usize;
        // The fields of a column of the block.
        let own_path = |parts: &[Ident]| {
            let (column, fields) = parts.split_first().filter(|_| is_nested)?;
            Some(field_access(SQLExpr::Identifier(column.clone()), fields))
        };
        if self.blocks[innermost].own_columns {
            return Ok(own_path(parts));
        }
        let root = parts[0].value.as_str();
        // The nearest block with a SELECT item of the name, which is read if there is no column.
        let mut item_depth = None;
        for depth in (0..self.blocks.len()).rev() {
            let block = &self.blocks[depth];
            let is_own = depth == innermost;
            if let Some((relations, len)) = match_relations(&block.from, parts, false) {
                // The planner reports an ambiguous qualifier.
                let [relation] = relations.as_slice() else {
                    return Ok(None);
                };
                let relation = (*relation).clone();
                let is_hidden = !is_own && self.is_hidden(depth, &parts[..len + 1]);
                return Ok(match relation.alias.is_some() || is_hidden {
                    true => self.outer_column(depth, &relation, &parts[len..]),
                    false => None,
                });
            }
            let relation = match self.find_column(block, root) {
                Found::None => {
                    if block.items.names.contains(root) {
                        item_depth = item_depth.or(Some(depth));
                    }
                    if self.is_unknown(block) && !self.is_relation(depth, parts) {
                        break;
                    }
                    continue;
                },
                Found::One(relation) => relation,
                Found::Suffixed(..) if is_own && !self.is_relation(depth, parts) => {
                    return Ok(own_path(parts));
                },
                Found::Key(relations) if !is_own => {
                    if self.has_fields(depth, &relations, parts, true)? {
                        let key = self.outer_name(depth, &parts[0]);
                        return Ok(key.map(|key| field_access(key, &parts[1..])));
                    }
                    continue;
                },
                Found::Key(relations) | Found::Several(relations) if is_own => {
                    if self.has_fields(depth, &relations, parts, true)? {
                        return Ok(own_path(parts));
                    }
                    continue;
                },
                Found::Suffixed(..) | Found::Key(_) | Found::Several(_) => continue,
            };
            // Only a struct column has fields.
            let relations = std::slice::from_ref(&relation);
            if !self.has_fields(depth, relations, parts, item_depth.is_none())? {
                continue;
            }
            return Ok(if is_own && !qualify {
                match own_path(parts) {
                    Some(path) if !relation.is_unnest_of_column() => {
                        Some(self.own_column(&relation, parts).unwrap_or(path))
                    },
                    path => path,
                }
            } else {
                self.outer_column(depth, &relation, parts)
            });
        }
        if let Some(depth) = item_depth {
            if depth == innermost {
                return Ok(own_path(parts));
            }
            let item = self.outer_name(depth, &parts[0]);
            return Ok(item.map(|item| field_access(item, &parts[1..])));
        }
        // A struct column that only Polars names.
        for depth in (0..self.blocks.len()).rev() {
            let from = &self.blocks[depth].from;
            let relation = from.relations.iter().find(|relation| {
                let dtype = || self.unnamed_schema(&relation.columns)?.get(root).cloned();
                !relation.hidden && dtype().is_some_and(|dtype| dtype.is_struct())
            });
            if let Some(relation) = relation.cloned() {
                return Ok(match depth == innermost {
                    true => own_path(parts),
                    false => self.outer_column(depth, &relation, parts),
                });
            }
        }
        Ok(None)
    }

    /// Whether the column `parts[0]`, which `relations` of the block at `depth` have, has fields. The
    /// relations are not planned for it if `is_only`, so if no SELECT item has the name, and no
    /// block further out has it either.
    fn has_fields(
        &self,
        depth: usize,
        relations: &[Relation],
        parts: &[Ident],
        is_only: bool,
    ) -> PolarsResult<bool> {
        let name = parts[0].value.as_str();
        let mut is_known = true;
        for relation in relations {
            let columns = self.columns(&relation.columns);
            let dtype = match columns.named.get(name) {
                Some(dtype) if !dtype.is_unknown() => Some(dtype.clone()),
                _ if is_only && !self.is_named_outside(depth, parts) => return Ok(true),
                _ => self.dtype_of(relation, name).flatten(),
            };
            match dtype {
                Some(dtype) if dtype.is_struct() => return Ok(true),
                Some(_) => {},
                None => is_known = false,
            }
        }
        polars_ensure!(
            is_known || !self.is_relation(depth, parts),
            SQLInterface:
            "ambiguous reference `{}`: `{name}` is a column and also a relation of a query around it; use `({name}).{}` for the column, or another alias for the relation",
            SQLExpr::CompoundIdentifier(parts.to_vec()), parts[1]
        );
        Ok(!is_known)
    }

    /// Whether a block around the one at `depth` may have a relation, column or SELECT item that
    /// `parts` starts with.
    fn is_named_outside(&self, depth: usize, parts: &[Ident]) -> bool {
        let name = parts[0].value.as_str();
        self.is_relation(depth, parts)
            || self.blocks[..depth].iter().any(|block| {
                block.items.names.contains(name)
                    || self.is_unknown(block)
                    || !matches!(self.find_column(block, name), Found::None)
            })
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

    /// Whether a block inside of the one at `depth` has the column `name`. The planner reads a
    /// name that it qualifies as one of its fields.
    fn has_column_inside(&self, depth: usize, name: &str) -> bool {
        self.blocks[depth + 1..].iter().any(|block| {
            block.items.names.contains(name)
                || block.from.relations.iter().any(|relation| {
                    let columns = self.columns(&relation.columns);
                    !relation.hidden
                        && (columns.named.contains(name) || columns.may_be_unnamed(name))
                })
        })
    }

    /// Whether `block` has columns that are not known.
    fn is_unknown(&self, block: &Block) -> bool {
        block.items.unknown
            || block
                .from
                .relations
                .iter()
                .any(|relation| self.columns(&relation.columns).is_incomplete())
    }

    /// `column` (a column, or a field of one) of `relation`, a relation of the block at `depth`.
    /// `None` if it can't be told apart from the columns of the blocks in between.
    fn outer_column(
        &mut self,
        depth: usize,
        relation: &Relation,
        column: &[Ident],
    ) -> Option<SQLExpr> {
        let Some(mut parts) = self.qualifier(depth, relation) else {
            if relation.can_alias && !relation.is_unnest_of_column() {
                self.aliased.insert(relation.id);
                return None;
            }
            let (name, fields) = column.split_first()?;
            return Some(field_access(self.outer_name(depth, name)?, fields));
        };
        // Errors point at the name as it is written.
        for part in &mut parts {
            part.span = column[0].span;
        }
        parts.extend(column.iter().cloned());
        Some(SQLExpr::CompoundIdentifier(parts))
    }

    /// `column` of `relation`, a relation of the innermost block, if it has a name of its own.
    fn own_column(&self, relation: &Relation, column: &[Ident]) -> Option<SQLExpr> {
        let mut parts = relation.qualifier()?;
        parts.extend(column.iter().cloned());
        let (relations, len) = match_relations(self.from(), &parts, true)?;
        (relations.len() == 1 && len + column.len() == parts.len())
            .then_some(SQLExpr::CompoundIdentifier(parts))
    }

    /// The name of `relation`, a relation of the block at `depth`, or `None` if it can't be told
    /// apart from the relations and columns of the blocks in between.
    fn qualifier(&self, depth: usize, relation: &Relation) -> Option<Vec<Ident>> {
        let qualifier = relation
            .qualifier()
            .filter(|_| !relation.is_unnest_of_column())?;
        let mut parts = qualifier.clone();
        parts.push(Ident::new("*"));
        let is_unique = || {
            matches!(
                match_relations(&self.blocks[depth].from, &parts, true),
                Some((relations, _)) if relations.len() == 1
            ) && match_qualifier(&parts, self.blocks[depth].declared.iter())
                .is_none_or(|(relations, _)| relations.len() == 1)
        };
        (relation.alias.is_some()
            || (is_unique()
                && !self.is_hidden(depth, &parts)
                && !self.has_column_inside(depth, parts[0].value.as_str())))
        .then_some(qualifier)
    }

    /// `name` as a column of the block at `depth` that no relation there has, such as a SELECT
    /// item. A relation of the block tells which block it is.
    fn outer_name(&mut self, depth: usize, name: &Ident) -> Option<SQLExpr> {
        let mut parts = vec![Ident::new(OUTER.as_str())];
        let relations = self.blocks[depth].from.relations.iter();
        let mut relations =
            relations.filter(|relation| !relation.hidden && !relation.is_unnest_of_column());
        if let Some(qualifier) = relations
            .clone()
            .find_map(|relation| self.qualifier(depth, relation))
        {
            parts.extend(qualifier);
        } else if let Some(relation) = relations.find(|relation| relation.can_alias) {
            self.aliased.insert(relation.id);
            return None;
        } else if let Some(id) = self.blocks[depth].single_row_id {
            self.aliased.insert(id);
            return None;
        }
        parts.push(name.clone());
        Some(SQLExpr::CompoundIdentifier(parts))
    }

    /// Writes the alias that the binder gave to the relation of `name.*`, which may also be the
    /// fields of a struct column of the relation.
    fn wildcard_name(&self, name: &mut ObjectName) {
        let mut parts = wildcard_parts(name);
        if let Some((relations, len)) = match_relations(self.from(), &parts, true)
            && let [relation] = relations.as_slice()
            && let Some(alias) = &relation.alias
        {
            parts.pop();
            parts.splice(..len, [alias.clone()]);
            *name = ObjectName::from(parts);
        }
    }
}

/// Binds the names in the expressions of a clause, and the queries nested in them. With `qualify`
/// it qualifies the names, and leaves the queries as they are.
struct ExprBinder<'a, 'b> {
    binder: &'a mut Binder<'b>,
    query_depth: usize,
    qualify: bool,
}

impl VisitorMut for ExprBinder<'_, '_> {
    type Break = PolarsError;

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<PolarsError> {
        if !self.qualify
            && self.query_depth == 0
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
        if self.qualify || self.query_depth > 0 {
            return ControlFlow::Continue(());
        }
        match expr {
            // The planner moves the left operand into the subquery.
            SQLExpr::AnyOp { left, right, .. } | SQLExpr::AllOp { left, right, .. }
                if matches!(**right, SQLExpr::Subquery(_)) =>
            {
                let mut qualify = ExprBinder {
                    binder: self.binder,
                    query_depth: 0,
                    qualify: true,
                };
                dyn_visit::visit_mut(left.as_mut(), &mut qualify)?;
            },
            SQLExpr::Function(function) => {
                if let FunctionArguments::List(list) = &mut function.args {
                    for arg in &mut list.args {
                        if let FunctionArg::Unnamed(FunctionArgExpr::QualifiedWildcard(name)) = arg
                        {
                            self.binder.wildcard_name(name);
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
        let bound = match expr {
            SQLExpr::Identifier(ident) => self.binder.bind_name(ident, self.qualify),
            SQLExpr::CompoundIdentifier(parts) => self.binder.bind_qualified(parts, self.qualify),
            _ => Ok(None),
        };
        match bound {
            Ok(Some(bound)) => *expr = bound,
            Ok(None) => {},
            Err(err) => return ControlFlow::Break(err),
        }
        ControlFlow::Continue(())
    }
}

/// Replaces the columns that a query reads from the queries around it by parameters, whose values
/// are nulls of the same dtype. It stops at a column whose dtype is not known.
struct OuterAsParams<'a, 'b> {
    binder: &'a Binder<'b>,
    declared: Declared<'a>,
    /// The id that the relations of the queries around it are below.
    before: usize,
    params: PlHashMap<PlSmallStr, Scalar>,
}

impl VisitorMut for OuterAsParams<'_, '_> {
    type Break = ();

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        self.declared.enter_query(query);
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.declared.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &mut Select) -> ControlFlow<()> {
        self.declared.enter_select(select);
        ControlFlow::Continue(())
    }

    fn post_visit_select(&mut self, _select: &mut Select) -> ControlFlow<()> {
        self.declared.leave();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
        if !self.declared.is_outer(expr) {
            return ControlFlow::Continue(());
        }
        let SQLExpr::CompoundIdentifier(parts) = expr else {
            unreachable!()
        };
        let Some(dtype) = self.binder.outer_dtype(parts, self.before) else {
            return ControlFlow::Break(());
        };
        let param = format!("${}_{}", *OUTER, self.params.len());
        self.params
            .insert(param.as_str().into(), Scalar::null(dtype));
        *expr = SQLExpr::value(SQLValue::Placeholder(param));
        ControlFlow::Continue(())
    }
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

/// The suffix that a join gives to the columns of `relation` that the other input has too.
pub(crate) fn join_suffix(relation: &str) -> PlSmallStr {
    let name = relation.strip_prefix(ALIAS_PREFIX.as_str());
    let written = name.and_then(|name| Some(name.split_once(':')?.1));
    format_pl_smallstr!(":{}", written.unwrap_or(relation))
}

/// `error` with the relations named as the statement names them.
pub(crate) fn with_written_names(error: PolarsError) -> PolarsError {
    let msg = format!("{error:#}");
    if !msg.contains(ALIAS_PREFIX.as_str()) && !msg.contains(OUTER.as_str()) {
        return error;
    }
    let mut parts = msg.split(ALIAS_PREFIX.as_str());
    let mut written = parts.next().unwrap_or_default().to_string();
    for part in parts {
        written.push_str(part.split_once(':').map_or(part, |(_, name)| name));
    }
    let written = written.replace(&format!("{}.", *OUTER), "");
    let attachments: Vec<_> = error.attachments().cloned().collect();
    attachments.into_iter().rev().fold(
        PolarsError::new(error.kind(), written),
        PolarsError::with_attachment,
    )
}

/// Whether `name` is an alias that the binder gave to a relation.
pub(crate) fn is_bound_relation(name: &Ident) -> bool {
    name.value.starts_with(ALIAS_PREFIX.as_str())
}

/// The column that `parts` reads, if it is one of a query further out that no relation there has
/// (see [`Binder::outer_name`]).
pub(crate) fn read_outer_name(parts: &[Ident]) -> Option<&Ident> {
    is_outer_name(parts).then(|| parts.last().unwrap())
}

/// Whether `parts` starts with the reserved qualifier. A relation of the query that has the
/// column may follow.
pub(crate) fn is_outer_name(parts: &[Ident]) -> bool {
    parts[0].value == *OUTER
}

fn relation_of_wildcard<'a>(from: &'a FromItems, name: &ObjectName) -> Option<&'a Relation> {
    let parts = wildcard_parts(name);
    match match_relations(from, &parts, false)? {
        (relations, len) if len + 1 == parts.len() => relations.first().copied(),
        _ => None,
    }
}

/// The dtype of the field `fields` of a column of `dtype`.
fn field_dtype(mut dtype: DataType, fields: &[Ident]) -> Option<DataType> {
    for name in fields {
        let DataType::Struct(fields) = dtype else {
            return None;
        };
        dtype = fields.get(name.value.as_str())?.clone();
    }
    Some(dtype)
}

fn wildcard() -> SelectItem {
    SelectItem::Wildcard(WildcardAdditionalOptions::default())
}

/// `columns` of a wildcard with `options`.
fn with_options(mut columns: Columns, options: &WildcardAdditionalOptions) -> Columns {
    // They may name a column that only Polars names.
    if columns.unnamed.is_some() && *options != WildcardAdditionalOptions::default() {
        columns.doubt(Certainty::Names);
    }
    let excluded = excluded_names(options);
    if !excluded.is_empty() {
        Arc::make_mut(&mut columns.named).retain(|name, _| !excluded.contains(name.as_str()));
    }
    if let Some(pattern) = ilike_pattern(options) {
        Arc::make_mut(&mut columns.named).retain(|name, _| pattern.is_match(name));
        if let Some(unnamed) = &mut columns.unnamed {
            unnamed.retain(|name| pattern.is_match(name));
        }
    }
    if let Some(replace) = &options.opt_replace {
        let named = Arc::make_mut(&mut columns.named);
        for item in &replace.items {
            named.set_dtype(item.column_name.value.as_str(), UNKNOWN);
        }
    }
    let renamed: PlHashMap<&str, &Ident> = rename_items(options)
        .iter()
        .map(|rename| (rename.ident.value.as_str(), &rename.alias))
        .collect();
    if !renamed.is_empty() {
        let named = std::mem::take(&mut columns.named);
        for (name, dtype) in named.iter() {
            let alias = renamed.get(name.as_str());
            let name = alias.map_or_else(|| name.clone(), |alias| alias.value.as_str().into());
            columns.add(name, dtype.clone());
        }
        // The alias is a name that SQL gives, also to a column that only Polars names. The planner
        // tells whether there is such a column.
        if columns.certainty > Certainty::Exact {
            for (name, alias) in renamed {
                if !named.contains(name) {
                    if let Some(unnamed) = &mut columns.unnamed {
                        unnamed.remove(name);
                    }
                    columns.add(alias.value.as_str().into(), UNKNOWN);
                }
            }
        }
    }
    columns
}

/// `expr` without parentheses, casts and collations around it, which keep the name of a column.
fn strip_casts(expr: &SQLExpr) -> &SQLExpr {
    match strip_nested(expr) {
        SQLExpr::Cast { expr, .. } | SQLExpr::Collate { expr, .. } => strip_casts(expr),
        expr => expr,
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

/// The names that a PIVOT or UNPIVOT gives to its new columns.
fn pivot_names(factor: &TableFactor) -> Vec<PlSmallStr> {
    let aliases = |exprs: &[ExprWithAlias]| -> Vec<PlSmallStr> {
        let aliases = exprs.iter().filter_map(|expr| expr.alias.as_ref());
        aliases.map(|alias| alias.value.as_str().into()).collect()
    };
    match factor {
        TableFactor::Pivot {
            aggregate_functions,
            value_source,
            ..
        } => {
            let mut names = aliases(aggregate_functions);
            if let PivotValueSource::List(values) = value_source {
                names.extend(aliases(values));
            }
            names
        },
        TableFactor::Unpivot { value, name, .. } => {
            let mut names = names_read(value);
            names.push(name.value.as_str().into());
            names
        },
        _ => Vec::new(),
    }
}

fn table_alias(factor: &TableFactor) -> Option<&TableAlias> {
    match factor {
        TableFactor::Table { alias, .. }
        | TableFactor::Derived { alias, .. }
        | TableFactor::TableFunction { alias, .. }
        | TableFactor::Function { alias, .. }
        | TableFactor::UNNEST { alias, .. }
        | TableFactor::NestedJoin { alias, .. }
        | TableFactor::Pivot { alias, .. }
        | TableFactor::Unpivot { alias, .. } => alias.as_ref(),
        _ => None,
    }
}

/// The CTEs of `ctes` that `query` reads, the nearest one first, as the WITHs that define them.
/// `None` if one of them is not known yet.
fn read_ctes(ctes: &Ctes, query: &Query) -> Option<Vec<(bool, Vec<SQLCte>)>> {
    let names: Vec<String> = Binder::visible_ctes(ctes)
        .map(|cte| cte.name.to_ascii_lowercase())
        .collect();
    let read_by = |query: &Query| {
        referenced_ctes(query, &names)
            .into_iter()
            .map(|i| &names[i])
    };
    let mut read: PlHashSet<&String> = read_by(query).collect();
    let mut with_clauses: Vec<(bool, Vec<SQLCte>)> = Vec::new();
    for (cte, name) in Binder::visible_ctes(ctes).zip(&names) {
        if !read.remove(name) {
            continue;
        }
        let (ast, recursive) = cte.ast.as_deref()?;
        read.extend(read_by(&ast.query));
        let is_named = |other: &SQLCte| other.alias.name.value.eq_ignore_ascii_case(name);
        match with_clauses.last_mut() {
            Some((last, ctes)) if last == recursive && !ctes.iter().any(is_named) => {
                ctes.push(ast.clone())
            },
            _ => with_clauses.push((*recursive, vec![ast.clone()])),
        }
    }
    Some(with_clauses)
}

/// Whether `order_by` is `ORDER BY ALL`.
fn is_order_by_all(order_by: &OrderBy) -> bool {
    matches!(&order_by.kind, OrderByKind::Expressions(exprs)
        if matches!(exprs.as_slice(), [OrderByExpr { expr: SQLExpr::Identifier(name), .. }]
            if name.value.eq_ignore_ascii_case("ALL")))
}

/// The alias of `factor`, if the binder can set it.
fn factor_alias(factor: &mut TableFactor) -> Option<&mut Option<TableAlias>> {
    let is_series = matches!(factor, TableFactor::UNNEST { .. }) || series_call(factor).is_some();
    let alias = match factor {
        TableFactor::Table { alias, .. }
        | TableFactor::Derived { alias, .. }
        | TableFactor::UNNEST { alias, .. }
        | TableFactor::Pivot { alias, .. }
        | TableFactor::Unpivot { alias, .. } => alias,
        TableFactor::NestedJoin { alias, .. } if alias.is_some() => alias,
        _ => return None,
    };
    // The alias of a series also names its column, if it has no name of its own.
    let names_column = is_series && alias.as_ref().is_none_or(|alias| alias.columns.is_empty());
    (!names_column).then_some(alias)
}
