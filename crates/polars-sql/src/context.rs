use std::borrow::Cow;
use std::ops::{ControlFlow, Deref};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use chrono::{NaiveDateTime, SubsecRound};
use polars_catalog::{TableBinding, TableIdent, TableRef};
use polars_core::prelude::*;
use polars_core::utils::{match_struct_fields, try_get_supertype};
use polars_defs::expr::RoundMode;
#[cfg(feature = "asof_join")]
use polars_defs::join::{AsOfOptions, AsofStrategy};
use polars_defs::join::{JoinArgs, JoinCoalesce, JoinType, MaintainOrderJoin};
use polars_error::SqlLocationKind;
use polars_io::cloud::DefaultCredentialProvider;
use polars_lazy::prelude::*;
use polars_plan::dsl::function_expr::StructFunction;
use polars_plan::plans::visitor::TreeWalker;
use polars_plan::plans::{
    ExprToIRContext, align_operand_time_zones, align_time_zones, cast_time_zone, holds_timestamp,
    is_elementwise_rec, to_expr_ir, with_time_zones_of,
};
use polars_plan::prelude::*;
use polars_plan::utils::expr_to_leaf_column_names_iter;
use polars_utils::aliases::{PlHashSet, PlIndexSet};
use polars_utils::format_pl_smallstr;
use polars_utils::idx_vec::UnitVec;
use polars_utils::pl_path::PlRefPath;
use polars_utils::unique_id::UniqueId;
use sqlparser::ast::{
    AlterColumnOperation, AlterTable, AlterTableOperation, Assignment, AssignmentTarget,
    BinaryOperator as SQLBinaryOperator, CopyLegacyOption, CopyOption, CopySource, CopyTarget,
    CreateTable, CreateTableLikeKind, CreateTableOptions, CreateView, Cte, Delete, Distinct,
    DropBehavior, ExcludeSelectItem, Expr as SQLExpr, Fetch, FromTable, Function, FunctionArg,
    FunctionArgExpr, FunctionArguments, GroupByExpr, HiveDistributionStyle, HiveFormat, Ident,
    IdentWithAlias, Insert, Join, JoinConstraint, JoinOperator, LimitClause, Merge, MergeAction,
    MergeClause, MergeClauseKind, MergeInsertExpr, MergeInsertKind, MergeUpdateExpr,
    MergeUpdateKind, NamedWindowDefinition, NamedWindowExpr, ObjectName, ObjectNamePart,
    ObjectType, OrderBy, OrderByKind, OutputClause, Query, RenameSelectItem, SchemaName, Select,
    SelectFlavor, SelectItem, SelectItemQualifiedWildcardKind, Set, SetExpr, SetOperator,
    SetQuantifier, Spanned, SqlOption, Statement, TableAlias, TableAliasColumnDef, TableFactor,
    TableObject, TableWithJoins, Truncate, TruncateTableTarget, UnaryOperator as SQLUnaryOperator,
    Update, Use, Value as SQLValue, ValueWithSpan, Values, Visit, Visitor, VisitorMut,
    WildcardAdditionalOptions, WindowSpec, WindowType, With,
};
use sqlparser::tokenizer::Token;

use crate::action::{
    AddRows, CatalogAction, Change, ContextChange, ContextEdit, SqlAction, TableContents,
    TableEdit, Target,
};
use crate::attach::{Attach, AttachStatement};
use crate::binder::{internal_name, is_outer_name, join_suffix};
use crate::catalog::{
    CallArg, CallParts, CatalogAlter, CatalogNamespace, CatalogRead, CatalogRegistry,
    CatalogSpellings, CatalogStatement, CatalogTable, CurrentCatalog, MergeClausePlan, MergePlan,
    MergeSourcePlan, Owner, PartitionOverwrite, RewrittenName, alter_table_column,
    alter_table_properties, ambiguous_name_error, call_parts, create_schema_options,
    create_table_columns, create_table_options, create_table_partitioning, display_name,
    hint_unsupported_part, is_built_in, name_parts, name_position, partition_entries,
    refuse_at_alias, refuse_at_name, rewrite_catalog_names, set_partitioning, set_sort_order,
    table_name_parts,
};
use crate::copy::{self, CopyToStdout};
use crate::dyn_visit::{self, visit_expressions, visit_expressions_mut};
use crate::function_registry::{DefaultFunctionRegistry, FunctionRegistry};
use crate::functions::{
    PolarsSQLFunctions, UNNEST_OPTIONS, is_builtin_function, is_random, random_once,
};
use crate::group_context::{
    AggregateOutputs, GroupContextSplitter, OutputNames, assume_groups_have_rows,
    check_columns_in_aggregates, has_marked_aggregate, has_random_outside_aggregates,
    has_subquery_outside_aggregates, has_windows_over_aggregates, is_marked_aggregate,
    strip_aggregate_marks,
};
use crate::grouping_sets::{
    GroupingCall, GroupingSets, bind_stored_keys, canonicalize_keys, contains_grouping_placeholder,
    expand_grouping_sets, is_grouping_placeholder, new_placeholder,
};
use crate::iceberg_alter::{self, IcebergAlter, IcebergAlterOp, OtherStatement};
use crate::join_keys::{distinct_key_names, sql_join_key_pair, sql_join_where_predicate};
use crate::lateral::series_call;
use crate::location::{
    complete_location, locate, locate_in_expanded, locate_in_statement, without_positions,
};
use crate::macros::{
    MacroStatement, Macros, check_macro, is_callable_name, mark_key_values,
    unparenthesize_positions,
};
use crate::params::{QueryParams, bind_params, check_no_params};
use crate::positional_join::{has_positional_join, is_positional_join};
use crate::show::{
    ShowParts, check_show_keywords, show_schemas_parts, show_tables_parts, sql_name,
};
use crate::sql_expr::{
    convert_int_literal_for_string, is_string_expr, order_by_sort_options, parse_sql_array,
    parse_sql_expr, resolve_compound_identifier, resolve_expr_dtype, round_for_cast,
    series_from_literals, sql_parser,
};
use crate::sql_visitors::{
    QualifyExpression, TableIdentifierCollector, alias_reads, check_ambiguous_column,
    check_for_ambiguous_column_refs, collect_grouping_calls, contains_random, draws_random_per_row,
    expr_contains_scalar_subquery, expr_contains_subquery, expr_has_window_functions,
    expr_references_any_column, expr_refers_to_table, referenced_ctes, selects_columns,
    sql_expr_cols_all_in_schema,
};
use crate::subquery::{
    LowerScope, RewriteStage, SubqueryBindings, desugar_quantified_subqueries,
    is_correlated_subquery, quantified_as_exists, row_indexed_once, strip_nested,
};
use crate::subquery_pull_up::{NESTED_PREFIX, builtin_aggregate_call, select_values};
use crate::table_functions::{
    PolarsTableFunctions, expand_home_dir, is_quoted_location, path_cloud_options, quoted_file,
    quoted_path,
};
use crate::time_travel::{
    VersionSpec, is_version_part, refuse_write_versions, split_version, take_write_version,
    unversioned_key, with_version,
};
use crate::time_zones::{align_frames, align_values};
use crate::types::{map_sql_dtype_to_polars, sql_type_name};
use crate::{attached, col, secrets, unique_column_name};

#[derive(Clone)]
pub struct TableInfo {
    pub(crate) frame: LazyFrame,
    pub(crate) name: PlSmallStr,
    pub(crate) schema: Arc<Schema>,
    /// The relations joined into `frame`, by `RelationName::key`.
    pub(crate) relations: Vec<String>,
}

/// An `ORDER BY` clause pointed at the aggregated frame, with the named
/// aggregates the `GROUP BY` has to add for it.
type ResolvedOrderBy = (Option<OrderBy>, Vec<(PlSmallStr, Expr)>);
/// A right operand and the quantifier of the operation that introduces it.
type SetOperand<'a> = (SetQuantifier, &'a SetExpr);
/// The table, `SET` columns with their values, and `WHERE` of an `UPDATE`.
type UpdateParts<'a> = (
    &'a TableWithJoins,
    Vec<(String, SQLExpr)>,
    Option<&'a SQLExpr>,
);

/// The stack kept free for the walks over a query's AST that do not grow the stack, such as
/// clones. These walks go as deep as the parser's recursion limit allows.
const QUERY_RED_ZONE: usize = if cfg!(debug_assertions) {
    8 << 20
} else {
    2 << 20
};

/// Runs `f` with at least [`QUERY_RED_ZONE`] of stack free.
fn with_query_stack<R>(f: impl FnOnce() -> R) -> R {
    stacker::maybe_grow(QUERY_RED_ZONE, 4 * QUERY_RED_ZONE, f)
}

/// Columns of a catalog `MERGE`'s frames; the Python side uses the same names.
const MERGE_FILE: &str = "__polars_merge_file";
const MERGE_POS: &str = "__polars_merge_pos";
const MERGE_SOURCE_ROW: &str = "__polars_merge_s";
const MERGE_ACTION: &str = "__polars_merge_action";
/// The name a catalog `MERGE`'s collected source is planned under.
const MERGE_SOURCE: &str = "__polars_merge_source";

/// What a `WHEN` clause of a `MERGE` does, with its tuple assignments flattened.
enum MergeActionParts {
    Update(Vec<(String, SQLExpr)>),
    Delete,
    Nothing,
    Insert {
        columns: Option<Vec<String>>,
        values: Vec<SQLExpr>,
    },
}

/// A `WHEN` clause of a `MERGE`, numbered as written from 1.
struct MergeClauseParts {
    number: usize,
    predicate: Option<SQLExpr>,
    action: MergeActionParts,
}

/// The target, source, `ON` and `WHEN` clauses of a `MERGE`, by clause kind.
struct MergeParts<'a> {
    target: &'a TableFactor,
    source: &'a TableFactor,
    on: &'a SQLExpr,
    matched: Vec<MergeClauseParts>,
    not_matched: Vec<MergeClauseParts>,
}

/// The relations and schemas that a `MERGE`'s column names resolve against.
struct MergeScope<'a> {
    target: &'a RelationName,
    source: &'a RelationName,
    target_schema: &'a Schema,
    source_schema: &'a Schema,
}

/// The relation(s) whose columns an expression of a `MERGE` reads.
#[derive(Clone, Copy, PartialEq, Debug)]
enum MergeSide {
    Neither,
    Target,
    Source,
    Both,
}

impl MergeSide {
    fn and(self, other: MergeSide) -> MergeSide {
        match (self, other) {
            (MergeSide::Neither, side) | (side, MergeSide::Neither) => side,
            (a, b) if a == b => a,
            _ => MergeSide::Both,
        }
    }
}

/// For SELECT projection items; helps simplify any required disambiguation.
enum ProjectionItem {
    QualifiedExprs(PlSmallStr, Vec<Expr>),
    /// The `bool` marks whether the expr here came from an explicit `AS` alias.
    /// In that case there is only 1 item in the vec; only `SELECT *` produces
    /// multiple expressions.
    Exprs(Vec<Expr>, bool),
}

/// Extract the output column name from an expression (if it has one).
fn expr_output_name(expr: &Expr) -> Option<&PlSmallStr> {
    match expr {
        Expr::Column(name) | Expr::Alias(_, name) => Some(name),
        _ => None,
    }
}

/// Disambiguate qualified wildcard columns that conflict with each other or other projections.
fn disambiguate_projection_cols(
    items: Vec<ProjectionItem>,
    schema: &Schema,
) -> PolarsResult<Vec<(Expr, bool)>> {
    // Establish qualified wildcard names (with counts), and other expression names
    let mut qualified_wildcard_names: PlHashMap<PlSmallStr, usize> = PlHashMap::new();
    let mut other_names: PlHashSet<PlSmallStr> = PlHashSet::new();
    for item in &items {
        match item {
            ProjectionItem::QualifiedExprs(_, exprs) => {
                for expr in exprs {
                    if let Some(name) = expr_output_name(expr) {
                        *qualified_wildcard_names.entry(name.clone()).or_insert(0) += 1;
                    }
                }
            },
            ProjectionItem::Exprs(exprs, _) => {
                for expr in exprs {
                    if let Some(name) = expr_output_name(expr) {
                        other_names.insert(name.clone());
                    }
                }
            },
        }
    }

    // Names requiring disambiguation (duplicates across wildcards, eg: `tbl1.*`,`tbl2.*`)
    let needs_suffix: PlHashSet<PlSmallStr> = qualified_wildcard_names
        .into_iter()
        .filter(|(name, count)| *count > 1 || other_names.contains(name))
        .map(|(name, _)| name)
        .collect();

    // Output, applying suffixes where needed
    let mut result: Vec<(Expr, bool)> = Vec::new();
    for item in items {
        match item {
            ProjectionItem::QualifiedExprs(tbl_name, exprs) if !needs_suffix.is_empty() => {
                for expr in exprs {
                    if let Some(name) = expr_output_name(&expr) {
                        if needs_suffix.contains(name) {
                            let suffixed =
                                format_pl_smallstr!("{}{}", name, join_suffix(&tbl_name));
                            if schema.contains(suffixed.as_str()) {
                                // RENAME can give a column the name of another one.
                                let expr = match strip_outer_alias(&expr) {
                                    Expr::Column(name) if name == suffixed => Expr::Column(name),
                                    e => e.alias(suffixed),
                                };
                                result.push((expr, false));
                                continue;
                            }
                            if other_names.contains(name) {
                                polars_bail!(
                                    SQLInterface:
                                    "column '{}' is duplicated in the SELECT (explicitly, and via the `*` wildcard)", name
                                );
                            }
                        }
                    }
                    result.push((expr, false));
                }
            },
            ProjectionItem::QualifiedExprs(_, exprs) => {
                result.extend(exprs.into_iter().map(|e| (e, false)));
            },
            ProjectionItem::Exprs(exprs, is_explicit_alias) => {
                result.extend(exprs.into_iter().map(|e| (e, is_explicit_alias)));
            },
        }
    }
    Ok(result)
}

/// Assign unique output names to SELECT-list projections that would otherwise collide.
///
/// SQL allows repeated and derived output names in a SELECT list; Polars frames do not.
/// The first projection to claim a name keeps it, and a later unaliased projection that
/// collides gets a `name:n` suffix. Two cases are deliberately left to collide: explicit
/// `AS` aliases, which are never renamed (`SELECT 1 AS x, 2 AS x`), and an unaliased
/// column that repeats the one already holding the name (`SELECT a, a`), which is a
/// duplicate selection rather than an incidental clash.
fn disambiguate_output_names(exprs: Vec<(Expr, bool)>, schema: &Schema) -> PolarsResult<Vec<Expr>> {
    let protected: PlHashSet<PlSmallStr> = exprs
        .iter()
        .filter(|(_, is_explicit_alias)| *is_explicit_alias)
        .map(|(e, _)| Ok(e.to_field(schema)?.name))
        .collect::<PolarsResult<_>>()?;

    let mut used: PlHashSet<PlSmallStr> = PlHashSet::new();
    let mut claimed: PlHashMap<PlSmallStr, Expr> = PlHashMap::new();
    let mut result = Vec::with_capacity(exprs.len());
    for (expr, is_explicit_alias) in exprs {
        let name = expr.to_field(schema)?.name;
        let is_column = match &expr {
            Expr::Column(_) => true,
            // A column the join resolution renamed back to its SQL name.
            Expr::Alias(inner, _) => {
                matches!(&**inner, Expr::Column(name) if !is_grouping_placeholder(name))
            },
            _ => false,
        };
        let verbatim_repeat =
            is_column && claimed.get(&name).is_some_and(|claimant| claimant == &expr);
        if is_explicit_alias
            || verbatim_repeat
            || (!used.contains(&name) && !protected.contains(&name))
        {
            if !is_explicit_alias {
                claimed.entry(name.clone()).or_insert_with(|| expr.clone());
            }
            used.insert(name);
            result.push(expr);
        } else {
            let mut n = 1usize;
            let unique_name = loop {
                let candidate = format_pl_smallstr!("{}:{}", name, n);
                if !used.contains(&candidate) && !protected.contains(&candidate) {
                    break candidate;
                }
                n += 1;
            };
            used.insert(unique_name.clone());
            claimed.insert(unique_name.clone(), expr.clone());
            result.push(expr.alias(unique_name));
        }
    }
    Ok(result)
}

/// What to do with the rows whose WHERE predicate evaluates to true.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FilterMode {
    /// `SELECT ... WHERE`: keep exactly the rows where the predicate is true
    /// (rows where it is false or NULL are dropped).
    KeepTrue,
    /// `DELETE ... WHERE`: drop exactly the rows where the predicate is true
    /// (rows where it is false or NULL are kept).
    RemoveTrue,
}

/// The registered tables of a context, by name, each with the revision it was registered at.
/// A copy shares the maps until either is changed.
#[derive(Clone, Default)]
pub(crate) struct Tables {
    frames: Arc<PlHashMap<String, LazyFrame>>,
    revisions: Arc<PlHashMap<String, u64>>,
    /// A frame that reads of table `.0` give in place of its plan.
    cached: Option<(String, LazyFrame)>,
}

impl Tables {
    fn new(frames: PlHashMap<String, LazyFrame>) -> Self {
        let revisions = frames
            .keys()
            .map(|key| (key.clone(), next_revision()))
            .collect();
        Self {
            frames: Arc::new(frames),
            revisions: Arc::new(revisions),
            cached: None,
        }
    }

    /// Register `lf` as table `key`, at a new revision.
    pub(crate) fn insert(&mut self, key: String, lf: LazyFrame) {
        self.forget_cached(&key);
        Arc::make_mut(&mut self.revisions).insert(key.clone(), next_revision());
        Arc::make_mut(&mut self.frames).insert(key, lf);
    }

    pub(crate) fn remove(&mut self, key: &str) -> Option<LazyFrame> {
        self.forget_cached(key);
        Arc::make_mut(&mut self.revisions).remove(key);
        Arc::make_mut(&mut self.frames).remove(key)
    }

    fn forget_cached(&mut self, key: &str) {
        if self
            .cached
            .as_ref()
            .is_some_and(|(cached, _)| cached == key)
        {
            self.cached = None;
        }
    }

    /// The key of the table `name` refers to (see `key_ignoring_case`).
    fn key(&self, name: &str) -> PolarsResult<Option<&String>> {
        key_ignoring_case(&self.frames, name)
    }

    fn get(&self, key: &str) -> Option<&LazyFrame> {
        match &self.cached {
            Some((cached, lf)) if cached == key => Some(lf),
            _ => self.frames.get(key),
        }
    }

    fn get_ignoring_case(&self, name: &str) -> PolarsResult<Option<&LazyFrame>> {
        Ok(self.key(name)?.and_then(|key| self.get(key)))
    }

    fn keys(&self) -> impl Iterator<Item = &String> {
        self.frames.keys()
    }

    fn iter(&self) -> impl Iterator<Item = (&String, &LazyFrame)> {
        self.frames.iter().map(|(key, lf)| match &self.cached {
            Some((cached, cached_lf)) if cached == key => (key, cached_lf),
            _ => (key, lf),
        })
    }

    fn values(&self) -> impl Iterator<Item = &LazyFrame> {
        self.iter().map(|(_, lf)| lf)
    }

    /// The revision of table `key`: a table registered again under the same name gets a new one.
    fn revision(&self, key: &str) -> Option<u64> {
        self.revisions.get(key).copied()
    }
}

fn next_revision() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Tables read by path, by their path and version.
type TableDatasets = PlHashMap<(PlRefPath, Option<TableVersion>), Arc<TableDataset>>;

/// The SQLContext is the main entry point for executing SQL queries.
#[derive(Clone)]
pub struct SQLContext {
    pub(crate) table_map: Arc<RwLock<Tables>>,
    /// The views, by name. A view is planned again by each statement that reads it.
    views: Arc<RwLock<PlHashMap<String, Arc<View>>>>,
    /// The plans of the views the current statement reads, shared by all its contexts.
    pub(crate) view_frames: Arc<Mutex<PlHashMap<String, LazyFrame>>>,
    /// The tables that the current statement reads by path, shared by all its contexts.
    table_datasets: Arc<Mutex<TableDatasets>>,
    /// The views being planned, outermost first.
    views_in_progress: Vec<String>,
    pub(crate) function_registry: Arc<dyn FunctionRegistry>,
    /// Set once a caller installs their own registry; user-defined functions cannot be
    /// carried in the DSL, so such a context resolves its queries eagerly.
    custom_function_registry: bool,
    /// Whether SQL may read files and URLs, through table functions or quoted paths.
    pub(crate) allow_file_reads: bool,
    /// Whether SQL may write files and URLs, through `COPY`.
    allow_file_writes: bool,
    /// The credential provider of the paths the current statement reads or writes.
    pub(crate) default_credential_provider: Option<DefaultCredentialProvider>,
    file_writes_disabled_by: Option<String>,
    pub(crate) lp_arena: Arena<IR>,
    pub(crate) expr_arena: Arena<AExpr>,

    cte_map: PlHashMap<String, LazyFrame>,
    table_aliases: PlHashMap<String, String>,
    /// Relations the current `FROM` declares (once per occurrence), which are the
    /// only ones a qualified column may name.
    active_relations: Vec<RelationName>,
    joined_aliases: PlHashMap<String, PlHashMap<String, String>>,
    /// The current statement's FROM items that are not tables, read only by qualified columns.
    pub(crate) from_item_frames: PlHashMap<String, LazyFrame>,
    /// A FROM item planned ahead with its plan, which the next `get_table` of that item takes.
    pub(crate) planned_from_item: Option<(TableFactor, (String, LazyFrame))>,
    join_base: Option<JoinBase>,
    /// The (joined table, column) pairs of the USING clauses of the joins processed so far in
    /// the current join chain.
    join_using_cols: Vec<(String, String)>,
    /// The values of uncorrelated `EXISTS` subqueries that were planned while lowering,
    /// taken when the `EXISTS` expression is parsed.
    pub(crate) exists_values: Vec<(Query, Expr)>,
    pub(crate) named_windows: PlHashMap<String, WindowSpec>,
    pub(crate) group_scope: GroupScope,
    /// The attached catalogs.
    catalogs: CatalogRegistry,
    /// Scans of the catalog tables the current statement reads, by full name. Looked up after
    /// CTEs and registered tables.
    catalog_tables: PlHashMap<String, LazyFrame>,
    /// The catalog table names of a deferred statement, as written and in full; used to rewrite
    /// the statement again when it is parsed from its text.
    catalog_names: Vec<RewrittenName>,
    /// The names the current statement wrote for its catalog tables, by position.
    catalog_spellings: CatalogSpellings,
    /// The UTC time that `CURRENT_DATE` and friends read in the current statement, set on
    /// first use. Shared with the contexts of its subqueries.
    statement_time: Arc<OnceLock<NaiveDateTime>>,
    /// Whether a qualifier may only name a relation that a `FROM` declares, also before any
    /// `FROM` is processed. Kept by the contexts of subqueries.
    pub(crate) strict_relations: bool,
    /// How many subqueries enclose this scope. CTEs, derived tables and set operands don't
    /// count: they read no enclosing scope.
    pub(crate) nesting: usize,
    /// The aliases of the SELECT items parsed so far in the current SELECT list, which a later
    /// item reads when no input column has the name.
    pub(crate) select_aliases: PlHashMap<PlSmallStr, Expr>,
    /// The values of the current statement's parameters that have no SQL literal form, by
    /// placeholder (see `bind_params`).
    pub(crate) params: Arc<PlHashMap<PlSmallStr, Scalar>>,
    /// The number of lambdas around the expression being parsed.
    pub(crate) lambda_depth: usize,
    macros: Macros,
    /// Whether the current statement has macro bodies expanded into it, whose positions are in
    /// the text that created the macro.
    expanded_macros: bool,
    /// What `INSERT OVERWRITE` of a catalog table replaces (`SET partition_overwrite`).
    partition_overwrite: PartitionOverwrite,
    /// Whether the context runs one statement, which a `SET` or `USE` would not outlive.
    single_statement: bool,
}

/// The query of a view and the names it gives the query's columns.
pub(crate) struct View {
    query: Query,
    alias: TableAlias,
}

/// The first relation of the current `FROM` and the (joined table, column) pairs
/// of its USING clauses. With `joined_aliases` this tells whether an unqualified
/// column is ambiguous.
#[derive(Clone)]
struct JoinBase {
    table_name: String,
    using_cols: Vec<(String, String)>,
}

/// State of the query block being executed that its `GROUP BY` binds.
#[derive(Clone, Default)]
pub(crate) struct GroupScope {
    /// Whether the aggregate calls being parsed are marked (see `AGGREGATE_MARKS`): in the
    /// clauses that run in the group context of the block. Marked calls cannot be nested.
    pub(crate) mark_aggregates: bool,
    /// Whether the inputs of a window function are being parsed. Aggregates there are
    /// marked too.
    pub(crate) in_window: bool,
    /// `GROUPING()` calls parsed in the block.
    grouping_calls: Vec<GroupingCall>,
    /// Whether an empty `OVER ()` being parsed must stay distinguishable from an
    /// aggregate: in the clauses that feed the `GROUP BY` (cleared once the clauses
    /// that run on the aggregated frame are parsed), and in the SELECT list.
    pub(crate) mark_whole_frame_windows: bool,
    /// Partition column standing for an empty `OVER ()` parsed in such a clause,
    /// until the window is separated from the aggregates.
    whole_frame_partition: Option<PlSmallStr>,
    /// Placeholders of the scalar subqueries in the value arguments and the FILTER of
    /// aggregates, which are read once per row (see `broadcast_subqueries_in_inputs`). A
    /// subquery in a parameter, as the separator of STRING_AGG, is read once.
    pub(crate) subqueries_read_per_row: PlHashSet<PlSmallStr>,
    /// The plan of each scalar subquery resolved in the block, by placeholder, for a block
    /// that reads it again after aggregating.
    subquery_plans: PlHashMap<PlSmallStr, LazyFrame>,
    /// The types of the SELECT aliases that the clause being parsed can read. They are only
    /// used to infer types, so that a selector does not match them.
    alias_types: Schema,
}

impl Default for SQLContext {
    fn default() -> Self {
        crate::register_sql_resolver();
        Self {
            function_registry: Arc::new(DefaultFunctionRegistry {}),
            custom_function_registry: false,
            allow_file_reads: true,
            allow_file_writes: true,
            file_writes_disabled_by: None,
            default_credential_provider: None,
            table_map: Default::default(),
            views: Default::default(),
            macros: Default::default(),
            expanded_macros: false,
            view_frames: Default::default(),
            table_datasets: Default::default(),
            views_in_progress: Default::default(),
            cte_map: Default::default(),
            table_aliases: Default::default(),
            active_relations: Default::default(),
            joined_aliases: Default::default(),
            from_item_frames: Default::default(),
            planned_from_item: None,
            join_base: None,
            join_using_cols: Default::default(),
            exists_values: Default::default(),
            named_windows: Default::default(),
            group_scope: Default::default(),
            lp_arena: Default::default(),
            expr_arena: Default::default(),
            catalogs: Default::default(),
            catalog_tables: Default::default(),
            catalog_names: Default::default(),
            catalog_spellings: Default::default(),
            statement_time: Default::default(),
            strict_relations: false,
            nesting: 0,
            select_aliases: Default::default(),
            params: Default::default(),
            lambda_depth: 0,
            partition_overwrite: Default::default(),
            single_statement: false,
        }
    }
}

impl SQLContext {
    /// Create a new SQLContext.
    /// ```rust
    /// # use polars_sql::SQLContext;
    /// # fn main() {
    /// let ctx = SQLContext::new();
    /// # }
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Get the names of all registered tables and views, in sorted order.
    pub fn get_tables(&self) -> Vec<String> {
        let mut tables = Vec::from_iter(self.table_map.read().unwrap().keys().cloned());
        tables.extend(self.views.read().unwrap().keys().cloned());
        tables.sort_unstable();
        tables
    }

    /// Register a [`LazyFrame`] as a table in the SQLContext, replacing the views of the same name
    /// ignoring case.
    /// ```rust
    /// # use polars_sql::SQLContext;
    /// # use polars_core::prelude::*;
    /// # use polars_lazy::prelude::*;
    /// # fn main() {
    ///
    /// let mut ctx = SQLContext::new();
    /// let df = df! {
    ///    "a" =>  [1, 2, 3],
    /// }.unwrap().lazy();
    ///
    /// ctx.register("df", df);
    /// # }
    ///```
    pub fn register(&self, name: &str, lf: LazyFrame) {
        // Tables are locked before views, everywhere both are.
        let mut table_map = self.table_map.write().unwrap();
        let mut views = self.views.write().unwrap();
        views.retain(|key, _| !key.eq_ignore_ascii_case(name));
        table_map.insert(name.to_owned(), lf);
    }

    /// Unregister a [`LazyFrame`] table or a view from the [`SQLContext`].
    pub fn unregister(&self, name: &str) {
        self.table_map.write().unwrap().remove(name);
        self.views.write().unwrap().remove(name);
    }

    /// Attach a catalog under `name`. A table name starting with `name` refers to a table of
    /// this catalog; with `default`, so does a table name that starts with no attached catalog.
    /// A table name without namespace parts gets `default_namespace`. Registered tables and
    /// CTEs take precedence. The same name replaces the catalog with the new `default_namespace`
    /// and options, but keeps its default status: `default = false` never removes the default.
    /// A name that differs from an attached one only in case is an error.
    ///
    /// The catalog only resolves names: the scans of its tables are passed to
    /// [`SQLContext::execute_with_catalog_tables`] (see [`SQLContext::catalog_tables`]).
    pub fn register_catalog(
        &mut self,
        name: &str,
        default_namespace: Option<Vec<String>>,
        default: bool,
    ) -> PolarsResult<()> {
        self.catalogs.register(name, default_namespace, default)
    }

    /// The name of the default catalog, if one is set.
    pub fn default_catalog(&self) -> Option<&str> {
        self.catalogs.default_catalog()
    }

    /// Make the attached catalog `name` (exact, else ignoring case) the default.
    pub fn set_default_catalog(&mut self, name: &str) -> PolarsResult<()> {
        self.catalogs.set_default(name)
    }

    /// The default catalog and the current namespace, which names without them refer to.
    pub fn current_catalog(&self) -> Option<(String, Option<Vec<String>>)> {
        let current = self.catalogs.current()?;
        Some((current.catalog.clone(), current.namespace.clone()))
    }

    /// Set the default catalog and the current namespace, as [`SQLContext::current_catalog`] gave
    /// them; `None` for none.
    pub fn set_current_catalog(
        &mut self,
        current: Option<(String, Option<Vec<String>>)>,
    ) -> PolarsResult<()> {
        self.catalogs
            .set_current(current.map(|(catalog, namespace)| CurrentCatalog { catalog, namespace }))
    }

    /// Detach a catalog that `register_catalog` attached, returning the name it had.
    pub fn unregister_catalog(&mut self, name: &str) -> Option<String> {
        self.try_unregister_catalog(name).ok().flatten()
    }

    /// As [`SQLContext::unregister_catalog`], with an error if `ATTACH` attached it.
    pub fn try_unregister_catalog(&mut self, name: &str) -> PolarsResult<Option<String>> {
        self.catalogs.unregister(name)
    }

    /// The catalogs that `ATTACH` attached, each with a number that identifies it.
    pub fn attached_catalogs(&self) -> Vec<(String, u64)> {
        self.catalogs
            .attached_sources()
            .map(|(name, source)| (name.to_string(), source.id()))
            .collect()
    }

    /// Detach a catalog that `ATTACH` attached, as `DETACH` does.
    pub fn detach_catalog(&mut self, name: &str) -> PolarsResult<()> {
        self.catalogs.detach(name, false)
    }

    /// The tables of registered catalogs that `query` reads, once per table and version.
    pub fn catalog_tables(&self, query: &str) -> PolarsResult<Vec<CatalogRead>> {
        let mut reads = with_query_stack(|| self.catalog_tables_impl(query))?;
        reads.retain(|read| self.catalogs.attached(&read.table.catalog).is_none());
        Ok(reads)
    }

    fn catalog_tables_impl(&self, query: &str) -> PolarsResult<Vec<CatalogRead>> {
        // these ALTER TABLE operations read no table
        let Ok(mut stmt) = iceberg_alter::parse_single_statement_or_alter(query)? else {
            return Ok(Vec::new());
        };
        // The branch a write names is no read.
        take_write_version(&mut stmt)?;
        copy_table_as_query(&mut stmt)?;
        self.macros.expand(&mut stmt)?;
        let mut reads: Vec<CatalogRead> = Vec::new();
        for (written, key) in self.rewrite_catalog_names(&mut stmt)?.0 {
            let (full_name, version) = split_version(&key);
            // The written name decides: `ns.branch_x` can be a ref, `branch_x` (same key) not.
            let ref_suffix = self
                .catalogs
                .resolve(split_version(&written).0)
                .and_then(|table| table.ref_suffix);
            let read = CatalogRead {
                table: CatalogTable {
                    catalog: full_name[0].clone(),
                    identifier: full_name[1..].to_vec(),
                    ref_suffix,
                    branch: None,
                },
                version,
                key: key.clone(),
                ref_spellings_differ: false,
            };
            match reads.iter_mut().find(|r| r.key == read.key) {
                // The caller refuses it only if the name means a ref.
                Some(other) if other.table.ref_suffix != read.table.ref_suffix => {
                    other.ref_spellings_differ = true;
                    if other.table.ref_suffix.is_none() {
                        other.table.ref_suffix = read.table.ref_suffix;
                    }
                },
                Some(_) => {},
                None => reads.push(read),
            }
        }
        Ok(reads)
    }

    /// The catalog statement of `query`, if any, for the caller to perform:
    /// [`SQLContext::execute`] rejects it.
    pub fn catalog_statement(&self, query: &str) -> PolarsResult<Option<CatalogStatement>> {
        with_query_stack(|| self.catalog_statement_impl(query))
    }

    fn catalog_statement_impl(&self, query: &str) -> PolarsResult<Option<CatalogStatement>> {
        Ok(match self.parse_statement(query)? {
            Parsed::Catalog(statement, _) => Some(statement),
            Parsed::Show(_) | Parsed::Macro(_) | Parsed::Attach(_) | Parsed::Context(_) => None,
        })
    }

    /// Parse `query`, and tell whether a catalog performs it. A statement for the context is
    /// returned as parsed.
    fn parse_statement(&self, query: &str) -> PolarsResult<Parsed> {
        let stmt = match iceberg_alter::parse_single_statement_or_alter(query)? {
            Ok(stmt) => stmt,
            Err(OtherStatement::Alter(alter)) => {
                let statement = self.catalog_iceberg_alter(&alter)?;
                self.refuse_attached_targets(&statement)?;
                self.check_unambiguous(&statement)?;
                return Ok(Parsed::Catalog(statement, None));
            },
            Err(OtherStatement::Macro(stmt)) => return Ok(Parsed::Macro(stmt)),
            Err(OtherStatement::Attach(stmt)) => return Ok(Parsed::Attach(stmt)),
        };
        // A query that only reads changes no catalog, also with its macros expanded.
        if is_read_only_query(&stmt) {
            return Ok(Parsed::Context(stmt));
        }
        let mut described = stmt.clone();
        check_show_keywords(query, &described)?;
        // A view expands its macros when it is read, and no view is in a catalog.
        let expanded = !matches!(described, Statement::CreateView(_))
            && self
                .macros
                .expand(&mut described)
                .map_err(|e| locate_in_statement(e, query))?;
        let statement = take_write_version(&mut described)
            .and_then(|branch| {
                let statement = self.describe_catalog_statement(&described)?;
                let Some(statement) = with_write_branch(statement, branch)? else {
                    return Ok(None);
                };
                let lists_attached = self.lists_attached(&statement)?;
                if !lists_attached {
                    self.refuse_attached_targets(&statement)?;
                }
                self.check_unambiguous(&statement)?;
                Ok(Some((statement, lists_attached)))
            })
            .map_err(|e| locate_in_expanded(e, expanded, query))?;
        let Some((statement, lists_attached)) = statement else {
            return Ok(Parsed::Context(stmt));
        };
        if lists_attached {
            return Ok(Parsed::Show(statement));
        }
        let source = match statement {
            CatalogStatement::Insert { .. } | CatalogStatement::CreateTable { .. } => {
                catalog_source(&described)?.map(|query| CatalogSource { query, expanded })
            },
            _ => None,
        };
        Ok(Parsed::Catalog(statement, source))
    }

    /// Whether `statement` is a `SHOW` of attached catalogs. An error if it also lists registered
    /// ones.
    fn lists_attached(&self, statement: &CatalogStatement) -> PolarsResult<bool> {
        if !matches!(
            statement,
            CatalogStatement::ShowTables { .. } | CatalogStatement::ShowSchemas { .. }
        ) {
            return Ok(false);
        }
        let (catalogs, _) = statement.targets();
        let attached = (catalogs.iter())
            .filter(|catalog| self.catalogs.attached(catalog).is_some())
            .count();
        polars_ensure!(
            attached == 0 || attached == catalogs.len(),
            SQLInterface: "`SHOW SCHEMAS` cannot list catalogs that ATTACH attached together with registered ones; write `SHOW SCHEMAS IN <catalog>`"
        );
        Ok(attached > 0)
    }

    /// Blocking.
    fn show_attached(
        &self,
        statement: &CatalogStatement,
        params: &QueryParams,
    ) -> PolarsResult<LazyFrame> {
        polars_ensure!(
            params.is_empty(),
            SQLInterface: "query parameters are not supported in a SHOW statement"
        );
        let catalog = |name: &str| match self.catalogs.attached(name) {
            Some((catalog, _)) => Ok(catalog.as_ref()),
            None => Err(polars_err!(SQLInterface: "catalog '{}' is not attached", name)),
        };
        let lf = match statement {
            CatalogStatement::ShowTables {
                name,
                namespace,
                pattern,
            } => attached::show_tables(
                catalog(&namespace.catalog)?,
                name,
                namespace,
                pattern.as_ref(),
            )?,
            CatalogStatement::ShowSchemas {
                parents,
                current,
                pattern,
            } => {
                let parents = (parents.iter())
                    .map(|parent| Ok((catalog(&parent.catalog)?, parent)))
                    .collect::<PolarsResult<Vec<_>>>()?;
                attached::show_schemas(parents, current.as_ref(), pattern.as_ref())?
            },
            _ => unreachable!("`lists_attached` gives only SHOW statements"),
        };
        Ok(lf)
    }

    /// Error for a statement on a catalog that `ATTACH` attached: those are read only.
    fn refuse_attached_targets(&self, statement: &CatalogStatement) -> PolarsResult<()> {
        let (catalogs, what) = statement.targets();
        for catalog in catalogs {
            polars_ensure!(
                self.catalogs.attached(catalog).is_none(),
                SQLInterface: "{} is not supported for catalog '{}', which ATTACH attached to read its tables only",
                what, catalog
            );
        }
        Ok(())
    }

    fn describe_catalog_statement(
        &self,
        stmt: &Statement,
    ) -> PolarsResult<Option<CatalogStatement>> {
        match stmt {
            Statement::Drop {
                object_type: ObjectType::Table,
                ..
            } => {},
            Statement::CreateTable(create_table) if !create_table.temporary => {
                return self.catalog_create_table(create_table);
            },
            Statement::AlterTable(alter) => return self.catalog_alter_table(alter),
            Statement::Insert(insert) => return self.catalog_insert(insert, None),
            Statement::Truncate(truncate) => return self.catalog_truncate(truncate),
            Statement::Delete(delete) => return self.catalog_delete(delete),
            Statement::Update(update) => return self.catalog_update(update),
            Statement::Merge(merge) => return self.catalog_merge(merge),
            Statement::Call(function) => return self.catalog_call(function).map(Some),
            Statement::ShowTables { .. } => return self.catalog_show_tables(stmt),
            Statement::ShowSchemas { .. } => return self.catalog_show_schemas(stmt),
            Statement::Query(query) => {
                let insert = match query.body.as_ref() {
                    SetExpr::Insert(Statement::Insert(insert)) => insert,
                    SetExpr::Update(_) => {
                        polars_bail!(SQLInterface: "UPDATE does not support a WITH clause")
                    },
                    SetExpr::Delete(_) => {
                        polars_bail!(SQLInterface: "DELETE does not support a WITH clause")
                    },
                    SetExpr::Merge(_) => polars_bail!(
                        SQLInterface: "WITH before MERGE is not yet supported; put the WITH clause inside a subquery in USING"
                    ),
                    _ => return Ok(None),
                };
                return self.catalog_insert(insert, Some(query));
            },
            Statement::CreateSchema { .. } => {
                let (name, if_not_exists, options) = create_schema_parts(stmt)?;
                let Some((name, namespace)) = self.catalog_schema_target(name)? else {
                    return Ok(None);
                };
                return Ok(Some(CatalogStatement::CreateSchema {
                    name,
                    namespace,
                    if_not_exists,
                    properties: create_schema_options(options)?,
                }));
            },
            Statement::Drop {
                object_type: ObjectType::Schema,
                ..
            } => {
                let (name, if_exists) = drop_schema_parts(stmt)?;
                return Ok(self.catalog_schema_target(name)?.map(|(name, namespace)| {
                    CatalogStatement::DropSchema {
                        name,
                        namespace,
                        if_exists,
                    }
                }));
            },
            _ => return Ok(None),
        }
        let (names, if_exists, purge) = drop_table_parts(stmt)?;
        Ok(self
            .catalog_drop_target(names, purge)?
            .map(|(name, table)| CatalogStatement::DropTable {
                name,
                table,
                if_exists,
                purge,
            }))
    }

    /// The catalog table that a `CREATE TABLE` of `name` creates, resolved as in a read; `None`
    /// for a registered table. A name that a catalog applies to but gives no namespace is an
    /// error, so it doesn't silently create a registered table.
    fn catalog_create_target(&self, name: &ObjectName) -> PolarsResult<Option<CatalogTable>> {
        let Some(parts) = name_parts(name) else {
            return Ok(None);
        };
        let named = self.catalogs.named_catalog(&parts);
        let Some(catalog) = named.or(self.catalogs.default_catalog()) else {
            return Ok(None);
        };
        if let Some(table) = self.catalogs.resolve(&parts) {
            check_is_no_local_read(name)?;
            refuse_at_name(name)?;
            return Ok(Some(table));
        }
        let temp_hint = match named {
            Some(_) => "",
            None => ", or use `CREATE TEMP TABLE` for a local table",
        };
        polars_bail!(
            SQLInterface: "table '{}' has no namespace: catalog '{}' has no default namespace; write '{}.<namespace>.{}'{}",
            display_name(&parts), catalog, catalog, parts.last().unwrap(), temp_hint
        )
    }

    /// The catalog statement of a `SHOW TABLES IN <schema>`, if catalogs are attached.
    fn catalog_show_tables(&self, stmt: &Statement) -> PolarsResult<Option<CatalogStatement>> {
        let ShowParts { parent, pattern } = show_tables_parts(stmt)?;
        let Some(parent) = parent.filter(|_| !self.catalogs.is_empty()) else {
            return Ok(None);
        };
        if let Some(parts) = name_parts(parent)
            && let [one] = parts.as_slice()
            && let Some(catalog) = self.catalogs.catalog_name(one)
        {
            let catalog = sql_name([catalog]);
            polars_bail!(
                SQLInterface: "'{}' is an attached catalog; write `SHOW TABLES IN {}.<schema>`, `SHOW SCHEMAS IN {}` for its schemas, or '<catalog>.{}' for a schema of that name",
                one, catalog, catalog, sql_name([one.as_str()])
            );
        }
        let Some((name, namespace)) = self.catalog_schema_target(parent)? else {
            return Err(no_catalog_error(parent));
        };
        Ok(Some(CatalogStatement::ShowTables {
            name,
            namespace,
            pattern,
        }))
    }

    /// The catalog statement of a `SHOW SCHEMAS`, if catalogs are attached.
    fn catalog_show_schemas(&self, stmt: &Statement) -> PolarsResult<Option<CatalogStatement>> {
        let ShowParts { parent, pattern } = show_schemas_parts(stmt)?;
        if self.catalogs.is_empty() {
            return Ok(None);
        }
        let parents = match parent {
            None => self
                .catalogs
                .names()
                .map(|catalog| CatalogNamespace {
                    catalog: catalog.to_string(),
                    namespace: Vec::new(),
                })
                .collect(),
            Some(name) => {
                let parts = name_parts(name).filter(|parts| parts.iter().all(|p| !p.is_empty()));
                let Some(parts) = parts else {
                    polars_bail!(SQLInterface: "invalid schema name '{}'", name)
                };
                let Some(catalog) = self.catalogs.catalog_name(&parts[0]) else {
                    let catalog = match self.catalogs.default_catalog() {
                        Some(catalog) => sql_name([catalog]),
                        None => "<catalog>".to_string(),
                    };
                    polars_bail!(
                        SQLInterface: "'{}' is not an attached catalog; write `SHOW SCHEMAS IN {}.{}` for the schemas in a schema",
                        parts[0], catalog, sql_name(parts.iter().map(String::as_str))
                    )
                };
                vec![CatalogNamespace {
                    catalog: catalog.to_string(),
                    namespace: parts[1..].to_vec(),
                }]
            },
        };
        Ok(Some(CatalogStatement::ShowSchemas {
            parents,
            current: self.catalogs.current_namespace(),
            pattern,
        }))
    }

    /// The catalog statement of a `CREATE TABLE`, if its name resolves to a catalog table.
    fn catalog_create_table(
        &self,
        create_table: &CreateTable,
    ) -> PolarsResult<Option<CatalogStatement>> {
        let Some(table) = self.catalog_create_target(&create_table.name)? else {
            return Ok(None);
        };
        self.validate_create_table(create_table, true)?;
        let CreateTable {
            name,
            or_replace,
            if_not_exists,
            columns,
            query,
            like,
            table_options,
            hive_formats,
            partition_by,
            hive_distribution,
            ..
        } = create_table;
        polars_ensure!(like.is_none(), SQLInterface: "`CREATE TABLE ... LIKE` is not supported for catalog tables");
        polars_ensure!(query.is_none() || columns.is_empty(), SQLInterface: "`CREATE TABLE ... AS SELECT` does not take column definitions");
        polars_ensure!(query.is_some() || !columns.is_empty(), SQLInterface: "CREATE TABLE expected a query, column definitions, or LIKE clause");
        let (schema, required) = create_table_columns(columns)?;
        if let Some(query) = query {
            ensure_query_reads_only(query, "CREATE TABLE")?;
        }
        let query = query.as_deref().map(catalog_query_sql).transpose()?;
        let location = hive_formats.as_ref().and_then(|f| f.location.as_deref());
        let (location, properties) = create_table_options(table_options, location)?;
        let partition_by = create_table_partitioning(partition_by.as_deref(), hive_distribution)?;

        // A registered table of the written or the full name would hide the new table from reads.
        let tbl_name = object_name_to_string(name);
        let full_name = table.full_name();
        if let Some(registered) = self.registered_table_key(&tbl_name)? {
            let hint = match name.0.len() == full_name.len() {
                true => "unregister it".to_string(),
                false => format!(
                    "write the full name '{}', or unregister it",
                    display_name(&full_name)
                ),
            };
            polars_bail!(
                SQLInterface: "table '{}' would be hidden by registered table '{}'; {}",
                tbl_name, registered, hint
            );
        }
        if let Some(registered) = self.registered_table_key(&full_name.join("."))? {
            polars_bail!(
                SQLInterface: "table '{}' would be hidden by registered table '{}'; unregister it",
                tbl_name, registered
            );
        }
        Ok(Some(CatalogStatement::CreateTable {
            name: tbl_name,
            table,
            or_replace: *or_replace,
            if_not_exists: *if_not_exists,
            schema,
            query,
            required,
            location,
            properties,
            partition_by,
        }))
    }

    /// Execute `query` with the scans of the catalog tables it reads, by full name (see
    /// [`SQLContext::catalog_tables`]).
    pub fn execute_with_catalog_tables(
        &mut self,
        query: &str,
        tables: Vec<(Vec<String>, LazyFrame)>,
        params: &QueryParams,
    ) -> PolarsResult<LazyFrame> {
        self.with_statement_tables(query, tables, |ctx| {
            with_query_stack(|| ctx.execute_with_params_impl(query, params))
        })
    }

    /// What `f` gives with `tables` and the attached tables that `query` reads.
    fn with_statement_tables<T>(
        &mut self,
        query: &str,
        tables: Vec<(Vec<String>, LazyFrame)>,
        f: impl FnOnce(&mut Self) -> PolarsResult<T>,
    ) -> PolarsResult<T> {
        let mut catalog_tables: PlHashMap<String, LazyFrame> = tables
            .into_iter()
            .map(|(full_name, lf)| (full_name.join("."), lf))
            .collect();
        let res = self
            .attached_scans(query, &mut catalog_tables)
            .and_then(|()| {
                self.catalog_tables = catalog_tables;
                f(self)
            });
        self.catalog_tables.clear();
        self.catalog_names.clear();
        self.catalog_spellings.clear();
        res
    }

    /// Add a scan of each attached table that `query` reads. Reads of one table share its lookup.
    fn attached_scans(
        &self,
        query: &str,
        scans: &mut PlHashMap<String, LazyFrame>,
    ) -> PolarsResult<()> {
        if self.catalogs.attached_sources().next().is_none() {
            return Ok(());
        }
        // The statement itself reports why it cannot be read.
        let Ok(reads) = with_query_stack(|| self.catalog_tables_impl(query)) else {
            return Ok(());
        };
        let mut bindings: PlHashMap<TableRef, Arc<TableBinding>> = PlHashMap::new();
        for read in reads {
            let table = &read.table;
            let Some((catalog, source)) = self.catalogs.attached(&table.catalog) else {
                continue;
            };
            let (name, namespace) = table.identifier.split_last().unwrap();
            let full_name = table.full_name().join(".");
            let metadata_table = attached::parse_metadata_table(&table.catalog, name)?;
            let base = metadata_table.as_ref().map_or(name.as_str(), |m| m.table);
            let table_ref = TableRef {
                catalog: source.clone(),
                ident: TableIdent {
                    namespace: namespace.iter().map(|p| PlSmallStr::from_str(p)).collect(),
                    name: PlSmallStr::from_str(base),
                },
            };
            let binding = bindings
                .entry(table_ref.clone())
                .or_insert_with(|| Arc::new(TableBinding::new(table_ref, catalog.clone())))
                .clone();
            if let Some(metadata_table) = metadata_table {
                polars_ensure!(
                    read.version.is_none(),
                    SQLInterface: "metadata table '{}' cannot be read as of a version", full_name
                );
                let scan = attached::metadata_table_scan(binding, full_name, metadata_table)?;
                scans.insert(read.key.join("."), scan);
                continue;
            }
            let version = read.version.as_ref().map(|version| match version {
                VersionSpec::Snapshot(id) => TableVersion::Snapshot(*id),
                VersionSpec::Ref(name) => TableVersion::Ref(name.clone()),
                VersionSpec::Timestamp(micros) => TableVersion::Timestamp(*micros),
            });
            let dataset = TableDataset::catalog(
                TableFormat::Iceberg,
                binding,
                PlRefPath::new(full_name),
                version,
                self.table_open_options(),
            );
            let scan = DslBuilder::scan_table(Arc::new(dataset)).build();
            scans.insert(read.key.join("."), scan.into());
        }
        Ok(())
    }

    /// Resolve `query` into a description of what it does, without running anything.
    ///
    /// It changes no catalog and leaves the context unchanged. It computes no rows, except that a
    /// `SHOW` of attached catalogs sends its requests here. The caller performs the
    /// action; [`SQLContext::execute`] does so for a change to the context. The plans in the action
    /// are the ones that `execute` builds. A query that only reads is planned when the plan is
    /// converted to IR, so an error such as an unknown table shows then.
    ///
    /// `catalog_tables` holds a scan for each catalog table that `query` reads, under the key of
    /// that read (see [`SQLContext::catalog_tables`]). `params` holds the values of the
    /// parameters, as for [`SQLContext::execute_with_params`]. It must be empty for a statement
    /// that changes a catalog, and for `CREATE MACRO` and `DROP MACRO`.
    pub fn resolve(
        &mut self,
        query: &str,
        catalog_tables: Vec<(Vec<String>, LazyFrame)>,
        params: &QueryParams,
    ) -> PolarsResult<SqlAction> {
        self.with_statement_tables(query, catalog_tables, |ctx| {
            with_query_stack(|| ctx.resolve_impl(query, params))
        })
    }

    fn resolve_impl(&mut self, query: &str, params: &QueryParams) -> PolarsResult<SqlAction> {
        match self.parse_statement(query)? {
            Parsed::Catalog(statement, source) => {
                polars_ensure!(
                    params.is_empty(),
                    SQLInterface: "query parameters are not supported in a statement that changes a catalog"
                );
                let action = self.catalog_action(statement, source, query)?;
                Ok(SqlAction::Catalog(Box::new(action)))
            },
            Parsed::Show(statement) => Ok(SqlAction::Rows(self.show_attached(&statement, params)?)),
            Parsed::Macro(stmt) => Ok(SqlAction::Context(Box::new(
                self.describe_macro_statement(stmt, params)?,
            ))),
            Parsed::Attach(stmt) => Ok(SqlAction::Context(Box::new(
                self.describe_attach_statement(stmt, params)?,
            ))),
            Parsed::Context(stmt) => Ok(self.resolve_in_context(stmt, query, params)?.0),
        }
    }

    /// Resolve `stmt`, a statement that changes no catalog, whose SQL is `query`. Also returns
    /// whether a macro was expanded into it.
    fn resolve_in_context(
        &mut self,
        mut stmt: Statement,
        query: &str,
        params: &QueryParams,
    ) -> PolarsResult<(SqlAction, bool)> {
        let kind = self
            .statement_kind(&stmt)
            .map_err(|e| locate_in_statement(e, query))?;
        let (bound, expanded) = self.prepare_statement(&mut stmt, query, params)?;
        let action = match kind {
            StatementKind::Rows => {
                SqlAction::Rows(self.plan_or_defer(stmt, query, bound, expanded)?)
            },
            StatementKind::WriteFile => {
                SqlAction::WriteFile(self.plan_or_defer(stmt, query, bound, expanded)?)
            },
            StatementKind::Context => {
                // One state of the tables: the frame, key and revision of a target agree.
                let tables = self.table_map.read().unwrap().clone();
                let (change, ..) = self
                    .with_tables(tables, |ctx| {
                        ctx.run_statement(stmt, bound, Self::describe_change)
                    })
                    .map_err(|e| locate_in_expanded(e, expanded, query))?;
                SqlAction::Context(Box::new(change))
            },
        };
        Ok((action, expanded))
    }

    /// Make `change`, which `resolve` gave for this context. Returns what [`SQLContext::execute`]
    /// returns for the statement: the table that the change sets, or a response such as
    /// `CREATE VIEW v`.
    pub(crate) fn apply(&mut self, change: ContextChange) -> PolarsResult<LazyFrame> {
        match change.into_change() {
            Change::Table(edit) => self.apply_table_edit(edit),
            Change::Responding { edit, response } => {
                self.apply_edit(edit)?;
                Ok(*response)
            },
        }
    }

    /// Make `edit`, returning the table after it. Its rows are computed first, then the table
    /// is checked and set under one lock.
    fn apply_table_edit(&mut self, edit: TableEdit) -> PolarsResult<LazyFrame> {
        match edit {
            TableEdit::Set {
                key,
                plan,
                compute,
                target,
            } => {
                let plan = if compute {
                    plan.collect()?.lazy()
                } else {
                    *plan
                };
                let mut table_map = self.table_map.write().unwrap();
                let key = match target {
                    Target::New {
                        or_replace,
                        if_not_exists,
                    } => match table_map.key(&key)?.cloned() {
                        None if key_ignoring_case(&self.views.read().unwrap(), &key)?.is_some() => {
                            polars_ensure!(if_not_exists, SQLInterface: "'{}' is a view, not a table", key);
                            return Ok(plan);
                        },
                        Some(existing) if if_not_exists => {
                            return Ok(table_map.get(&existing).unwrap().clone());
                        },
                        Some(existing) => {
                            polars_ensure!(
                                or_replace,
                                SQLInterface: "table '{}' already exists; use `CREATE OR REPLACE TABLE`, or `DROP TABLE` first", existing
                            );
                            existing
                        },
                        None => key,
                    },
                    Target::Existing {
                        statement,
                        revision,
                    } => {
                        check_revision(&table_map, &key, revision, statement)?;
                        key
                    },
                };
                table_map.insert(key, plan.clone());
                Ok(plan)
            },
            TableEdit::AddRows(edit) => self.add_rows(edit),
        }
    }

    fn apply_edit(&mut self, edit: ContextEdit) -> PolarsResult<()> {
        match edit {
            // The response takes the place of the table.
            ContextEdit::Table(edit) => {
                let _table = self.apply_table_edit(edit)?;
            },
            ContextEdit::RemoveTables { names, if_exists } => {
                let mut table_map = self.table_map.write().unwrap();
                for key in names_to_drop(&table_map.frames, &names, if_exists, "table")? {
                    table_map.remove(&key);
                }
            },
            ContextEdit::SetView {
                key,
                view,
                or_replace,
                if_not_exists,
            } => {
                let table_map = self.table_map.read().unwrap();
                if let Some(table) = table_map.key(&key)? {
                    polars_ensure!(if_not_exists, SQLInterface: "'{}' is a table, not a view", table);
                    return Ok(());
                }
                let mut views = self.views.write().unwrap();
                let key = match key_ignoring_case(&views, &key)?.cloned() {
                    Some(_) if if_not_exists => return Ok(()),
                    Some(existing) => {
                        polars_ensure!(
                            or_replace,
                            SQLInterface: "view '{}' already exists; use `CREATE OR REPLACE VIEW`, or `IF NOT EXISTS`",
                            existing
                        );
                        existing
                    },
                    None => key,
                };
                views.insert(key, view);
            },
            ContextEdit::RemoveViews { names, if_exists } => {
                let mut views = self.views.write().unwrap();
                for key in names_to_drop(&views, &names, if_exists, "view")? {
                    views.remove(&key);
                }
            },
            ContextEdit::SetMacro {
                name,
                table,
                or_replace,
                overloads,
            } => self.macros.create(&name, table, or_replace, overloads)?,
            ContextEdit::RemoveMacro {
                name,
                table,
                if_exists,
            } => self.macros.drop(&name, table, if_exists)?,
            ContextEdit::SetPartitionOverwrite(mode) => self.partition_overwrite = mode,
            ContextEdit::Use(parts) => self.catalogs.use_name(&parts)?,
            ContextEdit::Attach {
                name,
                owner,
                or_replace,
                if_not_exists,
            } => self
                .catalogs
                .attach(&name, owner, or_replace, if_not_exists)?,
            ContextEdit::Detach { name, if_exists } => self.catalogs.detach(&name, if_exists)?,
            ContextEdit::Nothing => {},
        }
        Ok(())
    }

    /// The action of a catalog statement, with the queries in it resolved.
    /// `source` is the query of an `INSERT` or `CREATE TABLE ... AS`, and `sql` the SQL of the
    /// statement.
    fn catalog_action(
        &mut self,
        statement: CatalogStatement,
        source: Option<CatalogSource>,
        sql: &str,
    ) -> PolarsResult<CatalogAction> {
        Ok(match statement {
            CatalogStatement::Insert {
                name,
                table,
                columns,
                query: _,
                overwrite,
                partition,
            } => CatalogAction::Write {
                name,
                table,
                columns,
                rows: Box::new(self.plan_catalog_source(source, sql)?),
                overwrite,
                partition,
            },
            CatalogStatement::CreateTable {
                name,
                table,
                or_replace,
                if_not_exists,
                schema,
                query,
                required,
                location,
                properties,
                partition_by,
            } => CatalogAction::Create {
                name,
                table,
                or_replace,
                if_not_exists,
                contents: match query {
                    Some(_) => {
                        TableContents::Filled(Box::new(self.plan_catalog_source(source, sql)?))
                    },
                    None => TableContents::Empty(schema),
                },
                required,
                location,
                properties,
                partition_by,
            },
            statement => CatalogAction::Statement(statement),
        })
    }

    /// The rows of `source`, the query of a catalog write, planned now. Its rows are computed
    /// when the plan runs. The SQL that the catalog statement holds is printed from the parsed
    /// query, and doesn't always read back as the same query.
    fn plan_catalog_source(
        &mut self,
        source: Option<CatalogSource>,
        sql: &str,
    ) -> PolarsResult<LazyFrame> {
        let CatalogSource { query, expanded } =
            source.expect("a catalog write that holds a query has its source");
        self.plan_statement(
            Statement::Query(Box::new(query)),
            None,
            Self::execute_statement,
        )
        .map_err(|e| locate_in_expanded(e, expanded, sql))
    }

    /// The predicate of the rows a `DELETE` of a catalog table removes (see
    /// [`SQLContext::catalog_statement`]), planned as a `SELECT`'s `WHERE` against the scan of
    /// that table in `tables`, by full name. Without a `WHERE`, every row.
    pub fn catalog_delete_predicate(
        &mut self,
        query: &str,
        tables: Vec<(Vec<String>, LazyFrame)>,
    ) -> PolarsResult<Expr> {
        let res = self.with_statement_tables(query, tables, |ctx| {
            ctx.delete_predicate(query)
                .map_err(|e| locate_in_expanded(e, ctx.expanded_macros, query))
        });
        // the predicate is DSL: the plans built for it hold the table's scan
        self.lp_arena = Default::default();
        self.expr_arena = Default::default();
        self.clear_statement_state();
        res
    }

    /// The predicate of the rows an `UPDATE` of a catalog table changes, and the value of each
    /// `SET` column, planned against the scan of that table in `tables`, by full name (as
    /// [`SQLContext::catalog_delete_predicate`]).
    pub fn catalog_update_plan(
        &mut self,
        query: &str,
        tables: Vec<(Vec<String>, LazyFrame)>,
    ) -> PolarsResult<(Expr, Vec<(String, Expr)>)> {
        let res = self.with_statement_tables(query, tables, |ctx| {
            ctx.update_plan(query)
                .map_err(|e| locate_in_expanded(e, ctx.expanded_macros, query))
        });
        self.lp_arena = Default::default();
        self.expr_arena = Default::default();
        self.clear_statement_state();
        res
    }

    /// The predicate of the `where` argument of a `CALL`, planned against `lf`, the scan of its
    /// table.
    pub fn catalog_call_predicate(&mut self, condition: &str, lf: LazyFrame) -> PolarsResult<Expr> {
        self.start_statement();
        let mut lf = lf;
        let res = parse_condition(condition)
            .and_then(|condition| self.dml_predicate(&mut lf, Some(&condition), "CALL"))
            .map_err(|e| complete_location(e, condition));
        self.lp_arena = Default::default();
        self.expr_arena = Default::default();
        self.clear_statement_state();
        res
    }

    /// Plan the source of a catalog `MERGE` against the scans of the catalog tables it reads, by
    /// full name: its `USING` relation, with the columns the statement reads, and the keys of
    /// its `ON`. Starts the statement's clock, which [`Self::catalog_merge_plan`] keeps.
    pub fn catalog_merge_source(
        &mut self,
        query: &str,
        tables: Vec<(Vec<String>, LazyFrame)>,
    ) -> PolarsResult<MergeSourcePlan> {
        let res = self.with_statement_tables(query, tables, |ctx| {
            ctx.merge_source(query)
                .map_err(|e| locate_in_expanded(e, ctx.expanded_macros, query))
        });
        self.lp_arena = Default::default();
        self.expr_arena = Default::default();
        self.clear_statement_state();
        res
    }

    /// Plan a catalog `MERGE` of `source` (its source, as [`Self::catalog_merge_source`] gave it,
    /// with a row index) into the scan of its target table, by full name. The target's scan holds
    /// the file and row position of each row.
    pub fn catalog_merge_plan(
        &mut self,
        query: &str,
        tables: Vec<(Vec<String>, LazyFrame)>,
        source: LazyFrame,
    ) -> PolarsResult<MergePlan> {
        let res = self.with_statement_tables(query, tables, |ctx| {
            ctx.merge_plan(query, source)
                .map_err(|e| locate_in_expanded(e, ctx.expanded_macros, query))
        });
        self.lp_arena = Default::default();
        self.expr_arena = Default::default();
        self.clear_statement_state();
        res
    }

    fn merge_source(&mut self, query: &str) -> PolarsResult<MergeSourcePlan> {
        let stmt = self.parse_catalog_dml(query)?;
        let Statement::Merge(merge) = &stmt else {
            polars_bail!(SQLInterface: "expected a MERGE statement, got `{}`", stmt)
        };
        let parts = merge_parts(merge)?;
        let (target_schema, target) = self.merge_target(parts.target)?;
        // the source is planned alone: the target's alias must not hide its name
        self.table_aliases.clear();
        let source_twj = TableWithJoins {
            relation: parts.source.clone(),
            joins: vec![],
        };
        self.set_active_relations(std::slice::from_ref(&source_twj));
        let mut source_lf = self.execute_from_statement(&source_twj)?;
        let source_schema = self.get_frame_schema(&mut source_lf)?;
        for name in [MERGE_FILE, MERGE_POS, MERGE_SOURCE_ROW, MERGE_ACTION] {
            polars_ensure!(
                !target_schema.contains(name) && !source_schema.contains(name),
                SQLInterface: "MERGE does not support a column named '{}'", name
            );
        }
        let source = self.merge_source_relation(parts.source)?;
        check_distinct_relations(&target, &source)?;
        let scope = MergeScope {
            target: &target,
            source: &source,
            target_schema: &target_schema,
            source_schema: &source_schema,
        };
        let mut keys = Vec::new();
        for (column, key) in merge_keys(parts.on, &scope)? {
            let key = parse_sql_expr(&key, self, Some(&source_schema))?;
            polars_ensure!(
                is_row_wise(&key, &source_schema)?,
                SQLInterface: "aggregate and set-returning functions are not allowed in ON of a MERGE"
            );
            keys.push((column, key));
        }
        let columns = merge_source_columns(&parts, &scope);
        Ok(MergeSourcePlan {
            source: source_lf.select(columns.iter().map(|c| col(c.as_str())).collect::<Vec<_>>()),
            keys,
        })
    }

    /// The schema and relation name of a `MERGE`'s target, resolved as a table read.
    fn merge_target(&mut self, target: &TableFactor) -> PolarsResult<(Arc<Schema>, RelationName)> {
        self.check_target_is_no_file(target, "MERGE")?;
        let twj = TableWithJoins {
            relation: target.clone(),
            joins: vec![],
        };
        self.set_active_relations(std::slice::from_ref(&twj));
        let mut lf = self.get_table(target)?.1;
        let schema = self.get_frame_schema(&mut lf)?;
        let name = relation_name(target)
            .map(|name| name.spelled(target, &self.catalog_spellings))
            .ok_or_else(
                || polars_err!(SQLInterface: "MERGE requires a named catalog table as its target"),
            )?;
        Ok((schema, name))
    }

    fn merge_plan(&mut self, query: &str, source: LazyFrame) -> PolarsResult<MergePlan> {
        let stmt = self.parse_catalog_dml_keeping_clock(query)?;
        let Statement::Merge(merge) = &stmt else {
            polars_bail!(SQLInterface: "expected a MERGE statement, got `{}`", stmt)
        };
        let parts = merge_parts(merge)?;
        let (target_schema, target) = self.merge_target(parts.target)?;
        let written: Vec<&PlSmallStr> = target_schema
            .iter_names()
            .filter(|name| ![MERGE_FILE, MERGE_POS].contains(&name.as_str()))
            .collect();
        // The collected source, under its name in the statement.
        let source_relation = self.merge_source_relation(parts.source)?;
        let target_name = match parts.target {
            TableFactor::Table { name, .. } => object_name_to_string(name),
            _ => String::new(),
        };
        let source_factor = match parts.source {
            // its own name, unless that would also resolve the target
            TableFactor::Table {
                name,
                alias: None,
                args: None,
                ..
            } if !object_name_to_string(name).eq_ignore_ascii_case(&target_name) => {
                self.cte_map.insert(object_name_to_string(name), source);
                parts.source.clone()
            },
            _ => {
                self.cte_map.insert(MERGE_SOURCE.to_string(), source);
                TableFactor::Table {
                    name: ObjectName::from(vec![Ident::new(MERGE_SOURCE)]),
                    alias: Some(TableAlias {
                        explicit: true,
                        name: Ident::new(
                            source_relation.parts().last().cloned().unwrap_or_default(),
                        ),
                        columns: vec![],
                        at: None,
                    }),
                    args: None,
                    with_hints: vec![],
                    version: None,
                    with_ordinality: false,
                    partitions: vec![],
                    json_path: None,
                    sample: None,
                    index_hints: vec![],
                }
            },
        };

        // WHEN MATCHED: the pairs of target and source rows that match ON
        let twj = TableWithJoins {
            relation: parts.target.clone(),
            joins: vec![Join {
                relation: source_factor.clone(),
                global: false,
                join_operator: JoinOperator::Inner(JoinConstraint::On(parts.on.clone())),
            }],
        };
        let from = std::slice::from_ref(&twj);
        self.active_relations = declared_relations(from, &self.catalog_spellings);
        let mut joined = self.execute_from_statement(&twj)?;
        self.set_join_base(from);
        let schema = self.get_frame_schema(&mut joined)?;
        // a value from the pair alone, as the join evaluates it
        let _ = self.merge_expr(parts.on, &schema, "ON")?;
        let mut values = Vec::new();
        let mut conditions = Vec::new();
        let mut matched = Vec::new();
        for (k, clause) in parts.matched.iter().enumerate() {
            let number = clause.number;
            conditions.push(match &clause.predicate {
                Some(predicate) => self.merge_condition(predicate, &schema, number)?,
                None => lit(true),
            });
            matched.push(match &clause.action {
                MergeActionParts::Update(assignments) => {
                    let mut columns = Vec::with_capacity(assignments.len());
                    for (j, (column, value)) in assignments.iter().enumerate() {
                        polars_ensure!(
                            written.iter().any(|c| c.as_str() == column),
                            ColumnNotFound: "column '{}' not found; column names are case-sensitive", column
                        );
                        let location = format!("the SET of column '{column}' in WHEN clause {number}");
                        let value = self.merge_expr(value, &schema, &location)?;
                        values.push(value.clone().alias(format!("__polars_merge_set_{k}_{j}")));
                        columns.push((column.clone(), value));
                    }
                    MergeClausePlan {
                        kind: "update",
                        number,
                        columns,
                    }
                },
                MergeActionParts::Delete => MergeClausePlan {
                    kind: "delete",
                    number,
                    columns: vec![],
                },
                MergeActionParts::Nothing => MergeClausePlan {
                    kind: "nothing",
                    number,
                    columns: vec![],
                },
                MergeActionParts::Insert { .. } => {
                    polars_bail!(SQLInterface: "WHEN MATCHED takes UPDATE, DELETE or DO NOTHING (WHEN clause {})", number)
                },
            });
        }
        let action = first_clause(conditions).alias(MERGE_ACTION);
        values.push(action.clone());
        // Fails as the `SELECT` of these values would.
        DataFrame::empty_with_schema(&schema)
            .lazy()
            .select(values)
            .collect()?;
        let pairs = joined.with_column(action);

        // WHEN NOT MATCHED: the source rows, which see the source alone
        self.joined_aliases.clear();
        self.join_base = None;
        self.table_aliases.clear();
        let source_twj = TableWithJoins {
            relation: source_factor,
            joins: vec![],
        };
        let from = std::slice::from_ref(&source_twj);
        self.active_relations = declared_relations(from, &self.catalog_spellings);
        let mut source_lf = self.execute_from_statement(&source_twj)?;
        self.set_join_base(from);
        let source_schema = self.get_frame_schema(&mut source_lf)?;
        let scope = MergeScope {
            target: &target,
            source: &source_relation,
            target_schema: &target_schema,
            source_schema: &source_schema,
        };
        let mut values = Vec::new();
        let mut conditions = Vec::new();
        let mut not_matched = Vec::new();
        for (k, clause) in parts.not_matched.iter().enumerate() {
            let number = clause.number;
            if let Some(predicate) = &clause.predicate {
                check_no_target_reference(predicate, &scope, number)?;
            }
            conditions.push(match &clause.predicate {
                Some(predicate) => self.merge_condition(predicate, &source_schema, number)?,
                None => lit(true),
            });
            not_matched.push(match &clause.action {
                MergeActionParts::Insert {
                    columns: listed,
                    values: inserted,
                } => {
                    let targets: Vec<String> = match listed {
                        Some(listed) => {
                            for column in listed {
                                polars_ensure!(
                                    written.iter().any(|c| c.as_str() == column),
                                    ColumnNotFound: "column '{}' not found; column names are case-sensitive", column
                                );
                            }
                            listed.clone()
                        },
                        None => {
                            polars_ensure!(
                                inserted.len() == written.len(),
                                SQLInterface: "the INSERT of WHEN clause {} gives {} values for {} target columns; without a column list it takes one value per column (list the columns to insert)",
                                number, inserted.len(), written.len()
                            );
                            written.iter().map(|c| c.to_string()).collect()
                        },
                    };
                    let mut columns = Vec::with_capacity(targets.len());
                    for (j, (column, value)) in targets.into_iter().zip(inserted).enumerate() {
                        check_no_target_reference(value, &scope, number)?;
                        let location = format!("the INSERT values of WHEN clause {number}");
                        let value = self.merge_expr(value, &source_schema, &location)?;
                        values.push(value.clone().alias(format!("__polars_merge_ins_{k}_{j}")));
                        columns.push((column, value));
                    }
                    MergeClausePlan {
                        kind: "insert",
                        number,
                        columns,
                    }
                },
                MergeActionParts::Nothing => MergeClausePlan {
                    kind: "nothing",
                    number,
                    columns: vec![],
                },
                _ => polars_bail!(
                    SQLInterface: "WHEN NOT MATCHED takes INSERT or DO NOTHING (WHEN clause {})", number
                ),
            });
        }
        let action = first_clause(conditions).alias(MERGE_ACTION);
        values.push(action.clone());
        DataFrame::empty_with_schema(&source_schema)
            .lazy()
            .select(values)
            .collect()?;
        let inserts = source_lf.with_column(action);
        Ok(MergePlan {
            pairs,
            inserts,
            matched,
            not_matched,
        })
    }

    /// Plan the condition of `WHEN` clause `number` of a `MERGE`: boolean, a NULL never holding.
    fn merge_condition(
        &mut self,
        expr: &SQLExpr,
        schema: &Schema,
        number: usize,
    ) -> PolarsResult<Expr> {
        let location = format!("the condition of WHEN clause {number}");
        let condition = self.merge_expr(expr, schema, &location)?;
        let dtype = DataFrame::empty_with_schema(schema)
            .lazy()
            .select([condition.clone().alias("c")])
            .collect_schema()?
            .get("c")
            .cloned()
            .unwrap_or(DataType::Null);
        match dtype {
            DataType::Boolean => Ok(condition),
            DataType::Null => Ok(condition.cast(DataType::Boolean)),
            dtype => polars_bail!(
                SQLInterface: "{} of a MERGE must be boolean, not {}", location, dtype
            ),
        }
    }

    /// The name a `MERGE`'s source is known by: its alias, else its table name as written.
    fn merge_source_relation(&self, source: &TableFactor) -> PolarsResult<RelationName> {
        if let TableFactor::Table {
            alias: None,
            args: None,
            ..
        } = source
            && let Some(name) = relation_name(source)
        {
            return Ok(name.spelled(source, &self.catalog_spellings));
        }
        merge_source_relation(source)
    }

    /// Plan an expression of a `MERGE` against `schema`: a value from its own row.
    fn merge_expr(
        &mut self,
        expr: &SQLExpr,
        schema: &Schema,
        location: &str,
    ) -> PolarsResult<Expr> {
        if let Some(base) = &self.join_base
            && !self.joined_aliases.is_empty()
        {
            check_for_ambiguous_column_refs(
                expr,
                &self.joined_aliases,
                &base.table_name,
                &base.using_cols,
                &self.active_relations,
                schema,
            )?;
        }
        let planned = parse_sql_expr(expr, self, Some(schema))?;
        polars_ensure!(
            is_row_wise(&planned, schema)?,
            SQLInterface: "aggregate and set-returning functions are not allowed in {} of a MERGE", location
        );
        polars_ensure!(
            !planned.clone().meta().has_multiple_outputs(),
            SQLInterface: "{} of a MERGE must be a single expression", location
        );
        Ok(planned)
    }

    fn parse_catalog_dml(&mut self, query: &str) -> PolarsResult<Statement> {
        self.start_statement();
        self.parse_catalog_dml_keeping_clock(query)
    }

    /// As `parse_catalog_dml`, on the clock of the statement's earlier planning calls.
    fn parse_catalog_dml_keeping_clock(&mut self, query: &str) -> PolarsResult<Statement> {
        let mut stmt = parse_single_statement(query)?;
        // The written branch is scanned under the table's name.
        let version = take_write_version(&mut stmt)?;
        if let (Some(version), Statement::Delete(_) | Statement::Update(_)) = (version, &stmt)
            && (self.catalog_tables.keys())
                .any(|name| !matches!(self.registered_table_key(name), Ok(None)))
        {
            // A registered table has that name, so the branch is scanned under its versioned name.
            stmt = parse_single_statement(query)?;
            let tables = std::mem::take(&mut self.catalog_tables).into_iter();
            self.catalog_tables = tables
                .map(|(name, lf)| (format!("{name}.{}", version.marker()), lf))
                .collect();
        }
        self.expanded_macros = self.macros.expand(&mut stmt)?;
        self.catalog_spellings = self.rewrite_catalog_names(&mut stmt)?.1;
        desugar_quantified_subqueries(&mut stmt);
        if let Some(bound) = self.bind_statement(&stmt)? {
            stmt = bound;
        }
        Ok(stmt)
    }

    fn delete_predicate(&mut self, query: &str) -> PolarsResult<Expr> {
        let stmt = self.parse_catalog_dml(query)?;
        let Statement::Delete(delete) = &stmt else {
            polars_bail!(SQLInterface: "expected a DELETE statement, got `{}`", stmt)
        };
        let (from, selection) = delete_parts(delete)?;
        let mut lf = self.delete_target(from, "DELETE")?;
        self.dml_predicate(&mut lf, selection, "DELETE")
    }

    fn update_plan(&mut self, query: &str) -> PolarsResult<(Expr, Vec<(String, Expr)>)> {
        let stmt = self.parse_catalog_dml(query)?;
        let Statement::Update(update) = &stmt else {
            polars_bail!(SQLInterface: "expected an UPDATE statement, got `{}`", stmt)
        };
        let (target, assignments, selection) = update_parts(update)?;
        polars_ensure!(
            matches!(target.relation, TableFactor::Table { .. }),
            SQLInterface: "UPDATE of `{}` is not supported", target.relation
        );
        let mut lf = self.delete_target(target, "UPDATE")?;
        self.update_values(&mut lf, assignments, selection)
    }

    /// The predicate of the rows an `UPDATE` changes, and the value of each `SET` column,
    /// planned against `lf`, the table it changes.
    fn update_values(
        &mut self,
        lf: &mut LazyFrame,
        assignments: Vec<(String, SQLExpr)>,
        selection: Option<&SQLExpr>,
    ) -> PolarsResult<(Expr, Vec<(String, Expr)>)> {
        let predicate = self.dml_predicate(lf, selection, "UPDATE")?;
        let schema = self.get_frame_schema(lf)?;
        let mut values = Vec::with_capacity(assignments.len());
        for (column, value) in assignments {
            polars_ensure!(
                schema.contains(&column),
                ColumnNotFound: "column '{}' not found; column names are case-sensitive", column
            );
            let expr = parse_sql_expr(&value, self, Some(&*schema))?;
            polars_ensure!(
                is_row_wise(&expr, &schema)?,
                SQLInterface: "the value of column '{}' in the SET of an UPDATE must come from its own row (no aggregate or set-returning function)",
                column
            );
            polars_ensure!(
                !expr.clone().meta().has_multiple_outputs(),
                SQLInterface: "the value of column '{}' in the SET of an UPDATE must be a single expression",
                column
            );
            values.push((column, expr));
        }
        // Fails as the `SELECT` of these values would.
        DataFrame::empty_with_schema(&schema)
            .lazy()
            .select(
                values
                    .iter()
                    .map(|(c, e)| e.clone().alias(c.as_str()))
                    .collect::<Vec<_>>(),
            )
            .collect()?;
        Ok((predicate, values))
    }

    /// The predicate of a catalog `DELETE` or `UPDATE`'s `WHERE`, against `lf`; every row
    /// without one.
    fn dml_predicate(
        &mut self,
        lf: &mut LazyFrame,
        selection: Option<&SQLExpr>,
        statement: &str,
    ) -> PolarsResult<Expr> {
        let Some(selection) = selection else {
            return Ok(lit(true));
        };
        self.reject_aggregate_in_where(selection)?;
        polars_ensure!(
            !expr_contains_subquery(selection),
            SQLInterface: "subqueries are not supported in the WHERE of a catalog {}", statement
        );
        let n_grouping_calls = self.group_scope.grouping_calls.len();
        if let Some(predicate) = self.input_independent_predicate(selection)? {
            self.reject_grouping_in_where(n_grouping_calls)?;
            // A NULL condition matches nothing.
            let df = DataFrame::empty()
                .lazy()
                .select([predicate.cast(DataType::Boolean)])
                .collect()?;
            let value = df.columns()[0].get(0)?;
            return Ok(lit(matches!(value, AnyValue::Boolean(true))));
        }
        let schema = self.get_frame_schema(lf)?;
        let mut predicate = parse_sql_expr(selection, self, Some(&*schema))?;
        self.reject_grouping_in_where(n_grouping_calls)?;
        if predicate.clone().meta().has_multiple_outputs() {
            predicate = all_horizontal([predicate])?;
        }
        // Fails as the `WHERE` of a `SELECT` would (eg: a timestamp across time zones).
        DataFrame::empty_with_schema(&schema)
            .lazy()
            .filter(predicate.clone())
            .collect()?;
        Ok(predicate)
    }

    /// Rewrite the catalog table names of `stmt` to their full names (see
    /// [`rewrite_catalog_names`]): by the attached catalogs, else by the names a deferred
    /// statement recorded.
    fn rewrite_catalog_names(
        &self,
        stmt: &mut Statement,
    ) -> PolarsResult<(Vec<RewrittenName>, CatalogSpellings)> {
        if self.catalogs.is_empty() && self.catalog_names.is_empty() {
            return Ok(Default::default());
        }
        let table_map = self.table_map.read().unwrap();
        let views = self.views.read().unwrap();
        // A name matching several tables ignoring case is left for the lookup to report.
        let is_local = |name: &str| {
            !matches!(table_map.key(name), Ok(None))
                || !matches!(key_ignoring_case(&views, name), Ok(None))
        };
        if self.catalogs.is_empty() {
            let recorded = |parts: &[String]| {
                let (_, full) = self.catalog_names.iter().find(|(w, _)| w == parts)?;
                Some(full.clone())
            };
            rewrite_catalog_names(stmt, recorded, is_local)
        } else {
            // a versioned key resolves as its name, keeping the version
            let resolve = |key: &[String]| {
                let (parts, version) = split_version(key);
                let full = self.catalogs.resolve(parts)?.full_name();
                Some(with_version(full, version.as_ref()))
            };
            rewrite_catalog_names(stmt, resolve, is_local)
        }
    }

    /// Error for a statement changing a table of an attached catalog, which SQL can't do yet.
    /// The name resolves as in a read, so a table of the default catalog is also an error.
    fn ensure_not_catalog_table(&self, name: &ObjectName, statement: &str) -> PolarsResult<()> {
        let Some(parts) = name_parts(name) else {
            return Ok(());
        };
        let named = self.catalogs.named_catalog(&parts);
        let Some(table) = self.catalogs.resolve(&parts) else {
            return match named {
                Some(catalog) => polars_bail!(
                    SQLInterface: "{} on a table of attached catalog '{}' is not supported{}",
                    statement, catalog, self.catalogs.unresolved_hint(&parts).unwrap_or_default()
                ),
                None => Ok(()),
            };
        };
        let resolved = match named {
            Some(_) => String::new(),
            None => format!(
                " ('{}' is '{}')",
                display_name(&parts),
                display_name(&table.full_name())
            ),
        };
        polars_bail!(
            SQLInterface: "{} on a table of attached catalog '{}' is not supported{}",
            statement, table.catalog, resolved
        )
    }

    /// Execute a SQL query, returning a [`LazyFrame`].
    /// ```rust
    /// # use polars_sql::SQLContext;
    /// # use polars_core::prelude::*;
    /// # use polars_lazy::prelude::*;
    /// # fn main() {
    ///
    /// let mut ctx = SQLContext::new();
    /// let df = df! {
    ///    "a" =>  [1, 2, 3],
    /// }
    /// .unwrap();
    ///
    /// ctx.register("df", df.clone().lazy());
    /// let sql_df = ctx.execute("SELECT * FROM df").unwrap().collect().unwrap();
    /// assert!(sql_df.equals(&df));
    /// # }
    ///```
    pub fn execute(&mut self, query: &str) -> PolarsResult<LazyFrame> {
        self.execute_with_params(query, &QueryParams::default())
    }

    /// Execute a SQL query with the values of its parameters: `$1`, `$2`, ... or `?` for
    /// [`QueryParams::Positional`] and `$name` or `:name` for [`QueryParams::Named`].
    ///
    /// A parameter is a value, never SQL text: it acts as a literal of that value.
    pub fn execute_with_params(
        &mut self,
        query: &str,
        params: &QueryParams,
    ) -> PolarsResult<LazyFrame> {
        self.with_statement_tables(query, Vec::new(), |ctx| {
            with_query_stack(|| ctx.execute_with_params_impl(query, params))
        })
    }

    fn execute_with_params_impl(
        &mut self,
        query: &str,
        params: &QueryParams,
    ) -> PolarsResult<LazyFrame> {
        let stmt = match self.parse_statement(query)? {
            Parsed::Catalog(statement, _) => return Err(catalog_statement_error(&statement)),
            Parsed::Show(statement) => return self.show_attached(&statement, params),
            Parsed::Macro(stmt) => {
                let change = self.describe_macro_statement(stmt, params)?;
                return self.apply(change);
            },
            Parsed::Attach(stmt) => {
                let change = self.describe_attach_statement(stmt, params)?;
                return self.apply(change);
            },
            Parsed::Context(stmt) => stmt,
        };
        match self.resolve_in_context(stmt, query, params)? {
            (SqlAction::Rows(plan) | SqlAction::WriteFile(plan), _) => Ok(plan),
            (SqlAction::Context(change), expanded) => self
                .apply(*change)
                .map_err(|e| locate_in_expanded(e, expanded, query)),
            (SqlAction::Catalog(_), _) => unreachable!("`resolve_in_context` changes no catalog"),
        }
    }

    /// The plan of `stmt`, whose SQL is `query`. A query that only reads is deferred to the
    /// DSL -> IR conversion when it can be, and any other statement is planned now. `bound` holds
    /// the values of the parameters, and `expanded` says whether a macro was expanded.
    fn plan_or_defer(
        &mut self,
        stmt: Statement,
        query: &str,
        bound: Option<PlHashMap<PlSmallStr, Scalar>>,
        expanded: bool,
    ) -> PolarsResult<LazyFrame> {
        // The deferred plan holds the query text, which has the placeholders.
        if bound.is_none() && !expanded && self.can_defer(&stmt) {
            // The plan keeps the statement as written: translating it rewrites the names of its
            // catalog tables again, also where it was written each.
            let catalog_names = match self.catalogs.is_empty() {
                true => Vec::new(),
                false => self.rewrite_catalog_names(&mut stmt.clone())?.0,
            };
            return Ok(LazyFrame::from(self.defer_query(
                query,
                stmt,
                &catalog_names,
            )));
        }

        self.plan_statement(stmt, bound, Self::execute_statement)
            .map_err(|e| locate_in_expanded(e, expanded, query))
    }

    /// Bind the parameters of `stmt` and expand its macros, ready to plan. `query` is the SQL of
    /// `stmt`, for error locations, and `params` holds the values of its parameters. Returns the
    /// bound values, and whether a macro was expanded.
    fn prepare_statement(
        &self,
        stmt: &mut Statement,
        query: &str,
        params: &QueryParams,
    ) -> PolarsResult<(Option<PlHashMap<PlSmallStr, Scalar>>, bool)> {
        check_show_keywords(query, stmt)?;
        if let Some(version) = take_write_version(stmt)? {
            polars_bail!(SQLInterface: "only INSERT, UPDATE, DELETE, MERGE and TRUNCATE of a catalog table can be written as of a version (`{}`)", version);
        }
        let bound = bind_params(stmt, params).map_err(|e| locate_in_statement(e, query))?;
        copy_table_as_query(stmt)?;
        // A view expands its macros when it is read.
        let expanded = !matches!(stmt, Statement::CreateView(_))
            && self
                .macros
                .expand(stmt)
                .map_err(|e| locate_in_statement(e, query))?;
        Ok((bound, expanded))
    }

    /// The plan that `planner` makes of `stmt`, with the values `bound` of its parameters,
    /// resolved against the context now.
    fn plan_statement(
        &mut self,
        stmt: Statement,
        bound: Option<PlHashMap<PlSmallStr, Scalar>>,
        planner: impl FnOnce(&mut Self, &Statement) -> PolarsResult<LazyFrame>,
    ) -> PolarsResult<LazyFrame> {
        let (res, lp_arena, expr_arena) = self.run_statement(stmt, bound, planner)?;
        // Ensure the result uses the proper arenas.
        res.set_cached_arena(lp_arena, expr_arena);
        Ok(res)
    }

    /// What `run` makes of `stmt`, with the values `bound` of its parameters, resolved against
    /// the context now. Also returns the arenas that the plans in the result use; the context
    /// gets new ones.
    fn run_statement<T>(
        &mut self,
        mut stmt: Statement,
        bound: Option<PlHashMap<PlSmallStr, Scalar>>,
        run: impl FnOnce(&mut Self, &Statement) -> PolarsResult<T>,
    ) -> PolarsResult<(T, Arena<IR>, Arena<AExpr>)> {
        let (_, catalog_spellings) = self.rewrite_catalog_names(&mut stmt)?;
        desugar_quantified_subqueries(&mut stmt);
        self.catalog_spellings = catalog_spellings;
        self.params = Arc::new(bound.unwrap_or_default());
        self.start_statement();
        let res = self
            .bind_statement(&stmt)
            .and_then(|bound| run(self, bound.as_ref().unwrap_or(&stmt)))
            .inspect_err(|_| {
                self.clear_statement_state();
            })?;
        let lp_arena = std::mem::take(&mut self.lp_arena);
        let expr_arena = std::mem::take(&mut self.expr_arena);
        self.clear_statement_state();
        Ok((res, lp_arena, expr_arena))
    }

    /// The `COPY ... TO STDOUT` statement of `query`, if it is one, for the caller to write to
    /// its output: [`SQLContext::execute`] rejects it. It is not a file that SQL writes, so
    /// [`SQLContext::with_file_writes`] does not limit it.
    pub fn copy_to_stdout(&mut self, query: &str) -> PolarsResult<Option<CopyToStdout>> {
        with_query_stack(|| self.describe_copy_to_stdout(query))
            .map_err(|e| complete_location(e, query))
    }

    fn describe_copy_to_stdout(&mut self, query: &str) -> PolarsResult<Option<CopyToStdout>> {
        let Ok(mut stmt) = iceberg_alter::parse_single_statement_or_alter(query)? else {
            return Ok(None);
        };
        refuse_write_versions(&mut stmt)?;
        if !matches!(
            stmt,
            Statement::Copy {
                to: true,
                target: CopyTarget::Stdout,
                ..
            }
        ) {
            return Ok(None);
        }
        let bound = bind_params(&mut stmt, &QueryParams::default())?;
        copy_table_as_query(&mut stmt)?;
        let Statement::Copy {
            options,
            legacy_options,
            ..
        } = &stmt
        else {
            unreachable!()
        };
        let format = copy::write_format(None, options, legacy_options)?;
        // the query is planned as that of `COPY ... TO '<file>'` is
        let rows = self.with_statement_tables(query, Vec::new(), |ctx| {
            ctx.plan_statement(stmt, bound, |context, stmt| match stmt {
                Statement::Copy {
                    source: CopySource::Query(query),
                    ..
                } => context.execute_query(query),
                _ => unreachable!(),
            })
        })?;
        Ok(Some(CopyToStdout { rows, format }))
    }

    /// Whether resolving `stmt` can be deferred to the DSL -> IR conversion.
    ///
    /// A user-defined function does not survive the round trip through the DSL, the views
    /// a statement reads are planned with it, and the context that resolves it reads files.
    fn can_defer(&self, stmt: &Statement) -> bool {
        !self.custom_function_registry
            && self.allow_file_reads
            && is_read_only_query(stmt)
            && !self.reads_context(stmt)
    }

    /// Whether `stmt` names a view or `information_schema.columns`, which are planned
    /// from the tables and views of the context.
    fn reads_context(&self, stmt: &Statement) -> bool {
        let views = self.views.read().unwrap();
        statement_table_identifiers(stmt, true, true)
            .iter()
            .any(|name| {
                is_information_schema_columns(name)
                    || !matches!(key_ignoring_case(&views, name), Ok(None))
            })
    }

    /// Build a [`DslPlan::SQL`] holding `query` and a snapshot of the relations it references.
    ///
    /// `stmt` is kept alongside so that resolving does not parse `query` again.
    fn defer_query(
        &self,
        query: &str,
        mut stmt: Statement,
        catalog_names: &[RewrittenName],
    ) -> DslPlan {
        // Only registered tables: catalog tables travel separately, with their full names.
        let table_map = self.table_map.read().unwrap();
        let relations = statement_table_identifiers(&stmt, true, true)
            .into_iter()
            .flat_map(|name| {
                if let Ok(Some(lf)) = table_map.get_ignoring_case(&name) {
                    return vec![(PlSmallStr::from_string(name), lf.logical_plan.clone())];
                }
                // Tables matching only ignoring case are all kept, so resolving reports them.
                table_map
                    .iter()
                    .filter(|(key, _)| key.eq_ignore_ascii_case(&name))
                    .map(|(key, lf)| (PlSmallStr::from_str(key), lf.logical_plan.clone()))
                    .collect()
            })
            .collect();

        // Catalog tables keep their full names, so parsing `query` again can rewrite it.
        let to_parts = |parts: &[String]| parts.iter().map(|p| PlSmallStr::from_str(p)).collect();
        let catalog_tables = catalog_names
            .iter()
            .filter_map(|(written, full)| {
                let lf = self.catalog_tables.get(&full.join("."))?;
                Some((to_parts(written), to_parts(full), lf.logical_plan.clone()))
            })
            .collect();

        desugar_quantified_subqueries(&mut stmt);
        DslPlan::SQL {
            query: Arc::new(query.to_owned()),
            relations,
            catalog_tables,
            default_credential_provider: self.default_credential_provider,
            cached_stmt: CachedSqlStatement::new(Arc::new(stmt)),
        }
    }

    /// Execute `query` eagerly against the given arenas, returning the resulting DSL.
    ///
    /// Resolves a [`DslPlan::SQL`] node. The caller's arenas are used so that input schemas
    /// resolve into the arenas of the ongoing conversion. `cached` is the desugared statement
    /// the node was built with, and `query` is only parsed when it is absent.
    pub(crate) fn execute_with_arenas(
        &mut self,
        query: &str,
        cached: Option<&Statement>,
        lp_arena: &mut Arena<IR>,
        expr_arena: &mut Arena<AExpr>,
    ) -> PolarsResult<DslPlan> {
        with_query_stack(|| self.execute_with_arenas_impl(query, cached, lp_arena, expr_arena))
    }

    fn execute_with_arenas_impl(
        &mut self,
        query: &str,
        cached: Option<&Statement>,
        lp_arena: &mut Arena<IR>,
        expr_arena: &mut Arena<AExpr>,
    ) -> PolarsResult<DslPlan> {
        let rewritten;
        let stmt = match cached {
            Some(stmt) if self.catalog_names.is_empty() => stmt,
            cached => {
                let mut stmt = match cached {
                    Some(stmt) => stmt.clone(),
                    None => {
                        let mut stmt = parse_single_statement(query)?;
                        desugar_quantified_subqueries(&mut stmt);
                        stmt
                    },
                };
                self.catalog_spellings = self.rewrite_catalog_names(&mut stmt)?.1;
                rewritten = stmt;
                &rewritten
            },
        };

        self.start_statement();
        std::mem::swap(&mut self.lp_arena, lp_arena);
        std::mem::swap(&mut self.expr_arena, expr_arena);
        let res = self
            .bind_statement(stmt)
            .and_then(|bound| self.execute_statement(bound.as_ref().unwrap_or(stmt)))
            .map_err(|e| locate_in_statement(e, query));
        std::mem::swap(&mut self.lp_arena, lp_arena);
        std::mem::swap(&mut self.expr_arena, expr_arena);

        self.clear_statement_state();
        Ok(res?.logical_plan)
    }

    /// Give the statement about to be planned its own clock, view plans and tables, which its
    /// nested contexts share.
    fn start_statement(&mut self) {
        self.statement_time = Default::default();
        self.view_frames = Default::default();
        self.table_datasets = Default::default();
    }

    fn clear_statement_state(&mut self) {
        self.expanded_macros = false;
        self.cte_map.clear();
        self.params = Default::default();
        self.view_frames = Default::default();
        self.table_datasets = Default::default();
        self.catalog_tables.clear();
        self.catalog_names.clear();
        self.catalog_spellings.clear();
        self.table_aliases.clear();
        self.joined_aliases.clear();
        self.from_item_frames.clear();
        self.join_base = None;
        self.exists_values.clear();
        self.named_windows.clear();
        // a failed statement may not have restored it
        self.group_scope = Default::default();
    }

    fn table_open_options(&self) -> TableOpenOptions {
        TableOpenOptions {
            cloud_options: None,
            default_credential_provider: self.default_credential_provider,
        }
    }

    /// The Iceberg table of the metadata file at `path`, at `version`, opened once per statement.
    pub(crate) fn iceberg_table(
        &self,
        path: PlRefPath,
        version: Option<TableVersion>,
    ) -> Arc<TableDataset> {
        let mut datasets = self.table_datasets.lock().unwrap();
        let current = datasets
            .entry((path.clone(), None))
            .or_insert_with(|| {
                Arc::new(TableDataset::iceberg(
                    path.clone(),
                    None,
                    self.table_open_options(),
                ))
            })
            .clone();
        let Some(version) = version else {
            return current;
        };
        // Versions are read from the metadata file of the current table.
        datasets
            .entry((path, Some(version.clone())))
            .or_insert_with(|| Arc::new(TableDataset::at(&current, version)))
            .clone()
    }

    /// The value of the query parameter `placeholder` that has no SQL literal form.
    pub(crate) fn param(&self, placeholder: &str) -> PolarsResult<&Scalar> {
        self.params.get(placeholder).ok_or_else(
            || polars_err!(SQLInterface: "no value given for query parameter {}", placeholder),
        )
    }

    /// The UTC time, to microseconds, that `CURRENT_DATE` and friends read in the current
    /// statement.
    pub(crate) fn statement_time(&self) -> NaiveDateTime {
        *self
            .statement_time
            .get_or_init(|| chrono::Utc::now().naive_utc().trunc_subsecs(6))
    }

    /// Add a function registry to the SQLContext.
    /// The registry provides the ability to add custom functions to the SQLContext.
    pub fn with_function_registry(mut self, function_registry: Arc<dyn FunctionRegistry>) -> Self {
        self.function_registry = function_registry;
        self.custom_function_registry = true;
        self
    }

    /// Set whether SQL may read files and URLs, through table functions such as `read_parquet`,
    /// a quoted path in `FROM`, or `COPY ... FROM`. Registered tables and catalogs stay readable,
    /// and statements on catalogs are not limited. Writing files is set apart, by
    /// [`SQLContext::with_file_writes`].
    pub fn with_file_reads(mut self, allow: bool) -> Self {
        self.allow_file_reads = allow;
        self
    }

    /// Set whether SQL may write files and URLs, through `COPY ... TO`. Statements on catalogs
    /// are not limited.
    pub fn with_file_writes(mut self, allow: bool) -> Self {
        self.allow_file_writes = allow;
        self
    }

    /// Name what turned file writes off, in the error of a statement that writes a file.
    pub fn with_file_writes_disabled_by(mut self, origin: impl Into<String>) -> Self {
        self.file_writes_disabled_by = Some(origin.into());
        self
    }

    /// Refuse `SET` and `USE`, as the context runs one statement.
    pub fn set_single_statement(&mut self) {
        self.single_statement = true;
    }

    /// Set the credential provider of the paths the next statements read or write.
    ///
    /// Without one, the store builder finds the credentials.
    pub fn set_default_credential_provider(
        &mut self,
        default_credential_provider: Option<DefaultCredentialProvider>,
    ) {
        self.default_credential_provider = default_credential_provider;
    }

    /// Get the function registry of the SQLContext
    pub fn registry(&self) -> &Arc<dyn FunctionRegistry> {
        &self.function_registry
    }

    /// Get a mutable reference to the function registry of the SQLContext
    pub fn registry_mut(&mut self) -> &mut dyn FunctionRegistry {
        self.custom_function_registry = true;
        Arc::get_mut(&mut self.function_registry).unwrap()
    }
}

impl SQLContext {
    pub(crate) fn isolated(&self) -> Self {
        Self {
            // Deep-copy/clone to isolate
            table_map: Arc::new(RwLock::new(self.table_map.read().unwrap().clone())),
            views: self.views.clone(),
            view_frames: self.view_frames.clone(),
            table_datasets: self.table_datasets.clone(),
            views_in_progress: self.views_in_progress.clone(),
            macros: self.macros.clone(),
            expanded_macros: self.expanded_macros,
            named_windows: self.named_windows.clone(),
            cte_map: self.cte_map.clone(),
            from_item_frames: self.from_item_frames.clone(),

            // Context-level; needs to remain visible in nested scopes.
            // (Note: shared by Arc, no need to deep-copy)
            function_registry: self.function_registry.clone(),
            custom_function_registry: self.custom_function_registry,
            allow_file_reads: self.allow_file_reads,
            default_credential_provider: self.default_credential_provider,
            catalogs: self.catalogs.clone(),
            catalog_tables: self.catalog_tables.clone(),
            catalog_names: self.catalog_names.clone(),
            catalog_spellings: self.catalog_spellings.clone(),
            statement_time: self.statement_time.clone(),
            params: self.params.clone(),
            strict_relations: self.strict_relations,
            nesting: self.nesting + 1,

            ..Default::default()
        }
    }

    pub(crate) fn execute_statement(&mut self, stmt: &Statement) -> PolarsResult<LazyFrame> {
        // A deferred `DslPlan::SQL` reaches this without `resolve`, with SQL that may be anything.
        polars_ensure!(
            self.statement_kind(stmt)? != StatementKind::Context,
            SQLInterface: "a statement that changes the tables, views or macros of the context can't be planned as a query; run it with `SQLContext::execute`"
        );
        let ast = stmt;
        Ok(match ast {
            Statement::Query(query) => self.execute_query(query)?,
            stmt @ Statement::ShowTables { .. } => self.execute_show_tables(stmt)?,
            Statement::ShowFunctions { filter } => self.execute_show_functions(filter.as_ref())?,
            stmt @ Statement::ShowSchemas { .. } => self.execute_show_schemas(stmt)?,
            Statement::ExplainTable {
                table_name,
                hive_format: None,
                ..
            } => self.execute_describe(table_name)?,
            Statement::Explain {
                describe_alias:
                    sqlparser::ast::DescribeAlias::Describe | sqlparser::ast::DescribeAlias::Desc,
                statement,
                ..
            } => self.execute_describe_query(statement)?,
            stmt @ Statement::Explain { .. } => self.execute_explain(stmt)?,
            stmt @ Statement::Copy { to: true, .. } => self.execute_copy(stmt)?,
            _ => unreachable!("`statement_kind` makes every other statement a context change"),
        })
    }

    /// The change that `stmt` makes to the context, which `statement_kind` gives as a context
    /// change.
    fn describe_change(&mut self, stmt: &Statement) -> PolarsResult<ContextChange> {
        match stmt {
            Statement::Query(query) => match query.body.as_ref() {
                SetExpr::Insert(Statement::Insert(insert)) => {
                    self.describe_insert(insert, Some(query))
                },
                _ => unreachable!("`statement_kind` gives only an INSERT body a context change"),
            },
            Statement::Insert(insert) => self.describe_insert(insert, None),
            stmt @ Statement::CreateTable { .. } => self.describe_create_table(stmt),
            stmt @ Statement::Drop {
                object_type: ObjectType::Table,
                ..
            } => self.describe_drop_table(stmt),
            Statement::CreateView(create_view) => self.describe_create_view(create_view),
            stmt @ Statement::Drop {
                object_type: ObjectType::View,
                ..
            } => self.describe_drop_view(stmt),
            Statement::Truncate(truncate) => self.describe_truncate_table(truncate),
            stmt @ Statement::Delete { .. } => self.describe_delete_from_table(stmt),
            Statement::Update(update) => self.describe_update(update),
            Statement::Copy {
                source,
                target,
                options,
                legacy_options,
                ..
            } => self.describe_copy_from(source, target, options, legacy_options),
            Statement::Set(set) => Ok(ContextChange::responding(
                ContextEdit::SetPartitionOverwrite(partition_overwrite_of(set)?),
                df! { "Response" => [set.to_string()] }?.lazy(),
            )),
            Statement::Use(Use::Object(name)) => {
                let parts = name_parts(name).filter(|parts| parts.iter().all(|p| !p.is_empty()));
                let Some(parts) = parts else {
                    polars_bail!(SQLInterface: "invalid name '{}' in USE", name)
                };
                Ok(ContextChange::responding(
                    ContextEdit::Use(parts),
                    df! { "Response" => [stmt.to_string()] }?.lazy(),
                ))
            },
            _ => unreachable!("`statement_kind` gives no other statement a context change"),
        }
    }

    /// What `stmt` does, or the error for a statement that the context never performs.
    /// `execute` and `resolve` both go through this, so they reject the same statements.
    fn statement_kind(&self, stmt: &Statement) -> PolarsResult<StatementKind> {
        Ok(match stmt {
            Statement::Query(query) => match query.body.as_ref() {
                SetExpr::Insert(_) => StatementKind::Context,
                SetExpr::Update(_) => {
                    polars_bail!(SQLInterface: "UPDATE does not support a WITH clause")
                },
                SetExpr::Delete(_) => {
                    polars_bail!(SQLInterface: "DELETE does not support a WITH clause")
                },
                SetExpr::Merge(_) => polars_bail!(
                    SQLInterface: "WITH before MERGE is not yet supported; put the WITH clause inside a subquery in USING"
                ),
                _ => StatementKind::Rows,
            },
            Statement::ShowTables { .. }
            | Statement::ShowFunctions { .. }
            | Statement::ShowSchemas { .. }
            | Statement::Explain { .. }
            | Statement::ExplainTable {
                hive_format: None, ..
            } => StatementKind::Rows,
            Statement::ShowDatabases { .. } => polars_bail!(
                SQLInterface: "`SHOW DATABASES` is not supported; `SHOW SCHEMAS` lists the schemas of attached catalogs"
            ),
            Statement::ShowVariable { variable }
                if variable.first().is_some_and(|word| {
                    word.quote_style.is_none() && word.value.eq_ignore_ascii_case("NAMESPACES")
                }) =>
            {
                polars_bail!(
                    SQLInterface: "`SHOW NAMESPACES` is not supported; `SHOW SCHEMAS` lists the schemas of attached catalogs"
                )
            },
            Statement::Copy { to: true, .. } => StatementKind::WriteFile,
            Statement::Copy { source, target, .. } => {
                self.copy_from_target(source, target)?;
                StatementKind::Context
            },
            Statement::CreateTable { .. }
            | Statement::CreateView(_)
            | Statement::Insert(_)
            | Statement::Delete { .. }
            | Statement::Update(_)
            | Statement::Truncate(_)
            | Statement::Drop {
                object_type: ObjectType::Table | ObjectType::View,
                ..
            } => StatementKind::Context,
            Statement::CreateSchema { .. } => {
                let (name, ..) = create_schema_parts(stmt)?;
                return Err(self.schema_ddl_error("CREATE SCHEMA", name));
            },
            Statement::Drop {
                object_type: ObjectType::Schema,
                ..
            } => {
                let (name, _) = drop_schema_parts(stmt)?;
                return Err(self.schema_ddl_error("DROP SCHEMA", name));
            },
            Statement::AlterTable(alter) => return Err(self.alter_table_error(&alter.name)),
            Statement::Merge(merge) => return Err(self.merge_error(merge)),
            Statement::StartTransaction { .. }
            | Statement::Commit { .. }
            | Statement::Rollback { .. }
            | Statement::Savepoint { .. }
            | Statement::ReleaseSavepoint { .. }
            | Statement::Set(Set::SetTransaction { .. }) => polars_bail!(
                SQLInterface: "`{}` is not supported: there are no transactions, and each statement applies as it runs",
                transaction_keywords(stmt)
            ),
            Statement::Set(set) => {
                // The value is checked after binding.
                polars_ensure!(
                    sets_partition_overwrite(set),
                    SQLInterface: "{}", unsupported_set(set)
                );
                polars_ensure!(
                    !self.single_statement,
                    SQLInterface: "`SET` has no effect here, as the context runs one statement; use it with `SQLContext.execute`"
                );
                StatementKind::Context
            },
            Statement::Use(Use::Object(_)) => {
                polars_ensure!(
                    !self.single_statement,
                    SQLInterface: "`USE` has no effect here, as the context runs one statement; use it with `SQLContext.execute`"
                );
                StatementKind::Context
            },
            _ => polars_bail!(SQLInterface: "`{}` statements are not supported", kind_of(stmt)),
        })
    }

    pub(crate) fn execute_query(&mut self, query: &Query) -> PolarsResult<LazyFrame> {
        with_query_stack(|| {
            // A nested query does not read the SELECT aliases around it.
            let outer_aliases = std::mem::take(&mut self.select_aliases);
            let lf = self.execute_query_body(query);
            self.select_aliases = outer_aliases;
            lf
        })
    }

    fn execute_query_body(&mut self, query: &Query) -> PolarsResult<LazyFrame> {
        self.register_ctes(query)?;
        self.validate_query(query)?;

        let lf = self.process_query(&query.body, &query.order_by)?;
        self.process_limit_offset(lf, &query.limit_clause, &query.fetch)
    }

    pub(crate) fn get_frame_schema(&mut self, frame: &mut LazyFrame) -> PolarsResult<Arc<Schema>> {
        frame.schema_with_arenas(&mut self.lp_arena, &mut self.expr_arena)
    }

    /// `expr` with each subquery, and each read of its result, replaced by a null of its dtype,
    /// so that it can be typed before the subqueries are resolved.
    pub(crate) fn with_typed_subqueries(&mut self, expr: &Expr) -> PolarsResult<Expr> {
        let mut dtypes = PlHashMap::default();
        for e in expr {
            if let Expr::SubPlan(lp, names) = e {
                for (name, select_expr) in names.iter() {
                    let mut lf = LazyFrame::from((***lp).clone()).select([select_expr.clone()]);
                    let schema = self.get_frame_schema(&mut lf)?;
                    dtypes.insert(name.clone(), schema.get_at_index(0).unwrap().1.clone());
                }
            }
        }
        if dtypes.is_empty() {
            return Ok(expr.clone());
        }
        let typed_null = |name: &PlSmallStr| lit(Scalar::null(dtypes[name].clone()));
        Ok(expr.clone().map_expr(|e| match &e {
            Expr::SubPlan(_, names) => typed_null(&names[0].0),
            Expr::Column(name) if dtypes.contains_key(name) => typed_null(name),
            _ => e,
        }))
    }

    /// The relation qualifying a compound identifier (see `match_qualifier`) and the qualifier's
    /// length. Before a `FROM` is processed, any leading run naming a table qualifies.
    pub(crate) fn resolve_qualifier(
        &self,
        idents: &[Ident],
    ) -> PolarsResult<Option<(String, usize)>> {
        if self.active_relations.is_empty() {
            if self.strict_relations {
                return Ok(None);
            }
            for len in (1..idents.len()).rev() {
                let qualifier = join_idents(&idents[..len]);
                if self.get_relation_frame(&qualifier)?.is_some() {
                    return Ok(Some((qualifier, len)));
                }
            }
            return Ok(None);
        }
        match match_qualifier(idents, self.active_relations.iter()) {
            None => Ok(None),
            Some((matches, len)) => match matches.as_slice() {
                [relation] => {
                    let key = relation.key();
                    // Relations are looked up by their dotted name, which `s.t` and an alias
                    // `"s.t"` share.
                    polars_ensure!(
                        !self.active_relations.iter().any(|r| r.key() == key && r != *relation),
                        SQLInterface: "ambiguous reference to table \"{}\" (another relation in FROM has the same dotted name; use a different alias)",
                        key
                    );
                    Ok(Some((key, len)))
                },
                _ => Err(ambiguous_relation_err(
                    &join_idents(&idents[..len]),
                    &matches,
                )),
            },
        }
    }

    /// Make the relations of `from` the ones a qualified column may name.
    pub(crate) fn set_active_relations(&mut self, from: &[TableWithJoins]) {
        self.active_relations = declared_relations(from, &self.catalog_spellings);
    }

    /// The names the current statement wrote for its catalog tables, by position.
    pub(crate) fn catalog_spellings(&self) -> &CatalogSpellings {
        &self.catalog_spellings
    }

    /// Hint for a qualifier that names no relation in scope because an alias hides it.
    pub(crate) fn hidden_by_alias_hint(&self, qualifier: &str) -> Option<String> {
        self.active_relations.iter().find_map(|alias| {
            let alias = alias.key();
            let table = self.table_aliases.get(&alias)?;
            qualifier_names(table, qualifier)
                .then(|| format!("; table \"{qualifier}\" is hidden by alias \"{alias}\""))
        })
    }

    /// Resolve a relation innermost-scope-first: a `FROM` alias, then a CTE, then
    /// a registered table.
    fn get_table_from_current_scope(&self, name: &str) -> PolarsResult<Option<LazyFrame>> {
        if let Some(aliased) = get_ignoring_case(&self.table_aliases, name)? {
            if let Some(lf) = self.get_table_unaliased(aliased)? {
                return Ok(Some(lf));
            }
        }
        self.get_table_unaliased(name)
    }

    /// The frame of the relation `name` that a qualified column reads, exact names first.
    pub(crate) fn get_relation_frame(&self, name: &str) -> PolarsResult<Option<LazyFrame>> {
        if let Some(lf) = self.from_item_frames.get(name) {
            return Ok(Some(lf.clone()));
        }
        if let Some(lf) = self.get_table_from_current_scope(name)? {
            return Ok(Some(lf));
        }
        Ok(get_ignoring_case(&self.from_item_frames, name)?.cloned())
    }

    fn get_table_unaliased(&self, name: &str) -> PolarsResult<Option<LazyFrame>> {
        if let Some(lf) = self.get_local_table(name)? {
            return Ok(Some(lf));
        }
        Ok(get_ignoring_case(&self.catalog_tables, name)?.cloned())
    }

    /// The frame of the CTE, registered table or view `name`.
    fn get_local_table(&self, name: &str) -> PolarsResult<Option<LazyFrame>> {
        if let Some(lf) = get_ignoring_case(&self.cte_map, name)? {
            return Ok(Some(lf.clone()));
        }
        if let Some(lf) = self.table_map.read().unwrap().get_ignoring_case(name)? {
            return Ok(Some(lf.clone()));
        }
        self.get_view(name)
    }

    /// The file at the path that a name in single quotes gives, unless it is read as a table.
    fn read_quoted_path(&mut self, name: &ObjectName) -> PolarsResult<Option<(String, LazyFrame)>> {
        match self.quoted_file_path(name)? {
            Some(path) => PolarsTableFunctions::read_path(path, self),
            None => Ok(None),
        }
    }

    /// A file is only read; it is no target of a statement that changes a table.
    fn check_target_is_no_file(&self, target: &TableFactor, statement: &str) -> PolarsResult<()> {
        if let TableFactor::Table { name, .. } = target {
            polars_ensure!(
                self.quoted_file_path(name)?.is_none(),
                SQLInterface: "{} of a file is not supported", statement
            );
        }
        Ok(())
    }

    /// The path of `name`, if `FROM` reads it as a file and not as a table.
    pub(crate) fn quoted_file_path<'a>(
        &self,
        name: &'a ObjectName,
    ) -> PolarsResult<Option<&'a str>> {
        Ok(match quoted_file(name) {
            Some(path) if self.get_local_table(path)?.is_none() => Some(path),
            _ => None,
        })
    }

    /// The frame of the CTE, registered table, view or catalog table `name`, with its name as
    /// written.
    pub(crate) fn get_named_table(&self, name: &ObjectName) -> PolarsResult<(String, LazyFrame)> {
        self.get_unlocated_named_table(name)
            .map_err(|e| locate(e, SqlLocationKind::Exact, name.span()))
    }

    fn get_unlocated_named_table(&self, name: &ObjectName) -> PolarsResult<(String, LazyFrame)> {
        let tbl_name = object_name_to_string(name);
        if let Some(lf) = self.get_table_unaliased(&tbl_name)? {
            return Ok((tbl_name, lf));
        }
        if is_information_schema_columns(&tbl_name) {
            return Ok((tbl_name, self.information_schema_columns()?));
        }
        let hint = name_parts(name)
            .and_then(|parts| self.catalogs.unresolved_hint(&parts))
            .unwrap_or_default();
        // A name in single quotes may have been meant as a path.
        let read_fns = PolarsTableFunctions::keywords()
            .iter()
            .copied()
            .filter(|name| name.starts_with("read_"))
            .collect::<Vec<_>>();
        let hint = match quoted_path(name) {
            Some(_) if hint.is_empty() && !read_fns.is_empty() && self.allow_file_reads => {
                format!(
                    "; to read it as a file, use one of: {}",
                    read_fns.join(", ")
                )
            },
            _ => hint,
        };
        polars_bail!(SQLInterface: "relation '{}' was not found{}", tbl_name, hint);
    }

    /// A row per column of each registered table and view, in the order of their names.
    fn information_schema_columns(&self) -> PolarsResult<LazyFrame> {
        let mut table_names = Vec::new();
        let mut column_names = Vec::new();
        let mut positions = Vec::new();
        let mut data_types = Vec::new();
        // In a view, the views that read this table are not listed, as that plans them again.
        let in_view = !self.views_in_progress.is_empty();
        let reads_columns_table =
            |_: &Query, tables: &[String]| tables.iter().any(|t| is_information_schema_columns(t));
        for name in self.get_tables() {
            let table = self.table_map.read().unwrap().get(&name).cloned();
            let mut lf = match table {
                Some(lf) => lf,
                None => {
                    let Some((_, view)) = self.find_view(&name)? else {
                        continue;
                    };
                    if in_view
                        && self.view_reads(&view, &reads_columns_table, &mut PlHashSet::new())
                    {
                        continue;
                    }
                    match self.get_view(&name)? {
                        Some(lf) => lf,
                        None => continue,
                    }
                },
            };
            let schema = lf.collect_schema()?;
            for (position, (column, dtype)) in schema.iter().enumerate() {
                table_names.push(name.clone());
                column_names.push(column.to_string());
                positions.push(position as i32 + 1);
                data_types.push(dtype.to_string());
            }
        }
        let n_rows = table_names.len();
        let columns = vec![
            Column::new(PlSmallStr::from_static("table_name"), table_names),
            Column::new(PlSmallStr::from_static("column_name"), column_names),
            Column::new(PlSmallStr::from_static("ordinal_position"), positions),
            Column::new(PlSmallStr::from_static("data_type"), data_types),
            Column::new_scalar(
                PlSmallStr::from_static("is_nullable"),
                Scalar::from(PlSmallStr::from_static("YES")),
                n_rows,
            ),
        ];
        Ok(DataFrame::new(n_rows, columns)?.lazy())
    }

    /// The view `name` refers to (ignoring case, as in `FROM`), with its name.
    fn find_view(&self, name: &str) -> PolarsResult<Option<(String, Arc<View>)>> {
        let views = self.views.read().unwrap();
        Ok(key_ignoring_case(&views, name)?.map(|key| (key.clone(), views[key].clone())))
    }

    /// The plan of the view `name` refers to, planned once per statement unless it reads
    /// `RANDOM()`, so that each read of such a view draws its own values.
    fn get_view(&self, name: &str) -> PolarsResult<Option<LazyFrame>> {
        let Some((key, view)) = self.find_view(name)? else {
            return Ok(None);
        };
        polars_ensure!(
            !self.views_in_progress.contains(&key),
            SQLInterface: "view '{}' reads itself", key
        );
        if let Some(lf) = self.view_frames.lock().unwrap().get(&key) {
            return Ok(Some(lf.clone()));
        }
        // Positions in the view's own text: locate at its name.
        let lf = self.plan_view(&key, &view).map_err(without_positions)?;
        let reads_random = |query: &Query, _: &[String]| contains_random(query, true);
        if !self.view_reads(&view, &reads_random, &mut PlHashSet::new()) {
            self.view_frames.lock().unwrap().insert(key, lf.clone());
        }
        Ok(Some(lf))
    }

    /// Whether `view`, or a view it reads, is matched by `matches`, which gets the query of a
    /// view, with its macros expanded, and the relations the query names, other than its CTEs.
    /// `seen` holds the views checked so far.
    fn view_reads(
        &self,
        view: &View,
        matches: &impl Fn(&Query, &[String]) -> bool,
        seen: &mut PlHashSet<String>,
    ) -> bool {
        let expanded = self.macros.expanded(&view.query).ok().flatten();
        let query = expanded.as_ref().unwrap_or(&view.query);
        let mut collector = TableIdentifierCollector {
            include_schema: true,
            ..Default::default()
        };
        let _ = dyn_visit::visit(query, &mut collector);
        // Leave out the names that a CTE of the query hides.
        let names: Vec<String> = referenced_ctes(query, &collector.tables)
            .into_iter()
            .map(|idx| collector.tables[idx].clone())
            .collect();
        if matches(query, &names) {
            return true;
        }
        names.iter().any(|name| match self.find_view(name) {
            Ok(Some((key, view))) => seen.insert(key) && self.view_reads(&view, matches, seen),
            _ => false,
        })
    }

    /// Whether `node`, or a view it reads, calls `RANDOM()`, other than in an uncorrelated
    /// subquery expression, which is evaluated once.
    pub(crate) fn draws_random(&self, node: &(impl Visit + ?Sized)) -> bool {
        if contains_random(node, true) && draws_random_per_row(node, &self.catalog_spellings) {
            return true;
        }
        if self.views.read().unwrap().is_empty() {
            return false;
        }
        let mut collector = TableIdentifierCollector {
            include_schema: true,
            ..Default::default()
        };
        let _ = dyn_visit::visit(node, &mut collector);
        let reads_random = |query: &Query, _: &[String]| contains_random(query, true);
        let mut seen = PlHashSet::new();
        collector.tables.iter().any(|name| {
            // A CTE hides a view, and runs once.
            !matches!(get_ignoring_case(&self.cte_map, name), Ok(Some(_)))
                && matches!(self.find_view(name), Ok(Some((_, view)))
                if self.view_reads(&view, &reads_random, &mut seen))
        })
    }

    /// Plan the view `key` against the current tables, in a context of its own.
    fn plan_view(&self, key: &str, view: &View) -> PolarsResult<LazyFrame> {
        let mut ctx = self.view_context(key);
        let mut expanded = self.macros.expanded(&view.query)?;
        if let Some(query) = &mut expanded {
            desugar_quantified_subqueries(query);
        }
        let query = expanded.as_ref().unwrap_or(&view.query);
        let bound = ctx.bind_query(query)?;
        let lf = ctx.execute_query(bound.as_ref().unwrap_or(query))?;
        let lf = ctx.rename_columns_from_table_alias(lf, &view.alias)?;
        lf.set_cached_arena(ctx.lp_arena, ctx.expr_arena);
        Ok(lf)
    }

    /// A context to plan the query of view `key` in, which sees the tables and views but no
    /// state of the current statement.
    fn view_context(&self, key: &str) -> Self {
        let mut views_in_progress = self.views_in_progress.clone();
        views_in_progress.push(key.to_owned());
        Self {
            table_map: self.table_map.clone(),
            views: self.views.clone(),
            view_frames: self.view_frames.clone(),
            table_datasets: self.table_datasets.clone(),
            views_in_progress,
            macros: self.macros.clone(),
            function_registry: self.function_registry.clone(),
            custom_function_registry: self.custom_function_registry,
            allow_file_reads: self.allow_file_reads,
            default_credential_provider: self.default_credential_provider,
            statement_time: self.statement_time.clone(),
            ..Default::default()
        }
    }

    /// Restore the catalog tables of a deferred statement: (name as written, full name, plan).
    pub(crate) fn restore_catalog_tables(&mut self, tables: Vec<SqlCatalogTable>) {
        let to_strings = |parts: &[PlSmallStr]| parts.iter().map(|p| p.to_string()).collect();
        for (written, full, plan) in tables {
            let full: Vec<String> = to_strings(&full);
            self.catalog_tables
                .insert(full.join("."), LazyFrame::from(plan));
            self.catalog_names.push((to_strings(&written), full));
        }
    }

    /// The registered table or view `name` refers to (ignoring case, as in `FROM`).
    fn registered_table_key(&self, name: &str) -> PolarsResult<Option<String>> {
        if let Some(key) = self.table_map.read().unwrap().key(name)? {
            return Ok(Some(key.clone()));
        }
        Ok(self.find_view(name)?.map(|(key, _)| key))
    }

    /// Execute a query in an isolated context. This prevents subqueries from mutating
    /// arenas and other context state. Returns both the LazyFrame *and* its associated
    /// Schema (so that the correct arenas are used when determining schema).
    pub(crate) fn execute_isolated<F>(&mut self, query: F) -> PolarsResult<LazyFrame>
    where
        F: FnOnce(&mut Self) -> PolarsResult<LazyFrame>,
    {
        let mut ctx = self.isolated();
        // Not a subquery scope; a subquery caller counts one itself.
        ctx.nesting = self.nesting;

        // Execute query with clean state (eg: nested/subquery)
        let lf = query(&mut ctx)?;

        // Save state
        lf.set_cached_arena(ctx.lp_arena, ctx.expr_arena);

        Ok(lf)
    }

    fn expr_or_ordinal(
        &mut self,
        e: &SQLExpr,
        exprs: &[Expr],
        selected: Option<&[Expr]>,
        schema: Option<&Schema>,
        output_aliases: &OutputAliases,
        clause: &str,
    ) -> PolarsResult<Expr> {
        if let Some(name) = whole_item_alias(e, output_aliases) {
            return Ok(col(name.clone()));
        }
        match e {
            SQLExpr::UnaryOp {
                op: SQLUnaryOperator::Minus,
                expr,
            } if matches!(
                **expr,
                SQLExpr::Value(ValueWithSpan {
                    value: SQLValue::Number(_, _),
                    ..
                })
            ) =>
            {
                if let SQLExpr::Value(ValueWithSpan {
                    value: SQLValue::Number(ref idx, _),
                    ..
                }) = **expr
                {
                    Err(polars_err!(
                    SQLSyntax:
                    "negative ordinal values are invalid for {}; found -{}",
                    clause,
                    idx
                    ))
                } else {
                    unreachable!()
                }
            },
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::Number(idx, _),
                ..
            }) => {
                // note: sql queries are 1-indexed
                let idx = idx.parse::<usize>().map_err(|_| {
                    polars_err!(
                        SQLSyntax:
                        "{} ordinal value must be a positive integer; found {}",
                        clause,
                        idx
                    )
                })?;
                // note: "selected" cols represent final projection order, so we use those for
                // ordinal resolution. "exprs" may include cols that are subsequently dropped.
                let cols = if let Some(cols) = selected {
                    cols
                } else {
                    exprs
                };
                Ok(idx
                    .checked_sub(1)
                    .and_then(|i| cols.get(i))
                    .ok_or_else(|| {
                        polars_err!(
                            SQLInterface:
                            "{} ordinal value must refer to a valid column; found {}",
                            clause,
                            idx
                        )
                    })?
                    .clone())
            },
            SQLExpr::Value(v) => Err(polars_err!(
                SQLSyntax:
                "{} requires a valid expression or positive ordinal; found {}", clause, v,
            )),
            _ => parse_sql_expr(e, self, schema),
        }
    }

    /// Track the columns of the joined relation `r_name` that also exist on the left
    /// side, and so are stored under an aliased name in the joined frame. The other
    /// relations of the right input (`right_relations`) refer to these columns too.
    pub(crate) fn record_joined_aliases(
        &mut self,
        r_name: &str,
        right_relations: &[String],
        left_schema: &Schema,
        right_schema: &Schema,
        joined_schema: &Schema,
    ) -> PolarsResult<()> {
        let suffix = join_suffix(r_name);
        let renamed: PlHashMap<String, String> = right_schema
            .iter_names()
            .filter(|name| left_schema.contains(name))
            .filter_map(|name| {
                let aliased_name = format!("{name}{suffix}");
                joined_schema
                    .contains(aliased_name.as_str())
                    .then(|| (name.to_string(), aliased_name))
            })
            .collect();
        for relation in right_relations {
            if relation == r_name {
                continue;
            }
            let Some(mut relation_lf) = self.get_relation_frame(relation)? else {
                continue;
            };
            let relation_schema = self.get_frame_schema(&mut relation_lf)?;
            let aliases = self.joined_aliases.entry(relation.clone()).or_default();
            for name in aliases.values_mut() {
                if let Some(aliased_name) = renamed.get(name.as_str()) {
                    *name = aliased_name.clone();
                }
            }
            for (name, aliased_name) in &renamed {
                if relation_schema.contains(name) && !aliases.contains_key(name) {
                    aliases.insert(name.clone(), aliased_name.clone());
                }
            }
        }
        self.joined_aliases.insert(r_name.to_string(), renamed);
        Ok(())
    }

    /// Error if the unqualified column `name` exists in more than one of the joined
    /// relations of the current `FROM`.
    pub(crate) fn check_unqualified_column(&self, name: &str) -> PolarsResult<()> {
        match &self.join_base {
            Some(base) => check_ambiguous_column(
                name,
                &self.joined_aliases,
                &base.table_name,
                &base.using_cols,
                &self.active_relations,
            ),
            None => Ok(()),
        }
    }

    /// Set the join base of a block from its `FROM`, once its relations are resolved.
    /// Unqualified columns of the block are checked against it.
    pub(crate) fn set_join_base(&mut self, from: &[TableWithJoins]) {
        self.join_base = from.first().and_then(|first| {
            Some(JoinBase {
                table_name: get_table_name(&first.relation)?,
                using_cols: from
                    .iter()
                    .flat_map(|tbl_expr| &tbl_expr.joins)
                    .filter_map(|join| {
                        let cols = get_using_cols(&join.join_operator)?;
                        let r_name = get_table_name(&join.relation)?;
                        Some(cols.map(move |c| (r_name.clone(), c)))
                    })
                    .flatten()
                    .collect(),
            })
        });
    }

    /// Check the SELECT and WHERE expressions of a block for ambiguous unqualified
    /// columns (if there were joins). `schema` is the schema of the joined frame.
    pub(crate) fn check_select_column_refs(
        &self,
        select_stmt: &Select,
        schema: &Schema,
    ) -> PolarsResult<()> {
        let Some(base) = &self.join_base else {
            return Ok(());
        };
        if self.joined_aliases.is_empty() {
            return Ok(());
        }
        let check_expr = |e: &SQLExpr| {
            check_for_ambiguous_column_refs(
                e,
                &self.joined_aliases,
                &base.table_name,
                &base.using_cols,
                &self.active_relations,
                schema,
            )
        };
        for item in &select_stmt.projection {
            match item {
                SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
                    check_expr(e)?
                },
                // `s.*` reads a struct column `s` when no relation is named `s`.
                SelectItem::QualifiedWildcard(
                    SelectItemQualifiedWildcardKind::ObjectName(name),
                    _,
                ) => check_expr(&SQLExpr::CompoundIdentifier(wildcard_parts(name)))?,
                _ => {},
            }
        }
        if let Some(where_expr) = &select_stmt.selection {
            check_expr(where_expr)?;
        }
        Ok(())
    }

    /// The joined-frame name of a column of `tbl_name`, as `resolve_qualifier` returned it.
    pub(super) fn resolve_name(&self, tbl_name: &str, column_name: &str) -> String {
        if let Some(aliases) = self.joined_aliases.get(tbl_name) {
            if let Some(name) = aliases.get(column_name) {
                return name.to_string();
            }
        }
        column_name.to_string()
    }

    // ORDER BY belongs to the whole set expression. A parenthesized query
    // still applies its own clauses through execute_query.
    fn process_set_operand(&mut self, expr: &SetExpr) -> PolarsResult<LazyFrame> {
        self.execute_isolated(|ctx| ctx.process_query(expr, &None))
    }

    fn process_query(
        &mut self,
        expr: &SetExpr,
        order_by: &Option<OrderBy>,
    ) -> PolarsResult<LazyFrame> {
        match expr {
            SetExpr::Select(select_stmt) => self.execute_select(select_stmt, order_by),
            SetExpr::Query(nested_query) => {
                // The CTEs of a parenthesized query stay visible to the ORDER BY wrapping it.
                let lf = self.execute_query(nested_query)?;
                self.process_order_by(lf, order_by, None, &OutputAliases::new())
            },
            SetExpr::SetOperation {
                op: SetOperator::Union,
                set_quantifier,
                left,
                right,
            } => self.process_union(left, right, set_quantifier, order_by),

            #[cfg(feature = "semi_anti_join")]
            SetExpr::SetOperation {
                op: op @ (SetOperator::Intersect | SetOperator::Except),
                set_quantifier,
                left,
                right,
            } => self.process_except_intersect(left, right, op, set_quantifier, order_by),

            SetExpr::Values(Values {
                explicit_row: _,
                rows,
                value_keyword: _,
            }) => {
                let lf = self.process_values(rows.iter().map(|p| &p.content))?;
                self.process_order_by(lf, order_by, None, &OutputAliases::new())
            },

            SetExpr::Table(tbl) => {
                if let Some(table_name) = tbl.table_name.as_ref() {
                    let name = match &tbl.schema_name {
                        Some(schema_name) => format!("{schema_name}.{table_name}"),
                        None => table_name.clone(),
                    };
                    let lf = match self.get_table_from_current_scope(&name)? {
                        None if is_information_schema_columns(&name) => {
                            Some(self.information_schema_columns()?)
                        },
                        lf => lf,
                    };
                    lf.ok_or_else(|| {
                        polars_err!(
                            SQLInterface: "no table or alias named '{}' found",
                            tbl
                        )
                    })
                } else {
                    polars_bail!(SQLInterface: "'TABLE' requires valid table name")
                }
            },
            op => {
                polars_bail!(SQLInterface: "'{}' operation is currently unsupported", op)
            },
        }
    }

    // Collect compatible operations, retaining each positional UNION quantifier.
    // Popping the pending operands visits them in SQL order.
    fn set_operands<'a>(
        mut left: &'a SetExpr,
        mut right: &'a SetExpr,
        op: SetOperator,
        mut quantifier: SetQuantifier,
    ) -> (&'a SetExpr, SetOperand<'a>, Vec<SetOperand<'a>>) {
        use SetQuantifier::{All, Distinct, None as ImplicitDistinct};
        #[cfg(feature = "diagonal_concat")]
        use SetQuantifier::{AllByName, ByName, DistinctByName};

        let mut pending = Vec::new();
        while let SetExpr::SetOperation {
            op: inner_op,
            set_quantifier,
            left: inner_left,
            right: inner_right,
        } = left
        {
            let compatible = match (quantifier, *set_quantifier) {
                (All, All | Distinct | ImplicitDistinct) | (Distinct | ImplicitDistinct, All) => {
                    op == SetOperator::Union
                },
                #[cfg(feature = "diagonal_concat")]
                (AllByName, AllByName) | (ByName | DistinctByName, ByName | DistinctByName) => {
                    op == SetOperator::Union
                },
                (Distinct | ImplicitDistinct, Distinct | ImplicitDistinct) => true,
                _ => false,
            };
            if op != *inner_op || !compatible {
                break;
            }
            pending.push((quantifier, right));
            quantifier = *set_quantifier;
            left = inner_left;
            right = inner_right;
        }
        (left, (quantifier, right), pending)
    }

    #[cfg(feature = "semi_anti_join")]
    fn process_except_intersect(
        &mut self,
        left: &SetExpr,
        right: &SetExpr,
        op: &SetOperator,
        quantifier: &SetQuantifier,
        order_by: &Option<OrderBy>,
    ) -> PolarsResult<LazyFrame> {
        let (first, (_, second), mut pending) = Self::set_operands(left, right, *op, *quantifier);
        let mut lf = self.process_set_operand(first)?;
        let mut rf = self.process_set_operand(second)?;
        if pending.is_empty() {
            lf = self.combine_except_intersect(lf, rf, op, quantifier)?;
        } else {
            let mut frames = Vec::with_capacity(pending.len() + 2);
            let mut schema = self.get_frame_schema(&mut lf)?;
            frames.push(lf);
            loop {
                let right_schema = self.get_frame_schema(&mut rf)?;
                let same_types = schema.iter_values().eq(right_schema.iter_values());
                if same_types {
                    // Only EXCEPT concatenates the right inputs before joining.
                    if *op == SetOperator::Except
                        && schema.iter_names().ne(right_schema.iter_names())
                    {
                        rf = rf.rename(right_schema.iter_names(), schema.iter_names(), true);
                    }
                    frames.push(rf);
                } else {
                    // Apply type conversions and width checks in the original order.
                    let prefix = self.combine_set_run(frames, op, quantifier)?;
                    frames = vec![self.combine_except_intersect(prefix, rf, op, quantifier)?];
                }
                let Some((_, next)) = pending.pop() else {
                    break;
                };
                rf = self.process_set_operand(next)?;
                if !same_types {
                    schema = self.get_frame_schema(&mut frames[0])?;
                }
            }
            lf = self.combine_set_run(frames, op, quantifier)?;
        }
        self.process_order_by(lf, order_by, None, &OutputAliases::new())
    }

    #[cfg(feature = "semi_anti_join")]
    fn combine_set_run(
        &mut self,
        mut frames: Vec<LazyFrame>,
        op: &SetOperator,
        quantifier: &SetQuantifier,
    ) -> PolarsResult<LazyFrame> {
        if frames.len() == 1 {
            return Ok(frames.pop().unwrap());
        }
        if *op == SetOperator::Except {
            // A EXCEPT B EXCEPT C can exclude B and C in one anti join.
            let mut inputs = frames.into_iter();
            let lf = inputs.next().unwrap();
            let rf = if inputs.len() == 1 {
                inputs.next().unwrap()
            } else {
                concat(
                    inputs.as_slice(),
                    UnionArgs {
                        maintain_order: false,
                        ..Default::default()
                    },
                )?
            };
            return self.combine_except_intersect(lf, rf, op, quantifier);
        }
        // Pair neighboring inputs to keep the join depth logarithmic.
        while frames.len() > 1 {
            let mut next = Vec::with_capacity(frames.len().div_ceil(2));
            let mut inputs = frames.into_iter();
            while let Some(lf) = inputs.next() {
                next.push(match inputs.next() {
                    Some(rf) => self.combine_except_intersect(lf, rf, op, quantifier)?,
                    None => lf,
                });
            }
            frames = next;
        }
        Ok(frames.pop().unwrap())
    }

    #[cfg(feature = "semi_anti_join")]
    fn combine_except_intersect(
        &mut self,
        mut lf: LazyFrame,
        mut rf: LazyFrame,
        op: &SetOperator,
        quantifier: &SetQuantifier,
    ) -> PolarsResult<LazyFrame> {
        let (join_type, op_name) = match op {
            SetOperator::Except => (JoinType::Anti, "EXCEPT"),
            SetOperator::Intersect => (JoinType::Semi, "INTERSECT"),
            _ => unreachable!("process_except_intersect is only reached for EXCEPT/INTERSECT"),
        };

        let by_name = matches!(quantifier, SetQuantifier::ByName);
        // The result has the rows, and so the types, of the left input.
        (lf, rf) = self.align_set_operands(lf, rf, by_name, |dtypes| {
            let right = with_time_zones_of(&dtypes[1], &dtypes[0]);
            (right != dtypes[1]).then(|| vec![dtypes[0].clone(), right])
        })?;
        let lf_schema = self.get_frame_schema(&mut lf)?;
        let rf_schema = self.get_frame_schema(&mut rf)?;

        let lf_cols: Vec<_> = lf_schema.iter_names_cloned().map(col).collect();
        let bag_semantics = matches!(quantifier, SetQuantifier::All);
        let rf_cols = match quantifier {
            SetQuantifier::ByName => None,
            SetQuantifier::Distinct | SetQuantifier::None | SetQuantifier::All => {
                let rf_cols: Vec<_> = rf_schema.iter_names_cloned().map(col).collect();
                if lf_cols.len() != rf_cols.len() {
                    polars_bail!(SQLInterface: "{} requires equal number of columns in each table (use '{} BY NAME' to combine mismatched tables)", op_name, op_name)
                }
                Some(rf_cols)
            },
            _ => {
                polars_bail!(SQLInterface: "'{} {}' is not supported", op_name, quantifier.to_string())
            },
        };

        // The rows are compared as values of each column's common type, as UNION
        // combines them.
        let mut lf_casts = Vec::new();
        let mut rf_casts = Vec::new();
        for (i, (l_name, l_dtype)) in lf_schema.iter().enumerate() {
            let right = match rf_cols {
                Some(_) => rf_schema.get_at_index(i),
                None => rf_schema
                    .get_full(l_name)
                    .map(|(_, name, dtype)| (name, dtype)),
            };
            let Some((r_name, r_dtype)) = right else {
                continue;
            };
            if l_dtype != r_dtype {
                let dtype = try_get_supertype(l_dtype, r_dtype)?;
                lf_casts.push(cast_matching_struct_fields(l_name, l_dtype, &dtype));
                rf_casts.push(cast_matching_struct_fields(r_name, r_dtype, &dtype));
            }
        }
        if !lf_casts.is_empty() {
            lf = lf.with_columns(lf_casts);
            rf = rf.with_columns(rf_casts);
        }

        let lf = if bag_semantics {
            let occurrence_col = unique_column_name();
            let mut lf_on = lf_cols.clone();
            let mut rf_on =
                rf_cols.expect("ALL quantifier always resolves the right-hand columns above");

            lf = lf.with_column(
                int_range(lit(0), len(), 1, DataType::Int64)
                    .over(lf_cols.clone())?
                    .alias(occurrence_col.clone()),
            );
            rf = rf.with_column(
                int_range(lit(0), len(), 1, DataType::Int64)
                    .over(rf_on.clone())?
                    .alias(occurrence_col.clone()),
            );
            lf_on.push(col(occurrence_col.clone()));
            rf_on.push(col(occurrence_col.clone()));

            let joined_tbl = lf
                .join_builder()
                .with(rf)
                .how(join_type)
                .join_nulls(true)
                .left_on(lf_on)
                .right_on(rf_on)
                .finish()?;
            joined_tbl.drop(cols([occurrence_col]))
        } else {
            let join = lf.join_builder().with(rf).how(join_type).join_nulls(true);
            let joined_tbl = match rf_cols {
                Some(rf_cols) => join.left_on(lf_cols).right_on(rf_cols).finish(),
                None => join.on(lf_cols).finish(),
            }?;
            joined_tbl.unique(None, UniqueKeepStrategy::Any)
        };
        Ok(lf)
    }

    // Align timestamps before finding a common type, including inside nested columns.
    fn union_time_zones(left: &DataType, right: &DataType) -> Option<Vec<DataType>> {
        if holds_timestamp(left) && holds_timestamp(right) {
            align_time_zones(&[left.clone(), right.clone()])
        } else {
            None
        }
    }

    #[cfg(feature = "diagonal_concat")]
    fn union_by_name(
        &mut self,
        inputs: Vec<LazyFrame>,
        opts: UnionArgs,
        distinct: bool,
    ) -> PolarsResult<LazyFrame> {
        let finish = |frames: Vec<LazyFrame>| -> PolarsResult<LazyFrame> {
            let lf = concat_lf_diagonal(frames, opts)?;
            Ok(if distinct {
                lf.unique(None, UniqueKeepStrategy::Any)
            } else {
                lf
            })
        };
        if inputs.len() == 2 {
            return finish(inputs);
        }

        // A flat concat casts straight to the final type. Track intermediate
        // conversions by name, including across inputs where a column is absent.
        let mut columns: PlHashMap<PlSmallStr, (DataType, Vec<usize>)> = PlHashMap::default();
        let mut frames = Vec::with_capacity(inputs.len());
        let mut casts: Vec<PlHashMap<PlSmallStr, Expr>> = Vec::with_capacity(inputs.len());
        let apply_casts = |frames: Vec<LazyFrame>, casts: Vec<PlHashMap<PlSmallStr, Expr>>| {
            frames
                .into_iter()
                .zip(casts)
                .map(|(frame, exprs)| {
                    if exprs.is_empty() {
                        frame
                    } else {
                        frame.with_columns(exprs.into_values().collect::<Vec<_>>())
                    }
                })
                .collect()
        };
        for mut frame in inputs {
            let schema = self.get_frame_schema(&mut frame)?;
            // DISTINCT equates signed zeros. They become different strings if
            // we cast before deduplicating the preceding rows.
            if distinct
                && frames.len() > 1
                && schema.iter().any(|(name, dtype)| {
                    dtype.leaf_dtype().is_string()
                        && columns
                            .get(name)
                            .is_some_and(|(dt, _)| dt.leaf_dtype().is_float())
                })
            {
                let prefix = finish(apply_casts(frames, casts))?;
                frames = vec![prefix];
                casts = vec![PlHashMap::default()];
                for (_, indices) in columns.values_mut() {
                    indices.clear();
                    indices.push(0);
                }
            }
            let i = frames.len();
            casts.push(PlHashMap::default());
            for (name, dtype) in schema.iter() {
                let (common, indices) = columns
                    .entry(name.clone())
                    .or_insert_with(|| (dtype.clone(), Vec::new()));
                if dtype != common {
                    let aligned = Self::union_time_zones(common, dtype);
                    let (left, right) = match &aligned {
                        Some(types) => (&types[0], &types[1]),
                        None => (&*common, dtype),
                    };
                    let st = try_get_supertype(left, right)?;
                    let mut cast = |j: usize, from: &DataType, to: &DataType| {
                        let expr = casts[j].remove(name).unwrap_or_else(|| col(name.clone()));
                        let expr = cast_time_zone(expr, from, to);
                        let expr = if &st == to {
                            expr
                        } else if st.leaf_dtype().is_decimal() {
                            expr.strict_cast(st.clone())
                        } else {
                            expr.cast(st.clone())
                        };
                        casts[j].insert(name.clone(), expr);
                    };
                    if st != *common {
                        for &j in indices.iter() {
                            cast(j, common, left);
                        }
                    }
                    if st != *dtype {
                        cast(i, dtype, right);
                    }
                    *common = st;
                }
                indices.push(i);
            }
            frames.push(frame);
        }
        finish(apply_casts(frames, casts))
    }

    /// The inputs of a set operation with timestamps of matching columns in one time zone, as
    /// `align` gives it.
    fn align_set_operands(
        &mut self,
        mut lf: LazyFrame,
        mut rf: LazyFrame,
        by_name: bool,
        align: impl Fn(&[DataType]) -> Option<Vec<DataType>>,
    ) -> PolarsResult<(LazyFrame, LazyFrame)> {
        let lf_schema = self.get_frame_schema(&mut lf)?;
        let rf_schema = self.get_frame_schema(&mut rf)?;
        let owned = |(name, dtype): (&PlSmallStr, &DataType)| (name.clone(), dtype.clone());
        let columns = lf_schema.iter().enumerate().map(|(i, left)| {
            let right = match by_name {
                true => rf_schema.get(left.0).map(|dtype| (left.0, dtype)),
                false => rf_schema.get_at_index(i),
            };
            vec![Some(owned(left)), right.map(owned)]
        });
        let aligned = align_frames(vec![lf, rf], columns, align);
        Ok(<[LazyFrame; 2]>::try_from(aligned).ok().unwrap().into())
    }

    fn process_union(
        &mut self,
        left: &SetExpr,
        right: &SetExpr,
        quantifier: &SetQuantifier,
        order_by: &Option<OrderBy>,
    ) -> PolarsResult<LazyFrame> {
        use SetQuantifier::{All, Distinct, None as ImplicitDistinct};

        let (first, (mut current, second), mut pending) =
            Self::set_operands(left, right, SetOperator::Union, *quantifier);
        let mut lf = self.process_set_operand(first)?;
        let mut rf = self.process_set_operand(second)?;
        let by_name = !matches!(quantifier, All | Distinct | ImplicitDistinct);
        (lf, rf) = self.align_set_operands(lf, rf, by_name, align_time_zones)?;

        let opts = UnionArgs {
            parallel: true,
            to_supertypes: true,
            maintain_order: false,
            ..Default::default()
        };
        let lf = match *quantifier {
            All | Distinct | ImplicitDistinct => {
                // Within one schema, the last DISTINCT subsumes all earlier ones.
                // Subsequent UNION ALL inputs must retain their duplicates.
                let finish = |mut frames: Vec<LazyFrame>, distinct_end: usize| {
                    if distinct_end != 0 {
                        let prefix = concat(&frames[..distinct_end], opts)?
                            .unique(None, UniqueKeepStrategy::Any);
                        if distinct_end == frames.len() {
                            return Ok(prefix);
                        }
                        frames.splice(..distinct_end, [prefix]);
                    }
                    concat(frames, opts)
                };
                let mut distinct_end = 0;
                let mut schema = self.get_frame_schema(&mut lf)?;
                let mut frames = Vec::with_capacity(pending.len() + 2);
                frames.push(lf);

                loop {
                    let mut rf_schema = self.get_frame_schema(&mut rf)?;
                    if schema.len() != rf_schema.len() {
                        polars_bail!(SQLInterface: "UNION requires equal number of columns in each table (use 'UNION BY NAME' to combine mismatched tables)")
                    }
                    if schema.iter_names().ne(rf_schema.iter_names()) {
                        rf = rf.rename(rf_schema.iter_names(), schema.iter_names(), true);
                    }

                    // A new time zone can change the prefix to UTC. Once it is UTC,
                    // cast only the incoming frame so the run can keep growing.
                    let mut left_casts = Vec::new();
                    let mut right_casts = Vec::new();
                    for ((name, l), r) in schema.iter().zip(rf_schema.iter_values()) {
                        if l != r
                            && let Some(types) = Self::union_time_zones(l, r)
                        {
                            if *l != types[0] {
                                left_casts.push(cast_time_zone(col(name.clone()), l, &types[0]));
                            }
                            if *r != types[1] {
                                right_casts.push(cast_time_zone(col(name.clone()), r, &types[1]));
                            }
                        }
                    }
                    if !left_casts.is_empty() {
                        let prefix = if frames.len() == 1 {
                            frames.pop().unwrap()
                        } else {
                            finish(frames, distinct_end)?
                        };
                        let mut prefix = prefix.with_columns(left_casts);
                        schema = self.get_frame_schema(&mut prefix)?;
                        frames = vec![prefix];
                        distinct_end = 0;
                    }
                    if !right_casts.is_empty() {
                        rf = rf.with_columns(right_casts);
                        rf_schema = self.get_frame_schema(&mut rf)?;
                    }

                    // Finish the current run before widening. For example, an integer
                    // in a decimal run must pass through decimal before becoming text.
                    let widens = schema
                        .iter_values()
                        .zip(rf_schema.iter_values())
                        .any(|(l, r)| l != r && !try_get_supertype(l, r).is_ok_and(|st| &st == l));
                    if widens && frames.len() > 1 {
                        frames = vec![finish(frames, distinct_end)?];
                        distinct_end = 0;
                    }
                    frames.push(rf);
                    if current != All {
                        distinct_end = frames.len();
                    }

                    let Some((next_quantifier, next)) = pending.pop() else {
                        break;
                    };
                    current = next_quantifier;
                    // Preserve the binary planner's error order.
                    rf = self.process_set_operand(next)?;
                    if widens {
                        let mut prefix = finish(frames, distinct_end)?;
                        schema = self.get_frame_schema(&mut prefix)?;
                        frames = vec![prefix];
                        distinct_end = 0;
                    }
                }
                finish(frames, distinct_end)
            },
            #[cfg(feature = "diagonal_concat")]
            SetQuantifier::AllByName | SetQuantifier::ByName | SetQuantifier::DistinctByName => {
                let mut frames = Vec::with_capacity(pending.len() + 2);
                frames.push(lf);
                frames.push(rf);
                for (_, operand) in pending.into_iter().rev() {
                    frames.push(self.process_set_operand(operand)?);
                }
                self.union_by_name(frames, opts, *quantifier != SetQuantifier::AllByName)
            },
            #[allow(unreachable_patterns)]
            _ => {
                polars_bail!(SQLInterface: "'UNION {}' is not currently supported", quantifier)
            },
        }?;

        self.process_order_by(lf, order_by, None, &OutputAliases::new())
    }

    /// Process UNNEST as a lateral operation when it contains column references
    /// (handles `CROSS JOIN UNNEST(col) AS name` by exploding the referenced col).
    ///
    /// The values take the place of the list for `*` and unqualified names; `left_relations`
    /// read their list under a hidden name.
    fn process_unnest_lateral(
        &mut self,
        mut lf: LazyFrame,
        left_relations: &[String],
        alias: &Option<TableAlias>,
        array_exprs: &[SQLExpr],
        with_offset: bool,
        with_ordinality: bool,
    ) -> PolarsResult<LazyFrame> {
        let alias = alias
            .as_ref()
            .ok_or_else(|| polars_err!(SQLSyntax: "UNNEST table must have an alias"))?;
        polars_ensure!(!with_offset, SQLInterface: "UNNEST tables do not support WITH OFFSET; use WITH ORDINALITY");

        let item_name = alias.name.value.as_str();
        let schema = self.get_frame_schema(&mut lf)?;
        // The columns of `lf` to explode, and the names of their values.
        let mut lists: Vec<PlSmallStr> = Vec::with_capacity(array_exprs.len() + 1);
        let mut names: Vec<PlSmallStr> = Vec::with_capacity(array_exprs.len() + 1);
        let mut new_columns = Vec::new();
        for (i, arr_expr) in array_exprs.iter().enumerate() {
            let (mut list, name) = match arr_expr {
                SQLExpr::Identifier(ident) => (PlSmallStr::from_str(&ident.value), &ident.value),
                SQLExpr::CompoundIdentifier(parts) => {
                    let exprs = resolve_compound_identifier(self, parts, Some(&schema))?;
                    match exprs.as_slice() {
                        [expr] if let Expr::Column(list) = strip_outer_alias(expr) => {
                            (list, &parts.last().unwrap().value)
                        },
                        _ => polars_bail!(
                            SQLInterface: "CROSS JOIN UNNEST of a struct field is not supported, found `{}`", arr_expr
                        ),
                    }
                },
                SQLExpr::Array(_) => polars_bail!(
                    SQLInterface: "CROSS JOIN UNNEST with both literal arrays and column references is not supported"
                ),
                other => polars_bail!(
                    SQLSyntax: "UNNEST expects column references or array literals, found `{}`", other
                ),
            };
            // alias: column name from "AS t(col)", or table alias
            let name = alias
                .columns
                .get(i)
                .map(|c| c.name.value.as_str())
                .or_else(|| (array_exprs.len() == 1).then_some(item_name))
                .filter(|name| !name.is_empty())
                .unwrap_or(name);
            // Each value needs its own column to explode.
            if lists.contains(&list) {
                let repeated = unique_column_name();
                new_columns.push(col(list).alias(repeated.clone()));
                list = repeated;
            }
            lists.push(list);
            names.push(PlSmallStr::from_str(name));
        }

        for list in &lists {
            let mut hidden = None;
            for relation in left_relations {
                let Some(mut relation_lf) = self.get_relation_frame(relation)? else {
                    continue;
                };
                for column in self.get_frame_schema(&mut relation_lf)?.iter_names() {
                    if self.resolve_name(relation, column) == list.as_str() {
                        let hidden = hidden.get_or_insert_with(hidden_from_column);
                        let aliases = self.joined_aliases.entry(relation.clone()).or_default();
                        aliases.insert(column.to_string(), hidden.clone());
                    }
                }
            }
            new_columns.extend(hidden.map(|hidden| col(list.clone()).alias(hidden)));
        }

        // As in a join, a name that another column has is suffixed.
        let mut aliases = PlHashMap::new();
        let mut stored: Vec<PlSmallStr> = names
            .iter()
            .map(|name| {
                if !schema.contains(name) || lists.contains(name) {
                    return name.clone();
                }
                let suffixed = format!("{name}{}", join_suffix(item_name));
                aliases.insert(name.to_string(), suffixed.clone());
                suffixed.into()
            })
            .collect();

        // WITH ORDINALITY: the 1-based position in the (first) list, as in Postgres.
        if with_ordinality {
            let n = array_exprs.len();
            polars_ensure!(
                alias.columns.len() <= n + 1,
                SQLSyntax: "UNNEST table alias takes at most {} column names with the WITH ORDINALITY column, found {}", n + 1, alias.columns.len()
            );
            let name = ordinality_name(alias, n);
            polars_ensure!(
                !schema.contains(&name) && !names.contains(&name),
                SQLInterface: "the WITH ORDINALITY column '{}' is a column already; give it another name in the alias", name
            );
            let first = col(lists[0].clone());
            let len = match schema.get(&lists[0]) {
                Some(DataType::Array(..)) => first.arr().len(),
                _ => first.list().len(),
            }
            .cast(DataType::Int64);
            new_columns.push(
                int_ranges(lit(1i64), len + lit(1i64), lit(1i64), DataType::Int64)
                    .alias(name.clone()),
            );
            lists.push(name.clone());
            names.push(name.clone());
            stored.push(name);
        }

        if !new_columns.is_empty() {
            lf = lf.with_columns(new_columns);
        }
        lf = lf.explode(
            Selector::ByName {
                names: lists.as_slice().into(),
                strict: true,
            },
            UNNEST_OPTIONS,
        );
        if lists != stored {
            lf = lf.rename(&lists, &stored, true);
        }

        self.joined_aliases.insert(item_name.to_string(), aliases);
        // `item.field` reads a struct column `item`, not the FROM item with the same name.
        if names.iter().any(|name| name == item_name) {
            self.from_item_frames.remove(item_name);
        } else {
            let columns = stored.iter().zip(names);
            let columns = columns.map(|(stored, name)| col(stored.clone()).alias(name));
            let item = lf.clone().select(columns.collect::<Vec<_>>());
            self.from_item_frames.insert(item_name.to_string(), item);
        }
        Ok(lf)
    }

    fn process_values<'a>(
        &mut self,
        values: impl Iterator<Item = &'a Vec<SQLExpr>>,
    ) -> PolarsResult<LazyFrame> {
        let rows: Vec<&Vec<SQLExpr>> = values.collect();
        let width = rows.first().map_or(0, |row| row.len());
        polars_ensure!(
            rows.iter().all(|row| row.len() == width),
            SQLSyntax: "VALUES rows must all have the same number of values"
        );
        let mut cells = rows
            .iter()
            .map(|row| row.iter().map(|expr| self.literal_value(expr)).collect())
            .collect::<PolarsResult<Vec<Vec<_>>>>()?;

        // A column of literals takes the supertype of its rows, not the first row's type.
        let literal_columns = (0..width)
            .map(|i| {
                let values: Option<Vec<AnyValue>> =
                    cells.iter_mut().map(|row| row[i].take()).collect();
                values
                    .map(|values| series_from_literals(format_pl_smallstr!("column_{i}"), &values))
                    .transpose()
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        if literal_columns.iter().all(Option::is_some) {
            let columns = literal_columns
                .into_iter()
                .flatten()
                .map(Column::from)
                .collect();
            return Ok(DataFrame::new_infer_height(columns)?.lazy());
        }

        // The other columns: each row is a SELECT without FROM, and the rows are combined
        // like UNION ALL. Their names are reserved, so that a cell cannot read another cell of
        // its row by its alias.
        let expression_columns: Vec<usize> = (0..width)
            .filter(|&i| literal_columns[i].is_none())
            .collect();
        let name = |i: usize| format!("__POLARS_VALUES_{i}");
        let mut frames = rows
            .iter()
            .map(|row| {
                let query = select_values(
                    expression_columns
                        .iter()
                        .map(|&i| (row[i].clone(), name(i))),
                )?;
                self.execute_isolated(|ctx| ctx.execute_query(&query))
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        let schemas = frames
            .iter_mut()
            .map(|lf| self.get_frame_schema(lf))
            .collect::<PolarsResult<Vec<_>>>()?;
        let columns = expression_columns.iter().map(|&i| {
            let name = PlSmallStr::from_string(name(i));
            schemas
                .iter()
                .map(|schema| Some((name.clone(), schema.get(&name)?.clone())))
                .collect()
        });
        let frames = align_frames(frames, columns, align_time_zones);
        let opts = UnionArgs {
            parallel: true,
            to_supertypes: true,
            maintain_order: true,
            ..Default::default()
        };
        let exprs: Vec<Expr> = literal_columns
            .into_iter()
            .enumerate()
            .map(|(i, column)| match column {
                Some(series) => lit(series),
                None => col(name(i)).alias(format_pl_smallstr!("column_{i}")),
            })
            .collect();
        Ok(concat(frames, opts)?.select(exprs))
    }

    /// The value of a literal VALUES cell; `None` for an expression.
    fn literal_value(&mut self, expr: &SQLExpr) -> PolarsResult<Option<AnyValue<'static>>> {
        if expr_contains_subquery(expr) {
            return Ok(None);
        }
        let Expr::Literal(value) = parse_sql_expr(expr, self, None)? else {
            return Ok(None);
        };
        let value = value
            .to_any_value()
            .ok_or_else(|| polars_err!(SQLInterface: "invalid literal value: {:?}", value))?;
        Ok(Some(value.into_static()))
    }

    // EXPLAIN SELECT * FROM DF
    fn execute_explain(&mut self, stmt: &Statement) -> PolarsResult<LazyFrame> {
        match stmt {
            Statement::Explain { statement, .. } => {
                // Any other statement would be run to get a plan: its table created,
                // dropped or changed.
                let query = match statement.as_ref() {
                    Statement::Query(query)
                        if !matches!(
                            query.body.as_ref(),
                            SetExpr::Insert(_)
                                | SetExpr::Update(_)
                                | SetExpr::Delete(_)
                                | SetExpr::Merge(_)
                        ) =>
                    {
                        query
                    },
                    _ => polars_bail!(
                        SQLInterface: "EXPLAIN supports queries only{}", secrets::found(statement),
                    ),
                };
                let lf = self.execute_query(query)?;
                // As `collect` runs it.
                let mut flags = lf.get_current_optimizations();
                if !flags.eager() {
                    flags |= OptFlags::STREAMING;
                }
                let plan = lf.with_optimizations(flags).describe_optimized_plan()?;
                let plan = plan
                    .split('\n')
                    .collect::<Series>()
                    .with_name(PlSmallStr::from_static("Logical Plan"))
                    .into_column();
                let df = DataFrame::new_infer_height(vec![plan])?;
                Ok(df.lazy())
            },
            _ => polars_bail!(SQLInterface: "unexpected statement type; expected EXPLAIN"),
        }
    }

    // SHOW TABLES [LIKE|ILIKE '<pattern>']: the registered tables and views.
    fn execute_show_tables(&mut self, stmt: &Statement) -> PolarsResult<LazyFrame> {
        let ShowParts { parent, pattern } = show_tables_parts(stmt)?;
        if let Some(parent) = parent {
            if let Some((name, namespace)) = self.catalog_schema_target(parent)? {
                polars_bail!(
                    SQLInterface: "SHOW TABLES of catalog schema '{}' ('{}') must be performed on the catalog (see `SQLContext::catalog_statement`)",
                    name, display_name(&namespace.full_name())
                );
            }
            polars_ensure!(
                !self.catalogs.is_empty(),
                SQLInterface: "`SHOW TABLES IN <schema>` is supported only for attached catalogs; `SHOW TABLES` lists the registered tables"
            );
            return Err(no_catalog_error(parent));
        }
        let tables = Column::new("name".into(), self.get_tables());
        let lf = DataFrame::new_infer_height(vec![tables])?.lazy();
        Ok(match pattern {
            None => lf,
            Some(pattern) => lf.filter(col("name").str().contains(lit(pattern.regex()), true)),
        })
    }

    // SHOW SCHEMAS, which only a catalog has.
    fn execute_show_schemas(&mut self, stmt: &Statement) -> PolarsResult<LazyFrame> {
        show_schemas_parts(stmt)?;
        polars_ensure!(
            !self.catalogs.is_empty(),
            SQLInterface: "`SHOW SCHEMAS` is supported only for attached catalogs"
        );
        polars_bail!(
            SQLInterface: "SHOW SCHEMAS of attached catalogs must be performed on the catalogs (see `SQLContext::catalog_statement`)"
        )
    }

    // SHOW FUNCTIONS [LIKE '<pattern>']: the function names, matched ignoring case.
    fn execute_show_functions(
        &mut self,
        filter: Option<&sqlparser::ast::ShowStatementFilter>,
    ) -> PolarsResult<LazyFrame> {
        let mut names = crate::keywords::all_functions();
        names.sort_unstable();
        names.dedup();
        let df = DataFrame::new_infer_height(vec![Column::new("name".into(), names)])?;
        let pattern = match filter {
            None => return Ok(df.lazy()),
            Some(
                sqlparser::ast::ShowStatementFilter::Like(pattern)
                | sqlparser::ast::ShowStatementFilter::ILike(pattern)
                | sqlparser::ast::ShowStatementFilter::NoKeyword(pattern),
            ) => pattern.as_str(),
            Some(sqlparser::ast::ShowStatementFilter::Where(_)) => {
                polars_bail!(SQLInterface: "SHOW FUNCTIONS takes LIKE '<pattern>', not WHERE")
            },
        };
        // a backslash escapes the next character, as in Postgres
        let mut regex = String::from("(?is)^");
        let mut chars = pattern.chars();
        while let Some(c) = chars.next() {
            match c {
                '%' => regex.push_str(".*"),
                '_' => regex.push('.'),
                '\\' => {
                    if let Some(c) = chars.next() {
                        regex.push_str(&regex::escape(&c.to_string()));
                    }
                },
                c => regex.push_str(&regex::escape(&c.to_string())),
            }
        }
        regex.push('$');
        Ok(df
            .lazy()
            .filter(col("name").str().contains(lit(regex), true)))
    }

    // DROP TABLE <tbl>
    fn describe_drop_table(&mut self, stmt: &Statement) -> PolarsResult<ContextChange> {
        // `catalog_statement_impl` took a DROP of catalog tables.
        let (names, if_exists, _) = drop_table_parts(stmt)?;
        names_to_drop(
            &self.table_map.read().unwrap().frames,
            names,
            if_exists,
            "table",
        )?;
        Ok(ContextChange::responding(
            ContextEdit::RemoveTables {
                names: names.to_vec(),
                if_exists,
            },
            DataFrame::empty().lazy(),
        ))
    }

    // DROP VIEW <view>
    fn describe_drop_view(&mut self, stmt: &Statement) -> PolarsResult<ContextChange> {
        let (names, if_exists, purge) = drop_table_parts(stmt)?;
        polars_ensure!(!purge, SQLInterface: "`DROP VIEW ... PURGE` is not supported");
        names_to_drop(&self.views.read().unwrap(), names, if_exists, "view")?;
        Ok(ContextChange::responding(
            ContextEdit::RemoveViews {
                names: names.to_vec(),
                if_exists,
            },
            DataFrame::empty().lazy(),
        ))
    }

    // CREATE [OR REPLACE] [TEMPORARY] VIEW [IF NOT EXISTS] <name> [(<columns>)] AS <query>
    fn describe_create_view(&mut self, create_view: &CreateView) -> PolarsResult<ContextChange> {
        // Destructure exhaustively so new sqlparser fields surface as compile errors.
        let CreateView {
            or_replace,
            name,
            name_before_not_exists: _,
            columns,
            query,
            if_not_exists,
            temporary: _,

            // Unsupported modifiers
            or_alter,
            materialized,
            secure,
            options,
            cluster_by,
            comment,
            with_no_schema_binding,
            copy_grants,
            to,
            params,
        } = create_view;
        polars_ensure!(!materialized, SQLInterface: "`CREATE MATERIALIZED VIEW` is not supported; use `CREATE TABLE ... AS`");
        let unsupported = *or_alter
            || *secure
            || !matches!(options, CreateTableOptions::None)
            || !cluster_by.is_empty()
            || comment.is_some()
            || *with_no_schema_binding
            || *copy_grants
            || to.is_some()
            || params.is_some()
            || columns
                .iter()
                .any(|col| col.data_type.is_some() || col.options.is_some());
        polars_ensure!(
            !unsupported,
            SQLInterface: "CREATE VIEW supports only `CREATE [OR REPLACE] [TEMPORARY] VIEW [IF NOT EXISTS] <name> [(<column names>)] AS <query>`"
        );
        if let Some(catalog) =
            name_parts(name).and_then(|parts| self.catalogs.named_catalog(&parts))
        {
            polars_bail!(SQLInterface: "views cannot be created in catalog '{}'", catalog);
        }
        let view_name = object_name_to_string(name);
        let response = |name: &str| -> PolarsResult<LazyFrame> {
            Ok(df! { "Response" => [format!("CREATE VIEW {name}")] }?.lazy())
        };
        if let Some(table) = self.table_map.read().unwrap().key(&view_name)? {
            if *if_not_exists {
                return Ok(ContextChange::responding(
                    ContextEdit::Nothing,
                    response(table)?,
                ));
            }
            polars_bail!(SQLInterface: "'{}' is a table, not a view", table);
        }
        let existing = self.find_view(&view_name)?.map(|(key, _)| key);
        if let Some(existing) = &existing {
            if *if_not_exists {
                return Ok(ContextChange::responding(
                    ContextEdit::Nothing,
                    response(existing)?,
                ));
            }
            polars_ensure!(
                *or_replace,
                SQLInterface: "view '{}' already exists; use `CREATE OR REPLACE VIEW`, or `IF NOT EXISTS`",
                existing
            );
        }
        polars_ensure!(
            self.catalog_tables.is_empty(),
            SQLInterface: "a view cannot read catalog tables"
        );
        // A view matching ignoring case is replaced under its existing name.
        let key = existing.unwrap_or(view_name);
        let view = View {
            query: (**query).clone(),
            alias: TableAlias {
                explicit: false,
                name: Ident::new(key.clone()),
                columns: columns
                    .iter()
                    .map(|col| TableAliasColumnDef {
                        name: col.name.clone(),
                        data_type: None,
                    })
                    .collect(),
                at: None,
            },
        };
        // Plan the query once, so that a view that cannot be read is not created.
        let mut lf = self.plan_view(&key, &view)?;
        self.get_frame_schema(&mut lf)?;
        let response = response(&key)?;
        Ok(ContextChange::responding(
            ContextEdit::SetView {
                key,
                view: Arc::new(view),
                or_replace: *or_replace,
                if_not_exists: *if_not_exists,
            },
            response,
        ))
    }

    /// `COPY (<query>) TO '<file>'`: the plan that writes the file once it is collected.
    fn execute_copy(&mut self, stmt: &Statement) -> PolarsResult<LazyFrame> {
        let Statement::Copy {
            source,
            to,
            target,
            options,
            legacy_options,
            ..
        } = stmt
        else {
            unreachable!()
        };
        let path = match target {
            CopyTarget::Program { .. } => {
                polars_bail!(SQLInterface: "COPY with PROGRAM is not supported")
            },
            _ if !*to => unreachable!("COPY ... FROM is a context change"),
            CopyTarget::File { filename } => filename,
            _ => polars_bail!(
                SQLInterface: "COPY TO STDOUT is not supported; use COPY ... TO '<file>'"
            ),
        };
        // `COPY <table> TO` is a query by now, see `copy_table_as_query`
        let CopySource::Query(query) = source else {
            polars_bail!(SQLInterface: "COPY of a table is not supported in this statement");
        };
        if !self.allow_file_writes {
            match &self.file_writes_disabled_by {
                Some(origin) => {
                    polars_bail!(SQLInterface: "writing files is disabled by {}", origin)
                },
                None => polars_bail!(SQLInterface: "writing files is disabled in this SQLContext"),
            }
        }
        let format = copy::write_format(Some(path), options, legacy_options)?;
        let path = expand_home_dir(PlRefPath::new(path))?;
        let cloud_options =
            path_cloud_options(&self.default_credential_provider, &path)?.map(Arc::new);
        let target = SinkTarget::Path(path);
        self.execute_query(query)?.sink(
            SinkDestination::File { target },
            format,
            UnifiedSinkArgs {
                cloud_options,
                ..Default::default()
            },
        )
    }

    // DESCRIBE <table>, DESCRIBE '<path>'
    fn execute_describe(&mut self, name: &ObjectName) -> PolarsResult<LazyFrame> {
        let (_, lf) = match self.read_quoted_path(name)? {
            Some(from_item) => from_item,
            None => self.get_named_table(name)?,
        };
        self.describe_columns(lf)
    }

    // DESCRIBE <query>
    fn execute_describe_query(&mut self, statement: &Statement) -> PolarsResult<LazyFrame> {
        // Any other statement would be run to get its columns.
        let query = match statement {
            Statement::Query(query)
                if !matches!(
                    query.body.as_ref(),
                    SetExpr::Insert(_)
                        | SetExpr::Update(_)
                        | SetExpr::Delete(_)
                        | SetExpr::Merge(_)
                ) =>
            {
                query
            },
            _ => polars_bail!(
                SQLInterface: "DESCRIBE supports tables and queries only{}", secrets::found(statement),
            ),
        };
        let lf = self.execute_query(query)?;
        self.describe_columns(lf)
    }

    /// The columns of `lf`, one per row, with their SQL type names.
    fn describe_columns(&mut self, mut lf: LazyFrame) -> PolarsResult<LazyFrame> {
        let schema = self.get_frame_schema(&mut lf)?;
        let column_names = Column::new(
            PlSmallStr::from_static("column_name"),
            schema
                .iter_names()
                .map(|name| name.as_str())
                .collect::<Vec<_>>(),
        );
        let column_types = Column::new(
            PlSmallStr::from_static("column_type"),
            schema.iter_values().map(sql_type_name).collect::<Vec<_>>(),
        );
        Ok(DataFrame::new_infer_height(vec![column_names, column_types])?.lazy())
    }

    /// The catalog table a `DROP TABLE` targets, with its name as written. A registered table
    /// of that name comes first, as in a read.
    fn catalog_drop_target(
        &self,
        names: &[ObjectName],
        purge: bool,
    ) -> PolarsResult<Option<(String, CatalogTable)>> {
        let mut target = None;
        for name in names {
            // Only names that resolve are checked against registered tables, so other names
            // keep their errors in order.
            let Some(table) = name_parts(name).and_then(|parts| self.catalogs.resolve(&parts))
            else {
                continue;
            };
            let tbl = object_name_to_string(name);
            if self.registered_table_key(&tbl)?.is_some() {
                continue;
            }
            check_is_no_local_read(name)?;
            refuse_at_name(name)?;
            polars_ensure!(
                names.len() == 1,
                SQLInterface: "DROP TABLE of catalog table '{}' ('{}') takes one table name",
                tbl, display_name(&table.full_name())
            );
            target = Some((tbl, table));
        }
        polars_ensure!(
            !purge || target.is_some(),
            SQLInterface: "`DROP ... PURGE` only applies to catalog tables"
        );
        Ok(target)
    }

    /// The catalog namespace a `CREATE SCHEMA` or `DROP SCHEMA` of `name` targets, with the name
    /// as written; `None` if no catalog applies.
    fn catalog_schema_target(
        &self,
        name: &ObjectName,
    ) -> PolarsResult<Option<(String, CatalogNamespace)>> {
        if self.catalogs.is_empty() {
            return Ok(None);
        }
        let schema = object_name_to_string(name);
        let Some(parts) = name_parts(name) else {
            polars_bail!(SQLInterface: "invalid schema name '{}'", schema)
        };
        polars_ensure!(
            parts.iter().all(|part| !part.is_empty()),
            SQLInterface: "schema name '{}' has an empty part", schema
        );
        if let [one] = parts.as_slice()
            && let Some(catalog) = self.catalogs.catalog_name(one)
        {
            polars_bail!(
                SQLInterface: "'{}' is an attached catalog; write '{}.<schema>', or '<catalog>.{}' for a schema of that name",
                one, catalog, one
            );
        }
        Ok(self
            .catalogs
            .resolve_namespace(&parts)
            .map(|namespace| (schema, namespace)))
    }

    /// The error for a `CREATE SCHEMA` or `DROP SCHEMA` of `name`. A catalog performs it, and
    /// the context has no schemas of its own.
    fn schema_ddl_error(&self, statement: &str, name: &ObjectName) -> PolarsError {
        match self.catalog_schema_target(name) {
            Err(e) => e,
            Ok(Some((name, namespace))) => polars_err!(
                SQLInterface: "{} of catalog schema '{}' ('{}') must be performed on the catalog (see `SQLContext::catalog_statement`)",
                statement, name, display_name(&namespace.full_name())
            ),
            Ok(None) if self.catalogs.is_empty() => polars_err!(
                SQLInterface: "`{}` is supported only for attached catalogs", statement
            ),
            Ok(None) => no_catalog_error(name),
        }
    }

    /// The catalog table an `ALTER TABLE` or `INSERT` of `name` changes, with its name as written.
    /// A registered table of that name comes first, as in a read, and has neither.
    fn catalog_change_target(
        &self,
        name: &ObjectName,
    ) -> PolarsResult<Option<(String, CatalogTable)>> {
        let tbl = object_name_to_string(name);
        if self.registered_table_key(&tbl)?.is_some() {
            return Ok(None);
        }
        polars_ensure!(
            !name_parts(name).is_some_and(|parts| parts.iter().any(|part| is_version_part(part))),
            SQLInterface: "invalid table name {}", name
        );
        let Some(table) = name_parts(name).and_then(|parts| self.catalogs.resolve(&parts)) else {
            return Ok(None);
        };
        check_is_no_local_read(name)?;
        refuse_at_name(name)?;
        Ok(Some((tbl, table)))
    }

    /// Refuse a change of a catalog table whose dotted name a registered table has, as a read
    /// does. With a time travel clause, the name is the catalog table's alone.
    fn check_unambiguous(&self, statement: &CatalogStatement) -> PolarsResult<()> {
        let (CatalogStatement::DropTable { name, table, .. }
        | CatalogStatement::AlterTable { name, table, .. }
        | CatalogStatement::Insert { name, table, .. }
        | CatalogStatement::Delete { name, table, .. }
        | CatalogStatement::Update { name, table, .. }
        | CatalogStatement::Merge { name, table, .. }
        | CatalogStatement::Truncate { name, table, .. }) = statement
        else {
            return Ok(());
        };
        let full_name = table.full_name();
        if table.branch.is_none() && self.registered_table_key(&full_name.join("."))?.is_some() {
            return Err(ambiguous_name_error(name, &full_name));
        }
        Ok(())
    }

    /// The catalog statement of an `ALTER TABLE`, if its name resolves to a catalog table.
    fn catalog_alter_table(&self, alter: &AlterTable) -> PolarsResult<Option<CatalogStatement>> {
        let Some((name, table)) = self.catalog_change_target(&alter.name)? else {
            return Ok(None);
        };
        polars_ensure!(!alter.only, SQLInterface: "`ALTER TABLE ONLY` is not supported");
        polars_ensure!(
            alter.location.is_none() && alter.on_cluster.is_none() && alter.table_type.is_none(),
            SQLInterface: "unsupported ALTER TABLE statement: `{}`", alter
        );
        let [op] = alter.operations.as_slice() else {
            polars_bail!(SQLInterface: "`ALTER TABLE` takes one operation per statement")
        };
        Ok(Some(CatalogStatement::AlterTable {
            name,
            table,
            if_exists: alter.if_exists,
            operation: alter_table_operation(op)?,
        }))
    }

    /// The catalog statement of an `ALTER TABLE` of [`iceberg_alter`] (layout, tags and
    /// branches); only a catalog table has them.
    fn catalog_iceberg_alter(&self, alter: &IcebergAlter) -> PolarsResult<CatalogStatement> {
        let Some((name, table)) = self.catalog_change_target(&alter.name)? else {
            return Err(self.catalog_tables_only("ALTER TABLE", &alter.name));
        };
        let operation = match alter.operation.clone() {
            IcebergAlterOp::Partitioning(mut fields) => {
                for field in &mut fields {
                    self.macros.expand(field)?;
                }
                CatalogAlter::SetPartitioning {
                    fields: set_partitioning(&fields)?,
                }
            },
            IcebergAlterOp::SortOrder(mut fields) => {
                for field in &mut fields {
                    self.macros.expand(field)?;
                }
                CatalogAlter::SetSortOrder {
                    fields: set_sort_order(&fields)?,
                }
            },
            IcebergAlterOp::Ref(operation) => operation,
        };
        Ok(CatalogStatement::AlterTable {
            name,
            table,
            if_exists: alter.if_exists,
            operation,
        })
    }

    /// The change of an `ATTACH` or `DETACH`, which returns one row naming it.
    fn describe_attach_statement(
        &self,
        stmt: AttachStatement,
        params: &QueryParams,
    ) -> PolarsResult<ContextChange> {
        check_no_params(params)?;
        polars_ensure!(
            !self.single_statement,
            SQLInterface: "`{}` has no effect here, as the context runs one statement; use it with `SQLContext.execute`",
            stmt.keyword()
        );
        let keyword = stmt.keyword();
        let (name, edit) = match stmt {
            AttachStatement::Attach(attach) => {
                polars_ensure!(
                    self.allow_file_reads,
                    SQLInterface: "`ATTACH` gives access to files, which this context does not allow"
                );
                attach.check()?;
                // Reads neither the variables of the catalog nor a file for a name that is taken.
                let edit = match attach.if_not_exists
                    && self.catalogs.catalog_name(&attach.name).is_some()
                {
                    true => ContextEdit::Nothing,
                    false => ContextEdit::Attach {
                        name: attach.name.clone(),
                        owner: attached_owner(&attach, &self.default_credential_provider)?,
                        or_replace: attach.or_replace,
                        if_not_exists: attach.if_not_exists,
                    },
                };
                (attach.name, edit)
            },
            AttachStatement::Detach { name, if_exists } => {
                (name.clone(), ContextEdit::Detach { name, if_exists })
            },
        };
        let response = df! { "Response" => [format!("{keyword} {}", sql_name([name.as_str()]))] }?;
        Ok(ContextChange::responding(edit, response.lazy()))
    }

    fn describe_macro_statement(
        &mut self,
        mut stmt: MacroStatement,
        params: &QueryParams,
    ) -> PolarsResult<ContextChange> {
        refuse_write_versions(&mut stmt)?;
        let (edit, response) = match stmt {
            MacroStatement::Create {
                or_replace,
                name,
                table,
                overloads,
            } => {
                let key = name.value.to_lowercase();
                let exists = !is_callable_name(&name, table)
                    || if table {
                        PolarsTableFunctions::keywords().contains(&key.as_str())
                    } else {
                        is_builtin_function(&name, self)
                    };
                polars_ensure!(
                    !exists,
                    SQLInterface: "cannot create macro '{}': a function with that name exists", name.value
                );
                check_macro(&name, &overloads)?;
                check_no_params(params)?;
                self.macros.check_create(&name, table, or_replace)?;
                let response = format!("CREATE MACRO {}", name.value);
                let edit = ContextEdit::SetMacro {
                    name,
                    table,
                    or_replace,
                    overloads,
                };
                (edit, response)
            },
            MacroStatement::Drop {
                table,
                if_exists,
                name,
            } => {
                check_no_params(params)?;
                let response = format!("DROP MACRO {}", name.value);
                self.macros.check_drop(&name, table, if_exists)?;
                let edit = ContextEdit::RemoveMacro {
                    name,
                    table,
                    if_exists,
                };
                (edit, response)
            },
        };
        Ok(ContextChange::responding(
            edit,
            df! { "Response" => [response] }?.lazy(),
        ))
    }

    /// The error of executing an `ALTER TABLE` of `name`, which only a catalog performs.
    fn alter_table_error(&self, name: &ObjectName) -> PolarsError {
        match self.catalog_change_target(name) {
            Ok(Some((name, table))) => polars_err!(
                SQLInterface: "ALTER TABLE of catalog table '{}' ('{}') must be performed on the catalog (see `SQLContext::catalog_statement`)",
                name, display_name(&table.full_name())
            ),
            Ok(None) => self.catalog_tables_only("ALTER TABLE", name),
            Err(err) => err,
        }
    }

    /// The error of `statement` on `name`, which is not a catalog table.
    fn catalog_tables_only(&self, statement: &str, name: &ObjectName) -> PolarsError {
        let tbl = object_name_to_string(name);
        let parts = name_parts(name);
        // a registered table hides the catalog table of that name
        let hint = match parts
            .as_deref()
            .and_then(|parts| self.catalogs.resolve(parts))
        {
            Some(table) => format!(
                "; '{}' is a registered table, write '{}' for the catalog table",
                tbl,
                display_name(&table.full_name())
            ),
            None => parts
                .and_then(|parts| self.catalogs.unresolved_hint(&parts))
                .unwrap_or_default(),
        };
        polars_err!(SQLInterface: "`{}` is supported only for catalog tables{}", statement, hint)
    }

    /// The catalog statement of an `INSERT`, if its table resolves to a catalog table; `outer` is a
    /// query around it (`WITH ... INSERT ...`).
    fn catalog_insert(
        &self,
        insert: &Insert,
        outer: Option<&Query>,
    ) -> PolarsResult<Option<CatalogStatement>> {
        let TableObject::TableName(name) = &insert.table else {
            polars_bail!(SQLInterface: "`INSERT` into a table function is not supported")
        };
        let Some((tbl, table)) = self.catalog_change_target(name)? else {
            return Ok(None);
        };
        let Some(source) = insert_source(insert, outer)? else {
            polars_bail!(SQLInterface: "`INSERT ... DEFAULT VALUES` is not supported")
        };
        let partition = partition_entries(insert)?;
        if !partition.is_empty() {
            polars_ensure!(
                insert.columns.is_empty(),
                SQLInterface: "a column list with `PARTITION (...)` is not supported; leave it out and give the other columns in table order"
            );
            let valueless = partition.iter().find(|entry| entry.value.is_none());
            if let (Some(entry), PartitionOverwrite::Static) = (valueless, self.partition_overwrite)
            {
                polars_bail!(
                    SQLInterface: "`PARTITION ({})` without a value needs `SET partition_overwrite = 'dynamic'`; static mode takes a value for each entry", entry.column
                );
            }
        }
        Ok(Some(CatalogStatement::Insert {
            name: tbl,
            table,
            columns: insert_columns(insert)?,
            query: catalog_query_sql(&source)?,
            overwrite: insert.overwrite.then_some(self.partition_overwrite),
            partition,
        }))
    }

    // INSERT INTO | OVERWRITE <tbl> [(<column>, ...)] <query>; `outer` is a query around it
    // (`WITH ... INSERT ...`). A catalog table is written by `SQLContext::catalog_statement`.
    fn describe_insert(
        &mut self,
        insert: &Insert,
        outer: Option<&Query>,
    ) -> PolarsResult<ContextChange> {
        let statement = if insert.overwrite {
            "INSERT OVERWRITE"
        } else {
            "INSERT"
        };
        let TableObject::TableName(name) = &insert.table else {
            polars_bail!(SQLInterface: "`INSERT` into a table function is not supported")
        };
        let target = self.registered_target(name, statement)?;
        let Some(query) = insert_source(insert, outer)? else {
            polars_bail!(SQLInterface: "`INSERT ... DEFAULT VALUES` is not supported")
        };
        polars_ensure!(
            insert.partitioned.is_none(),
            SQLInterface: "`{} ... PARTITION (...)` is supported only for catalog tables", statement
        );
        // A VALUES list reads no table, so its rows are computed when the change is applied.
        let reads_no_table = match query.body.as_ref() {
            SetExpr::Values(values) => !values
                .rows
                .iter()
                .any(|row| row.iter().any(expr_contains_subquery)),
            _ => false,
        };
        let columns = insert_columns(insert)?;
        // A query that reads the table itself, also through a view, is computed then too, as in
        // Postgres: its rows join the table as data, so that the table's plan never holds itself,
        // which would double it with each such INSERT. Its reads of the table share one plan,
        // computed once. The query is planned with the table in a cache, which tells.
        let (rows, reads_target) = match reads_no_table {
            true => (self.execute_query(&query)?, false),
            false => self.plan_sharing_target(&target.key, |ctx| ctx.execute_query(&query))?,
        };
        let added = Added {
            statement,
            from: "the query",
            now: reads_no_table || reads_target,
            overwrite: insert.overwrite,
        };
        self.describe_add_rows(target, rows, &columns, added)
    }

    /// The registered table that `statement` changes, by its name as written; a catalog table
    /// is changed by `SQLContext::catalog_statement`.
    fn registered_target(
        &self,
        name: &ObjectName,
        statement: &str,
    ) -> PolarsResult<RegisteredTarget> {
        if let Some((tbl, table)) = self.catalog_change_target(name)? {
            polars_bail!(
                SQLInterface: "{} of catalog table '{}' ('{}') must be performed on the catalog (see `SQLContext::catalog_statement`)",
                statement, tbl, display_name(&table.full_name())
            );
        }
        let tbl = object_name_to_string(name);
        let registered = self.registered_revision(&tbl)?;
        let (_, table) = self.get_named_table(name)?;
        let (key, revision) = registered.ok_or_else(|| not_registered(statement, &tbl))?;
        Ok(RegisteredTarget {
            tbl,
            key,
            revision,
            table,
        })
    }

    /// The key and revision of registered table `tbl` (ignoring case), if it is one.
    fn registered_revision(&self, tbl: &str) -> PolarsResult<Option<(String, u64)>> {
        let table_map = self.table_map.read().unwrap();
        Ok(table_map
            .key(tbl)?
            .map(|key| (key.clone(), table_map.revision(key).unwrap())))
    }

    /// The change that adds `rows` to registered table `target`: they go by position into
    /// `columns` (every column if empty), converted to the column types. Later statements see
    /// them, as after DELETE.
    fn describe_add_rows(
        &mut self,
        target: RegisteredTarget,
        mut rows: LazyFrame,
        columns: &[String],
        added: Added<'_>,
    ) -> PolarsResult<ContextChange> {
        let RegisteredTarget {
            tbl,
            key,
            revision,
            table,
        } = target;
        // From a copy: the schema turns the plan of a copy into IR, and `add_rows` needs to see an
        // in-memory table as one.
        let target = self.get_frame_schema(&mut table.clone())?;
        let source = self.get_frame_schema(&mut rows)?;
        let rows = rows_to_insert(rows, &source, &target, columns, &tbl, &added)?;
        Ok(ContextChange::table(TableEdit::AddRows(AddRows {
            statement: added.statement,
            key,
            table: Box::new(table),
            revision,
            rows: Box::new(rows),
            compute: added.now,
            overwrite: added.overwrite,
        })))
    }

    /// Add `rows` to registered table `key`, whose frame is `table` at `revision`, or replace
    /// its rows with them. Returns the table.
    ///
    /// With `compute`, the rows are computed first, and fail here when a value doesn't fit. A
    /// table held in memory then takes them in memory, so that its plan doesn't grow with each
    /// statement. The table must still be at `revision` once the rows are computed.
    fn add_rows(&mut self, edit: AddRows) -> PolarsResult<LazyFrame> {
        let AddRows {
            statement,
            key,
            table,
            revision,
            rows,
            compute,
            overwrite,
        } = edit;
        let (table, mut rows) = (*table, *rows);
        let held = match &table.logical_plan {
            DslPlan::DataFrameScan { df, .. } => Some(df.clone()),
            _ => None,
        };
        let mut computed = None;
        if compute {
            let df = rows.collect()?;
            rows = df.clone().lazy();
            computed = Some(df);
        }
        let table = match (overwrite, held, computed) {
            (true, ..) => rows,
            (false, Some(held), Some(new)) => held.vstack(&new)?.lazy(),
            (false, ..) => concat([table, rows], UnionArgs::default())?,
        };
        let mut table_map = self.table_map.write().unwrap();
        check_revision(&table_map, &key, revision, statement)?;
        table_map.insert(key, table.clone());
        Ok(table)
    }

    /// The table, columns and file of a `COPY ... FROM`, or the error if the context can't
    /// perform it.
    fn copy_from_target<'a>(
        &self,
        source: &'a CopySource,
        target: &'a CopyTarget,
    ) -> PolarsResult<(&'a ObjectName, &'a [Ident], &'a String)> {
        let CopySource::Table {
            table_name,
            columns,
        } = source
        else {
            polars_bail!(SQLInterface: "COPY FROM takes a table, as in COPY <table> FROM '<file>'")
        };
        let path = match target {
            CopyTarget::File { filename } => filename,
            CopyTarget::Stdin => polars_bail!(
                SQLInterface: "COPY FROM STDIN is not supported; give a file, as in COPY <table> FROM '<file>'"
            ),
            _ => {
                polars_bail!(SQLInterface: "COPY FROM takes a file, as in COPY <table> FROM '<file>'")
            },
        };
        polars_ensure!(
            self.allow_file_reads,
            SQLInterface: "reading files is disabled in this SQLContext"
        );
        if let Some((tbl, table)) = self.catalog_change_target(table_name)? {
            polars_bail!(
                SQLInterface: "COPY FROM into catalog table '{}' ('{}') is not supported; use INSERT INTO {} SELECT * FROM '<file>'",
                tbl, display_name(&table.full_name()), tbl
            );
        }
        Ok((table_name, columns, path))
    }

    // COPY <tbl> [(<column>, ...)] FROM '<file>' [(<option>, ...)]: the rows of the file are
    // read when the change is applied, as Postgres does, and added as by INSERT.
    fn describe_copy_from(
        &mut self,
        source: &CopySource,
        target: &CopyTarget,
        options: &[CopyOption],
        legacy_options: &[CopyLegacyOption],
    ) -> PolarsResult<ContextChange> {
        let (table_name, columns, path) = self.copy_from_target(source, target)?;
        let mut registered = self.registered_target(table_name, "COPY FROM")?;
        let tbl = registered.tbl.clone();
        // One file, as in Postgres: a directory would be read as all of its files.
        let local = expand_home_dir(PlRefPath::new(path))?;
        polars_ensure!(
            local.has_scheme() || !std::path::Path::new(local.as_str()).is_dir(),
            SQLInterface: "COPY FROM reads one file; '{}' is a directory", path
        );
        let columns: Vec<String> = columns.iter().map(|c| c.value.clone()).collect();
        // The types of the columns that the file fills, in order: a CSV field is read as the
        // type of its column.
        let target = self.get_frame_schema(&mut registered.table)?;
        let schema: Schema = listed_columns(&target, &columns, &tbl, "COPY FROM")?
            .into_iter()
            .map(|name| {
                let dtype = target.get(&name).unwrap().clone();
                (name, dtype)
            })
            .collect();
        // Another format keeps the columns of the file, by position.
        let rows = match copy::read_rows(
            path,
            &schema,
            options,
            legacy_options,
            &self.default_credential_provider,
        )? {
            (_, Some(rows)) => rows,
            (format, None) => PolarsTableFunctions::read_as(format, path, self)?,
        };
        let added = Added {
            statement: "COPY FROM",
            from: "the file",
            now: true,
            overwrite: false,
        };
        self.describe_add_rows(registered, rows, &columns, added)
    }

    /// The frame that `plan` gives, planned with the plan of registered table `key` in a cache,
    /// for a statement that changes the table and may also read it; and whether the frame
    /// reads the table, through the cache. All its reads share one plan, computed once.
    ///
    /// Its views and subqueries read the cache too.
    fn plan_sharing_target(
        &mut self,
        key: &str,
        plan: impl FnOnce(&mut Self) -> PolarsResult<LazyFrame>,
    ) -> PolarsResult<(LazyFrame, bool)> {
        let mut tables = self.table_map.read().unwrap().clone();
        let Some(original) = tables.get(key) else {
            return Ok((plan(self)?, false));
        };
        let cached = match original.logical_plan {
            DslPlan::Cache { .. } => original.clone(),
            _ => original.clone().cache(),
        };
        let DslPlan::Cache { id, .. } = cached.logical_plan else {
            unreachable!()
        };
        tables.cached = Some((key.to_owned(), cached));
        let lf = self.with_tables(tables, plan)?;
        let reads_target = lf
            .logical_plan
            .into_iter()
            .any(|p| matches!(p, DslPlan::Cache { id: cache, .. } if *cache == id));
        Ok((lf, reads_target))
    }

    /// What `f` gives with `tables` in place of the tables of the context. The tables of the
    /// context, which other handles share, are left as they are, and are back in place after
    /// `f`, also if it panics.
    fn with_tables<T>(&mut self, tables: Tables, f: impl FnOnce(&mut Self) -> T) -> T {
        struct Restore<'a> {
            ctx: &'a mut SQLContext,
            shared: Option<Arc<RwLock<Tables>>>,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.ctx.table_map = self.shared.take().unwrap();
            }
        }
        let shared = std::mem::replace(&mut self.table_map, Arc::new(RwLock::new(tables)));
        let restore = Restore {
            ctx: self,
            shared: Some(shared),
        };
        f(&mut *restore.ctx)
    }

    // DELETE FROM <tbl> [WHERE ...]
    fn describe_delete_from_table(&mut self, stmt: &Statement) -> PolarsResult<ContextChange> {
        let Statement::Delete(delete) = stmt else {
            polars_bail!(SQLInterface: "unexpected statement type; expected DELETE")
        };
        let (from, selection) = delete_parts(delete)?;
        let TableFactor::Table { name, .. } = &from.relation else {
            polars_bail!(SQLInterface: "DELETE requires a registered table")
        };
        let tbl = object_name_to_string(name);
        let registered = self.registered_revision(&tbl)?;
        let lf = self.delete_target(from, "DELETE")?;
        let (key, revision) = registered.ok_or_else(|| not_registered("DELETE", &tbl))?;
        // A condition whose subquery reads the table itself, also through a view, is computed when
        // the change is applied, as in Postgres (see `describe_insert`). The subquery is planned
        // with the table in a cache, which tells; the rows it filters are `lf`, taken before.
        let (remaining, reads_target) = match selection.is_some_and(expr_contains_subquery) {
            true => self.plan_sharing_target(&key, |ctx| ctx.delete_remaining(lf, selection))?,
            false => (self.delete_remaining(lf, selection)?, false),
        };
        // The change replaces the table: later statements see the remaining rows, as after
        // TRUNCATE.
        Ok(ContextChange::table(TableEdit::Set {
            key,
            plan: Box::new(remaining),
            compute: reads_target,
            target: Target::Existing {
                statement: "DELETE",
                revision,
            },
        }))
    }

    /// The rows of `lf`, the table that a `DELETE` changes, that its condition leaves.
    fn delete_remaining(
        &mut self,
        lf: LazyFrame,
        selection: Option<&SQLExpr>,
    ) -> PolarsResult<LazyFrame> {
        Ok(match selection {
            // no WHERE clause; equivalent to TRUNCATE (drop all rows)
            None => lf.clear(),
            // apply constraint as inverted filter (drops rows matching the selection)
            Some(selection) => {
                // A subquery can become a join, which doesn't keep the row order of the table.
                let row_index = expr_contains_subquery(selection).then(|| {
                    format_pl_smallstr!("{CORRELATED_COL_PREFIX}{}", unique_column_name())
                });
                let lf = match &row_index {
                    Some(name) => lf.with_row_index(name.clone(), None),
                    None => lf,
                };
                let mut remaining =
                    self.process_where(lf, Some(selection), FilterMode::RemoveTrue, None)?;
                if let Some(name) = row_index {
                    remaining = remaining
                        .sort([name.clone()], SortMultipleOptions::default())
                        .drop(cols([name]));
                }
                // A missing column fails here, before the table changes (no data is read).
                LazyFrame::from(remaining.logical_plan.clone()).collect_schema()?;
                remaining
            },
        })
    }

    /// The table that a `DELETE` or `UPDATE` (`statement`) changes.
    fn delete_target(&mut self, from: &TableWithJoins, statement: &str) -> PolarsResult<LazyFrame> {
        self.check_target_is_no_file(&from.relation, statement)?;
        self.set_active_relations(std::slice::from_ref(from));
        Ok(self.get_table(&from.relation)?.1)
    }

    /// The catalog statement of a `DELETE`, if its table resolves to a catalog table.
    fn catalog_delete(&self, delete: &Delete) -> PolarsResult<Option<CatalogStatement>> {
        let (from, selection) = delete_parts(delete)?;
        let TableFactor::Table { name, alias, .. } = &from.relation else {
            return Ok(None);
        };
        let Some((tbl, table)) = self.catalog_change_target(name)? else {
            return Ok(None);
        };
        refuse_at_alias(name, alias.as_ref())?;
        Ok(Some(CatalogStatement::Delete {
            name: tbl,
            table,
            condition: selection.map(|selection| selection.to_string()),
            subquery: selection.is_some_and(expr_contains_subquery),
            hint_unsupported_part: selection.and_then(hint_unsupported_part),
        }))
    }

    /// The catalog statement of an `UPDATE`, if its table resolves to a catalog table.
    fn catalog_update(&self, update: &Update) -> PolarsResult<Option<CatalogStatement>> {
        let (target, assignments, selection) = update_parts(update)?;
        let TableFactor::Table { name, alias, .. } = &target.relation else {
            return Ok(None);
        };
        let Some((tbl, table)) = self.catalog_change_target(name)? else {
            return Ok(None);
        };
        refuse_at_alias(name, alias.as_ref())?;
        Ok(Some(CatalogStatement::Update {
            name: tbl,
            table,
            columns: assignments.into_iter().map(|(column, _)| column).collect(),
            condition: selection.map(|selection| selection.to_string()),
            subquery: selection.is_some_and(expr_contains_subquery),
            hint_unsupported_part: selection.and_then(hint_unsupported_part),
        }))
    }

    // UPDATE <tbl> SET ... [WHERE ...]. A catalog table is written by
    // `SQLContext::catalog_statement`.
    fn describe_update(&mut self, update: &Update) -> PolarsResult<ContextChange> {
        let (target, assignments, selection) = update_parts(update)?;
        let TableFactor::Table { name, .. } = &target.relation else {
            polars_bail!(SQLInterface: "UPDATE of `{}` is not supported", target.relation)
        };
        let tbl = object_name_to_string(name);
        let registered = self.registered_revision(&tbl)?;
        let mut lf = self.delete_target(target, "UPDATE")?;
        let (key, revision) = registered.ok_or_else(|| not_registered("UPDATE", &tbl))?;
        polars_ensure!(
            !selection.is_some_and(expr_contains_subquery),
            SQLInterface: "subqueries are not supported in the WHERE of an UPDATE"
        );
        let (predicate, values) = self.update_values(&mut lf, assignments, selection)?;
        let schema = self.get_frame_schema(&mut lf)?;
        let sources = DataFrame::empty_with_schema(&schema)
            .lazy()
            .select(
                values
                    .iter()
                    .map(|(c, e)| e.clone().alias(c.as_str()))
                    .collect::<Vec<_>>(),
            )
            .collect_schema()?;
        // The condition as a column, so that the values are columns too; under a name that no
        // column of the table has.
        let mut match_name = String::from("__polars_update_match");
        while schema.contains(&match_name) {
            match_name.push('_');
        }
        let matched = || Expr::Column(match_name.as_str().into());
        let mut updated = Vec::with_capacity(values.len());
        for ((column, value), source) in values.into_iter().zip(sources.iter_values()) {
            let dtype = schema.get(column.as_str()).unwrap();
            // A value of its own type first: a cast of an untyped integer literal would wrap.
            let Some(value) = assigned_value(value.cast(source.clone()), source, dtype) else {
                polars_bail!(
                    SchemaMismatch: "column '{}' of table '{}' has type {}, but the value has type {}; convert it with CAST",
                    column, tbl, sql_type_name(dtype), sql_type_name(source)
                )
            };
            // Only the values of updated rows must fit the column type.
            let value = when(matched())
                .then(value.alias(column.as_str()))
                .otherwise(lit(NULL))
                .strict_cast(dtype.clone());
            updated.push(
                when(matched())
                    .then(value)
                    .otherwise(Expr::Column(column.as_str().into()))
                    .alias(column.as_str()),
            );
        }
        let table = lf
            .with_column(predicate.alias(match_name.as_str()))
            .with_columns(updated)
            .drop(cols([match_name.as_str()]));
        // The change replaces the table: later statements see the new values, as after DELETE.
        Ok(ContextChange::table(TableEdit::Set {
            key,
            plan: Box::new(table),
            compute: false,
            target: Target::Existing {
                statement: "UPDATE",
                revision,
            },
        }))
    }

    /// The catalog statement of a `MERGE`, if its target resolves to a catalog table.
    fn catalog_merge(&self, merge: &Merge) -> PolarsResult<Option<CatalogStatement>> {
        let parts = merge_parts(merge)?;
        let TableFactor::Table { name, alias, .. } = parts.target else {
            return Ok(None);
        };
        let Some((tbl, table)) = self.catalog_change_target(name)? else {
            return Ok(None);
        };
        refuse_at_alias(name, alias.as_ref())?;
        Ok(Some(CatalogStatement::Merge { name: tbl, table }))
    }

    /// The error for a `MERGE`. A catalog performs it, and the context can't merge into a
    /// registered table.
    fn merge_error(&self, merge: &Merge) -> PolarsError {
        let TableFactor::Table { name, .. } = &merge.table else {
            return polars_err!(SQLInterface: "MERGE requires a named catalog table as its target");
        };
        match self.catalog_change_target(name) {
            Err(e) => e,
            Ok(Some((tbl, table))) => polars_err!(
                SQLInterface: "MERGE into catalog table '{}' ('{}') must be performed on the catalog (see `SQLContext::catalog_statement`)",
                tbl, display_name(&table.full_name())
            ),
            Ok(None) => self.catalog_tables_only("MERGE", name),
        }
    }

    // TRUNCATE <tbl>
    fn describe_truncate_table(&mut self, truncate: &Truncate) -> PolarsResult<ContextChange> {
        let (name, if_exists) = truncate_parts(truncate)?;
        let tbl = object_name_to_string(name);
        let table_map = self.table_map.read().unwrap();
        match table_map.key(&tbl)?.cloned() {
            Some(key) => {
                let plan = Box::new(table_map.get(&key).unwrap().clone().clear());
                let revision = table_map.revision(&key).unwrap();
                Ok(ContextChange::table(TableEdit::Set {
                    key,
                    plan,
                    compute: false,
                    target: Target::Existing {
                        statement: "TRUNCATE",
                        revision,
                    },
                }))
            },
            // `TRUNCATE TABLE IF EXISTS <tbl>` is a no-op on a missing table.
            None if if_exists => Ok(ContextChange::responding(
                ContextEdit::Nothing,
                DataFrame::empty().lazy(),
            )),
            None => polars_bail!(SQLInterface: "table '{}' does not exist", tbl),
        }
    }

    /// The catalog statement of a `CALL [<catalog>.]system.<procedure>(...)`. The `table`
    /// argument is a table of the procedure's catalog: `'ns.t'`, or `'t'` in the current namespace
    /// for the default catalog, in the `default_namespace` for another one.
    fn catalog_call(&self, function: &Function) -> PolarsResult<CatalogStatement> {
        let CallParts {
            name: parts,
            procedure,
            mut args,
        } = call_parts(function)?;
        let catalog = match parts.as_slice() {
            [catalog, system, _] if system.eq_ignore_ascii_case("system") => {
                match self.catalogs.catalog_name(catalog) {
                    Some(catalog) => catalog,
                    None => polars_bail!(
                        SQLInterface: "CALL {}: catalog '{}' is not attached", function.name, catalog
                    ),
                }
            },
            [system, _] if system.eq_ignore_ascii_case("system") => {
                match self.catalogs.default_catalog() {
                    Some(catalog) => catalog,
                    None => polars_bail!(
                        SQLInterface: "CALL {}: no default catalog is set; write `CALL <catalog>.{}`",
                        function.name, function.name
                    ),
                }
            },
            _ => polars_bail!(
                SQLInterface: "CALL takes a procedure `[<catalog>.]system.{}`, found '{}'",
                procedure, function.name
            ),
        };
        let name = match args.iter().position(|(arg, _)| arg == "table") {
            Some(idx) => match args.remove(idx).1 {
                CallArg::String(name) => name,
                _ => polars_bail!(
                    SQLInterface: "CALL {}: the `table` argument must be a string such as 'ns.t'",
                    function.name
                ),
            },
            None => polars_bail!(
                SQLInterface: "CALL {}: the `table` argument is required", function.name
            ),
        };
        let Some(table_parts) = table_name_parts(&name) else {
            polars_bail!(
                SQLInterface: "CALL {}: the `table` argument '{}' is not a table name",
                function.name, name
            );
        };
        // A table name relative to the procedure's catalog; it may repeat the catalog.
        let mut full_name = table_parts;
        if !(full_name.len() > 1 && full_name[0].eq_ignore_ascii_case(catalog)) {
            full_name.insert(0, catalog.to_string());
        }
        let Some(table) = self.catalogs.resolve(&full_name) else {
            polars_bail!(
                SQLInterface: "CALL {}: table '{}' needs a namespace; catalog '{}' has no default namespace",
                function.name, name, catalog
            );
        };
        if let Some((_, CallArg::String(condition))) = args.iter().find(|(arg, _)| arg == "where") {
            parse_condition(condition)?;
        }
        Ok(CatalogStatement::Call {
            name,
            procedure: procedure.to_string(),
            table,
            args,
        })
    }

    /// The catalog statement of a `TRUNCATE`, if its name resolves to a catalog table.
    fn catalog_truncate(&self, truncate: &Truncate) -> PolarsResult<Option<CatalogStatement>> {
        let (name, if_exists) = truncate_parts(truncate)?;
        Ok(self
            .catalog_change_target(name)?
            .map(|(name, table)| CatalogStatement::Truncate {
                name,
                table,
                if_exists,
            }))
    }

    fn register_cte(&mut self, name: &str, lf: LazyFrame) {
        // Lookups ignore case, so a new name must replace an outer one that differs only in case.
        self.cte_map
            .retain(|key, _| !key.eq_ignore_ascii_case(name));
        self.cte_map.insert(name.to_owned(), lf);
    }

    fn register_ctes(&mut self, query: &Query) -> PolarsResult<()> {
        if let Some(with) = &query.with {
            let (order, reads_itself) = if with.recursive {
                recursive_cte_order(with)?
            } else {
                let n = with.cte_tables.len();
                ((0..n).collect(), vec![false; n])
            };
            let mut reference_counts = PlHashMap::<String, usize>::new();
            let mut collector = TableIdentifierCollector::default();
            let _ = dyn_visit::visit(query, &mut collector);
            for name in collector.tables {
                *reference_counts.entry(name).or_insert(0) += 1;
            }
            // The step of a recursive CTE reads the working table, not the CTE itself.
            for (cte, _) in with
                .cte_tables
                .iter()
                .zip(&reads_itself)
                .filter(|(_, r)| **r)
            {
                let name = &cte.alias.name.value;
                let mut collector = TableIdentifierCollector::default();
                let _ = dyn_visit::visit(&*cte.query, &mut collector);
                let n_self = collector.tables.iter().filter(|t| *t == name).count();
                if let Some(count) = reference_counts.get_mut(name) {
                    *count = count.saturating_sub(n_self);
                }
            }

            for idx in order {
                let cte = &with.cte_tables[idx];
                let cte_name = cte.alias.name.value.clone();
                let mut lf = if reads_itself[idx] {
                    self.execute_recursive_cte(cte)?
                } else {
                    // Note: isolate CTE execution to prevent context state leakage
                    let lf = self.execute_isolated(|ctx| ctx.execute_query(&cte.query))?;
                    self.rename_columns_from_table_alias(lf, &cte.alias)?
                };
                if reference_counts.get(&cte_name).copied().unwrap_or(0) > 1 {
                    lf = lf.cache();
                }
                self.register_cte(&cte_name, lf);
            }
        }
        Ok(())
    }

    /// Plans a CTE that reads itself: `anchor UNION ALL step`, where only `step` reads the CTE.
    /// The step reads the rows of the round before.
    fn execute_recursive_cte(&mut self, cte: &Cte) -> PolarsResult<LazyFrame> {
        let name = &cte.alias.name.value;
        let query = &cte.query;
        let SetExpr::SetOperation {
            op: SetOperator::Union,
            set_quantifier,
            left,
            right,
        } = &*query.body
        else {
            polars_bail!(
                SQLInterface: "recursive CTE '{}' must have the form `anchor UNION ALL step`", name
            )
        };
        polars_ensure!(
            matches!(set_quantifier, SetQuantifier::All),
            SQLInterface: "recursive CTE '{}' only supports UNION ALL", name
        );
        polars_ensure!(
            query.with.is_none()
                && query.order_by.is_none()
                && query.limit_clause.is_none()
                && query.fetch.is_none(),
            SQLInterface: "recursive CTE '{}' does not support WITH, ORDER BY, LIMIT or FETCH around its UNION ALL", name
        );
        let term_query = |body: &SetExpr| Query {
            body: Box::new(body.clone()),
            ..query.as_ref().clone()
        };
        let anchor_query = term_query(left);
        let step_query = term_query(right);
        polars_ensure!(
            referenced_ctes(&anchor_query, std::slice::from_ref(name)).is_empty(),
            SQLInterface: "the anchor of recursive CTE '{}' may not read '{}'", name, name
        );

        let anchor = self.execute_isolated(|ctx| ctx.execute_query(&anchor_query))?;
        let mut anchor = self.rename_columns_from_table_alias(anchor, &cte.alias)?;
        let mut schema = self.get_frame_schema(&mut anchor)?;

        // The step runs once per round, so a CTE it reads is cached to compute it only once.
        let mut collector = TableIdentifierCollector::default();
        let _ = dyn_visit::visit(&step_query, &mut collector);
        for (cte_name, lf) in self.cte_map.iter_mut() {
            let read_by_step = collector
                .tables
                .iter()
                .any(|t| t.eq_ignore_ascii_case(cte_name) && !t.eq_ignore_ascii_case(name));
            if read_by_step && !matches!(lf.logical_plan, DslPlan::Cache { .. }) {
                *lf = lf.clone().cache();
            }
        }
        let known_caches = self.cache_ids();
        let id = UniqueId::new();
        // A column with a NULL anchor takes the type of the step. Each pass can type one more
        // column, as a column may get its type from another column of the round before.
        let mut step;
        let mut passes = 0;
        loop {
            self.register_cte(
                name,
                DslPlan::WorkingTable {
                    id,
                    schema: schema.clone(),
                }
                .into(),
            );
            step = self.execute_isolated(|ctx| ctx.execute_query(&step_query))?;
            let step_schema = self.get_frame_schema(&mut step)?;
            polars_ensure!(
                step_schema.len() == schema.len(),
                SQLInterface: "the anchor and the step of recursive CTE '{}' have a different number of columns ({} and {})",
                name, schema.len(), step_schema.len()
            );
            let typed_schema: Schema = schema
                .iter()
                .zip(step_schema.iter_values())
                .map(|((col_name, dtype), step_dtype)| {
                    let dtype = if dtype.is_null() { step_dtype } else { dtype };
                    (col_name.clone(), dtype.clone())
                })
                .collect();
            passes += 1;
            if typed_schema == *schema || passes > schema.len() {
                break;
            }
            schema = Arc::new(typed_schema);
        }

        let cast_to_schema = |lf: LazyFrame, lf_schema: &Schema| {
            let exprs: Vec<Expr> = lf_schema
                .iter()
                .zip(schema.iter())
                .map(|((lf_name, lf_dtype), (col_name, dtype))| {
                    let e = if lf_dtype == dtype {
                        col(lf_name.clone())
                    } else {
                        cast_matching_struct_fields(lf_name, lf_dtype, dtype)
                    };
                    e.alias(col_name.clone())
                })
                .collect();
            lf.select(exprs)
        };
        let anchor_schema = self.get_frame_schema(&mut anchor)?;
        let anchor = cast_to_schema(anchor, &anchor_schema);
        let step_schema = self.get_frame_schema(&mut step)?;
        let step = cast_to_schema(step, &step_schema);

        let round_local_caches: Arc<[UniqueId]> = (&step.logical_plan)
            .into_iter()
            .filter_map(|plan| match plan {
                DslPlan::Cache { id, .. } if !known_caches.contains(id) => Some(*id),
                _ => None,
            })
            .collect::<PlIndexSet<_>>()
            .into_iter()
            .collect();

        Ok(DslPlan::Recursive {
            anchor: Arc::new(anchor.logical_plan),
            step: Arc::new(step.logical_plan),
            id,
            round_local_caches,
        }
        .into())
    }

    /// The ids of the caches in the registered tables, views, catalog tables and CTEs.
    fn cache_ids(&self) -> PlHashSet<UniqueId> {
        let table_map = self.table_map.read().unwrap();
        let view_frames = self.view_frames.lock().unwrap();
        table_map
            .values()
            .chain(view_frames.values())
            .chain(self.catalog_tables.values())
            .chain(self.cte_map.values())
            .flat_map(|lf| &lf.logical_plan)
            .filter_map(|plan| match plan {
                DslPlan::Cache { id, .. } => Some(*id),
                _ => None,
            })
            .collect()
    }

    fn register_named_windows(
        &mut self,
        named_windows: &[NamedWindowDefinition],
    ) -> PolarsResult<()> {
        for NamedWindowDefinition(name, expr) in named_windows {
            let spec = match expr {
                NamedWindowExpr::NamedWindow(ref_name) => self
                    .named_windows
                    .get(&ref_name.value)
                    .ok_or_else(|| {
                        polars_err!(
                            SQLInterface:
                            "named window '{}' references undefined window '{}'",
                            name.value, ref_name.value
                        )
                    })?
                    .clone(),
                NamedWindowExpr::WindowSpec(spec) => self.resolve_window_spec(spec)?,
            };
            self.named_windows.insert(name.value.clone(), spec);
        }
        Ok(())
    }

    /// The window of an `OVER` clause, with any named window filled in.
    pub(crate) fn resolve_window(&self, window: &WindowType) -> PolarsResult<WindowSpec> {
        match window {
            WindowType::NamedWindow(name) => self.named_window(name),
            WindowType::WindowSpec(spec) => self.resolve_window_spec(spec),
        }
    }

    /// Inside an ORDER BY expression, the name of a hidden output reads the input column,
    /// and with joins that may be one of several.
    fn check_order_by_output_names(
        &self,
        order_by: &Option<OrderBy>,
        distinct_on: &[SQLExpr],
        output_aliases: &OutputAliases,
    ) -> PolarsResult<()> {
        if output_aliases.is_empty() {
            return Ok(());
        }
        let order_items = match order_by {
            Some(OrderBy {
                kind: OrderByKind::Expressions(items),
                ..
            }) => items.as_slice(),
            _ => &[],
        };
        for e in order_items.iter().map(|ob| &ob.expr).chain(distinct_on) {
            if whole_item_alias(e, output_aliases).is_none() {
                self.check_output_names_unambiguous(e, output_aliases)?;
            }
        }
        Ok(())
    }

    /// Raise if `expr`, outside its subqueries, reads the name of an output in
    /// `output_aliases` as a column (`b`, the root of `b.x`, or in a window) that more than
    /// one joined input has.
    fn check_output_names_unambiguous(
        &self,
        expr: &SQLExpr,
        output_aliases: &OutputAliases,
    ) -> PolarsResult<()> {
        let reads = column_reads_outside_subqueries(expr);
        let mut columns = reads.columns;
        // A window definition may not contain a window, so one level of definitions.
        for window in &reads.windows {
            let spec = self.resolve_window(window)?;
            for e in spec
                .partition_by
                .iter()
                .chain(spec.order_by.iter().map(|o| &o.expr))
            {
                columns.extend(column_reads_outside_subqueries(e).columns);
            }
        }
        for idents in &columns {
            let root = idents[0].value.as_str();
            let is_column_root = idents.len() == 1 || self.resolve_qualifier(idents)?.is_none();
            if is_column_root && output_aliases.contains_key(root) {
                self.check_unqualified_column(root)?;
            }
        }
        Ok(())
    }

    fn named_window(&self, name: &Ident) -> PolarsResult<WindowSpec> {
        self.named_windows
            .get(&name.value)
            .cloned()
            .ok_or_else(|| polars_err!(SQLInterface: "named window '{}' was not found", name.value))
    }

    /// `(w ORDER BY x)` takes the PARTITION BY of `w`, and its ORDER BY if it has one.
    /// As in PostgreSQL, it may not replace either of them, and `w` may not have a frame.
    fn resolve_window_spec(&self, spec: &WindowSpec) -> PolarsResult<WindowSpec> {
        let Some(base_name) = &spec.window_name else {
            return Ok(spec.clone());
        };
        let base = self.named_window(base_name)?;
        polars_ensure!(
            spec.partition_by.is_empty(),
            SQLSyntax: "cannot override PARTITION BY of window '{}'", base_name.value
        );
        polars_ensure!(
            spec.order_by.is_empty() || base.order_by.is_empty(),
            SQLSyntax: "cannot override ORDER BY of window '{}'", base_name.value
        );
        polars_ensure!(
            base.window_frame.is_none(),
            SQLSyntax: "cannot copy window '{}' because it has a frame clause", base_name.value
        );
        Ok(WindowSpec {
            window_name: None,
            partition_by: base.partition_by,
            order_by: if spec.order_by.is_empty() {
                base.order_by
            } else {
                spec.order_by.clone()
            },
            window_frame: spec.window_frame.clone(),
        })
    }

    /// execute the 'FROM' part of the query
    pub(crate) fn execute_from_statement(
        &mut self,
        tbl_expr: &TableWithJoins,
    ) -> PolarsResult<LazyFrame> {
        // Joins narrow the scope for their conditions; the caller's scope is restored after.
        let scope = self.active_relations.clone();
        let using_cols = std::mem::take(&mut self.join_using_cols);
        let lf = self.execute_joins(tbl_expr);
        self.active_relations = scope;
        self.join_using_cols = using_cols;
        lf
    }

    fn execute_joins(&mut self, tbl_expr: &TableWithJoins) -> PolarsResult<LazyFrame> {
        let (l_name, mut lf) = self.get_table(&tbl_expr.relation)?;
        let relation_keys = |names: Vec<RelationName>| -> Vec<String> {
            names.iter().map(RelationName::key).collect()
        };
        // The factors whose columns the joins so far return.
        let mut kept = vec![&tbl_expr.relation];
        if !tbl_expr.joins.is_empty() {
            for join in &tbl_expr.joins {
                // A join condition only sees the relations joined so far.
                self.active_relations = factor_relations(
                    kept.iter().copied().chain(std::iter::once(&join.relation)),
                    &self.catalog_spellings,
                );
                let left_relations = relation_keys(factor_relations(
                    kept.iter().copied(),
                    &self.catalog_spellings,
                ));
                let right_relations = relation_keys(factor_relations(
                    std::iter::once(&join.relation),
                    &self.catalog_spellings,
                ));
                let merges_using_keys = matches!(
                    join.join_operator,
                    JoinOperator::FullOuter(JoinConstraint::Using(_))
                        | JoinOperator::Right(JoinConstraint::Using(_))
                        | JoinOperator::RightOuter(JoinConstraint::Using(_))
                );
                let using_left_relations = match merges_using_keys {
                    true => left_relations.clone(),
                    false => Vec::new(),
                };
                let (keep_left, keep_right) = join_keeps_inputs(&join.join_operator);
                if !keep_left {
                    kept.clear();
                    // The columns of the left relations are gone, so are their aliases.
                    for relation in &left_relations {
                        self.joined_aliases.remove(relation);
                    }
                }
                if keep_right {
                    kept.push(&join.relation);
                }
                // Handle "CROSS JOIN UNNEST(col)" as a lateral join op
                if let (
                    JoinOperator::CrossJoin(JoinConstraint::None),
                    TableFactor::UNNEST {
                        alias,
                        array_exprs,
                        with_offset,
                        with_ordinality,
                        ..
                    },
                ) = (&join.join_operator, &join.relation)
                {
                    if array_exprs.iter().any(|e| !matches!(e, SQLExpr::Array(_))) {
                        lf = self.process_unnest_lateral(
                            lf,
                            &left_relations,
                            alias,
                            array_exprs,
                            *with_offset,
                            *with_ordinality,
                        )?;
                        continue;
                    }
                }

                let mut join_operator = Cow::Borrowed(&join.join_operator);
                let mut lateral_keys = None;
                let (r_name, mut rf) = match self.get_table(&join.relation) {
                    Ok(table) => table,
                    // A derived table that reads the relations joined before it.
                    Err(err) => match self.lateral_join(&join.relation, &join.join_operator, &lf) {
                        Some(lateral) => {
                            lf = lateral.left;
                            join_operator = Cow::Owned(lateral.join_operator);
                            lateral_keys = Some(lateral.keys);
                            (lateral.name, lateral.right)
                        },
                        None => return Err(err),
                    },
                };
                if r_name.is_empty() {
                    // Require non-empty to avoid duplicate column errors from nested self-joins.
                    polars_bail!(
                        SQLInterface:
                        "cannot JOIN on unnamed relation; please provide an alias"
                    )
                }
                let left_schema = self.get_frame_schema(&mut lf)?;
                let right_schema = self.get_frame_schema(&mut rf)?;

                lf = match join_operator.as_ref() {
                    op @ (JoinOperator::Join(constraint)  // note: bare "join" is inner
                    | JoinOperator::FullOuter(constraint)
                    | JoinOperator::Left(constraint)
                    | JoinOperator::LeftOuter(constraint)
                    | JoinOperator::Right(constraint)
                    | JoinOperator::RightOuter(constraint)
                    | JoinOperator::Inner(constraint)
                    | JoinOperator::Anti(constraint)
                    | JoinOperator::Semi(constraint)
                    | JoinOperator::LeftAnti(constraint)
                    | JoinOperator::LeftSemi(constraint)
                    | JoinOperator::RightAnti(constraint)
                    | JoinOperator::RightSemi(constraint)) => {
                        let keep_right = matches!(
                            op,
                            JoinOperator::RightAnti(_) | JoinOperator::RightSemi(_)
                        );
                        self.process_join(
                            &TableInfo {
                                frame: lf,
                                name: (&l_name).into(),
                                schema: left_schema.clone(),
                                relations: left_relations,
                            },
                            &TableInfo {
                                frame: rf,
                                name: (&r_name).into(),
                                schema: right_schema.clone(),
                                relations: right_relations,
                            },
                            constraint,
                            match op {
                                JoinOperator::Join(_) | JoinOperator::Inner(_) => JoinType::Inner,
                                JoinOperator::Left(_) | JoinOperator::LeftOuter(_) => {
                                    JoinType::Left
                                },
                                JoinOperator::Right(_) | JoinOperator::RightOuter(_) => {
                                    JoinType::Right
                                },
                                JoinOperator::FullOuter(_) => JoinType::Full,
                                #[cfg(feature = "semi_anti_join")]
                                JoinOperator::Anti(_)
                                | JoinOperator::LeftAnti(_)
                                | JoinOperator::RightAnti(_) => JoinType::Anti,
                                #[cfg(feature = "semi_anti_join")]
                                JoinOperator::Semi(_)
                                | JoinOperator::LeftSemi(_)
                                | JoinOperator::RightSemi(_) => JoinType::Semi,
                                join_type => polars_bail!(
                                    SQLInterface:
                                    "`{}` joins are not supported",
                                    kind_of(join_type)
                                ),
                            },
                            keep_right,
                        )
                        .map_err(|e| in_join(e, join))?
                    },
                    #[cfg(feature = "asof_join")]
                    JoinOperator::AsOf {
                        match_condition,
                        constraint,
                    } => self.process_asof_join(
                        &TableInfo {
                            frame: lf,
                            name: (&l_name).into(),
                            schema: left_schema.clone(),
                            relations: left_relations,
                        },
                        &TableInfo {
                            frame: rf,
                            name: (&r_name).into(),
                            schema: right_schema.clone(),
                            relations: right_relations,
                        },
                        match_condition,
                        constraint,
                    )
                    .map_err(|e| in_join(e, join))?,
                    op if is_positional_join(op) => {
                        // As in a CROSS JOIN, right columns the left has are suffixed.
                        let shared: Vec<PlSmallStr> = right_schema
                            .iter_names()
                            .filter(|name| left_schema.contains(name))
                            .cloned()
                            .collect();
                        let suffix = join_suffix(&r_name);
                        let suffixed = shared.iter().map(|name| format!("{name}{suffix}"));
                        let rf = rf.rename(&shared, suffixed, true);
                        concat_lf_horizontal([lf, rf], HConcatOptions::default())?
                    },
                    JoinOperator::CrossJoin(JoinConstraint::None) => {
                        lf.cross_join(rf, Some(join_suffix(&r_name)))
                    },
                    JoinOperator::CrossJoin(constraint) => {
                        polars_bail!(
                            SQLInterface:
                            "CROSS JOIN does not support {:?} constraint; consider INNER JOIN instead",
                            constraint
                        )
                    },
                    join_type => {
                        polars_bail!(SQLInterface: "`{}` joins are not supported", kind_of(join_type))
                    },
                };
                if let Some(keys) = lateral_keys {
                    lf = lf.drop(Selector::ByName {
                        names: keys.into(),
                        strict: false,
                    });
                }

                let joined_schema = self.get_frame_schema(&mut lf)?;
                self.record_joined_aliases(
                    &r_name,
                    &[],
                    &left_schema,
                    &right_schema,
                    &joined_schema,
                )?;
                if let Some(cols) = get_using_cols(&join.join_operator) {
                    self.join_using_cols
                        .extend(cols.map(|c| (r_name.clone(), c)));
                }
                if merges_using_keys && let Some(cols) = get_using_cols(&join.join_operator) {
                    let full = matches!(join.join_operator, JoinOperator::FullOuter(_));
                    lf = self.merge_using_keys(lf, cols, &r_name, &using_left_relations, full)?;
                }
            }
        };
        Ok(lf)
    }

    /// As in Postgres, the unqualified USING key of a FULL or RIGHT join takes the value of either
    /// side; the left relations read their own key under a hidden name.
    fn merge_using_keys(
        &mut self,
        mut lf: LazyFrame,
        keys: impl Iterator<Item = String>,
        r_name: &str,
        left_relations: &[String],
        full: bool,
    ) -> PolarsResult<LazyFrame> {
        let schema = self.get_frame_schema(&mut lf)?;
        let mut exprs = Vec::new();
        for key in keys {
            let right = format!("{key}{}", join_suffix(r_name));
            let (Some(left_dtype), Some(right_dtype)) = (schema.get(&key), schema.get(&right))
            else {
                continue;
            };
            let left = hidden_from_column();
            exprs.push(col(&key).alias(&left));
            // The right key itself where the types match keeps a filter on it pushed down.
            let merged = if full {
                let mut keys = [col(&key), col(&right)];
                align_values(&mut keys, |e| Ok(resolve_expr_dtype(e, Some(&schema))))?;
                coalesce(&keys)
            } else if with_time_zones_of(right_dtype, left_dtype) == *left_dtype {
                col(&right)
            } else {
                let left_to = with_time_zones_of(left_dtype, right_dtype);
                coalesce(&[col(&right), cast_time_zone(col(&key), left_dtype, &left_to)])
            };
            exprs.push(merged.alias(&key));
            for relation in left_relations {
                let Some(mut relation_lf) = self.get_relation_frame(relation)? else {
                    continue;
                };
                if !self.get_frame_schema(&mut relation_lf)?.contains(&key) {
                    continue;
                }
                let aliases = self.joined_aliases.entry(relation.clone()).or_default();
                if aliases.get(&key).is_none_or(|name| *name == key) {
                    aliases.insert(key.clone(), left.clone());
                }
            }
        }
        Ok(match exprs.is_empty() {
            true => lf,
            false => lf.with_columns(exprs),
        })
    }

    /// Check that the SELECT statement only contains supported clauses.
    fn validate_select(&self, select_stmt: &Select) -> PolarsResult<()> {
        // Destructure "Select" exhaustively; that way if/when new fields are added in
        // future sqlparser versions, we'll get a compilation error and can handle them
        let Select {
            // Supported clauses
            distinct: _,
            from: _,
            group_by: _,
            having: _,
            named_window: _,
            projection: _,
            qualify: _,
            selection: _,

            // Metadata/token fields (can ignore)
            flavor: _,
            select_token: _,
            top_before_distinct: _,
            window_before_qualify: _,

            // Unsupported clauses
            ref cluster_by,
            ref connect_by,
            ref distribute_by,
            ref exclude,
            ref into,
            ref lateral_views,
            ref optimizer_hints,
            ref prewhere,
            ref select_modifiers,
            ref sort_by,
            ref top,
            ref value_table_mode,
        } = *select_stmt;

        // Raise specific error messages for unsupported attributes
        polars_ensure!(cluster_by.is_empty(), SQLInterface: "`CLUSTER BY` clause is not supported");
        polars_ensure!(connect_by.is_empty(), SQLInterface: "`CONNECT BY` clause is not supported");
        polars_ensure!(distribute_by.is_empty(), SQLInterface: "`DISTRIBUTE BY` clause is not supported");
        polars_ensure!(exclude.is_none(), SQLInterface: "`EXCLUDE` clause is not supported");
        polars_ensure!(into.is_none(), SQLInterface: "`SELECT INTO` clause is not supported");
        polars_ensure!(lateral_views.is_empty(), SQLInterface: "`LATERAL VIEW` clause is not supported");
        polars_ensure!(optimizer_hints.is_empty(), SQLInterface: "optimizer hints are not supported");
        polars_ensure!(prewhere.is_none(), SQLInterface: "`PREWHERE` clause is not supported");
        polars_ensure!(select_modifiers.is_none(), SQLInterface: "`SELECT` modifiers are not supported");
        polars_ensure!(sort_by.is_empty(), SQLInterface: "`SORT BY` clause is not supported; use `ORDER BY` instead");
        polars_ensure!(top.is_none(), SQLInterface: "`TOP` clause is not supported; use `LIMIT` instead");
        polars_ensure!(value_table_mode.is_none(), SQLInterface: "`SELECT AS VALUE/STRUCT` is not supported");

        Ok(())
    }

    /// Raise specific errors for any unsupported clauses on a plain table relation.
    fn validate_table_factor(&self, factor: &TableFactor) -> PolarsResult<()> {
        // Destructure exhaustively; that way if/when new fields are added in future
        // sqlparser versions, we'll get a compilation error and can handle them
        let TableFactor::Table {
            // Supported/handled in `get_table`
            name: _,
            alias: _,
            args: _,

            // Unsupported dialect-specific modifiers
            ref index_hints,
            ref json_path,
            ref partitions,
            ref sample,
            ref version,
            ref with_hints,
            with_ordinality,
        } = *factor
        else {
            return Ok(());
        };

        polars_ensure!(!with_ordinality, SQLInterface: "`WITH ORDINALITY` is not supported");
        polars_ensure!(index_hints.is_empty(), SQLInterface: "table index hints are not supported");
        polars_ensure!(json_path.is_none(), SQLInterface: "table JSON path access is not supported");
        polars_ensure!(partitions.is_empty(), SQLInterface: "table `PARTITION` selection is not supported");
        polars_ensure!(sample.is_none(), SQLInterface: "table `SAMPLE` clause is not supported");
        polars_ensure!(version.is_none(), SQLInterface: "time travel (`VERSION AS OF`, `TIMESTAMP AS OF`) is only supported on tables of an attached catalog");
        polars_ensure!(with_hints.is_empty(), SQLInterface: "table `WITH (...)` hints are not supported");

        Ok(())
    }

    /// Check that a CREATE TABLE statement only carries supported clauses. A catalog table also
    /// takes `LOCATION` and `WITH (...)`, which `create_table_options` checks.
    fn validate_create_table(
        &self,
        create_table: &CreateTable,
        for_catalog: bool,
    ) -> PolarsResult<()> {
        // Destructure exhaustively; that way if/when new fields are added in future
        // sqlparser versions, we'll get a compilation error and can handle them
        let CreateTable {
            // Supported/handled in `describe_create_table`
            name: _,
            columns: _,
            query: _,
            like: _,
            temporary: _,
            ref if_not_exists,
            ref or_replace,

            // Unsupported `CREATE [...] TABLE` modifiers
            ref copy_grants,
            ref unlogged,
            ref multiset,
            ref fallback,
            ref dynamic,
            ref external,
            ref global,
            ref iceberg,
            ref require_user,
            ref snapshot,
            ref strict,
            ref transient,
            ref volatile,
            ref without_rowid,

            // Unsupported table definition / storage clauses
            ref backup,
            ref base_location,
            ref catalog,
            ref catalog_sync,
            ref change_tracking,
            ref clone,
            ref cluster_by,
            ref clustered_by,
            ref comment,
            ref constraints,
            ref data_retention_time_in_days,
            ref default_ddl_collation,
            ref distkey,
            ref diststyle,
            ref enable_schema_evolution,
            ref external_volume,
            ref file_format,
            ref for_values,
            ref hive_distribution,
            ref hive_formats,
            ref inherits,
            ref initialize,
            ref location,
            ref max_data_extension_time_in_days,
            ref on_cluster,
            ref on_commit,
            ref order_by,
            ref partition_by,
            ref partition_of,
            ref primary_key,
            ref refresh_mode,
            ref sortkey,
            ref storage_serialization_policy,
            ref table_options,
            ref target_lag,
            ref version,
            ref warehouse,
            ref with_aggregation_policy,
            ref with_row_access_policy,
            ref with_storage_lifecycle_policy,
            ref with_tags,
            ref with_connection,
            ref with_data,
        } = *create_table;

        polars_ensure!(!copy_grants, SQLInterface: "`COPY GRANTS` is not supported");
        polars_ensure!(!dynamic, SQLInterface: "`CREATE DYNAMIC TABLE` is not supported");
        polars_ensure!(!external, SQLInterface: "`CREATE EXTERNAL TABLE` is not supported");
        polars_ensure!(!iceberg, SQLInterface: "`CREATE ICEBERG TABLE` is not supported");
        polars_ensure!(!(*or_replace && *if_not_exists), SQLInterface: "`OR REPLACE` and `IF NOT EXISTS` cannot be combined");
        polars_ensure!(!require_user, SQLInterface: "`REQUIRE USER` is not supported");
        polars_ensure!(!snapshot, SQLInterface: "`CREATE SNAPSHOT TABLE` is not supported");
        polars_ensure!(!strict, SQLInterface: "`STRICT` tables are not supported");
        polars_ensure!(!transient, SQLInterface: "`CREATE TRANSIENT TABLE` is not supported");
        polars_ensure!(!volatile, SQLInterface: "`CREATE VOLATILE TABLE` is not supported");
        polars_ensure!(!without_rowid, SQLInterface: "`WITHOUT ROWID` is not supported");
        polars_ensure!(!unlogged, SQLInterface: "`CREATE UNLOGGED TABLE` is not supported");
        polars_ensure!(multiset.is_none(), SQLInterface: "`MULTISET`/`SET` tables are not supported");
        polars_ensure!(fallback.is_none(), SQLInterface: "`FALLBACK` is not supported");
        polars_ensure!(backup.is_none(), SQLInterface: "`BACKUP` is not supported");
        polars_ensure!(base_location.is_none(), SQLInterface: "`BASE_LOCATION` is not supported");
        polars_ensure!(catalog.is_none(), SQLInterface: "`CATALOG` is not supported");
        polars_ensure!(catalog_sync.is_none(), SQLInterface: "`CATALOG_SYNC` is not supported");
        polars_ensure!(change_tracking.is_none(), SQLInterface: "`CHANGE_TRACKING` is not supported");
        polars_ensure!(clone.is_none(), SQLInterface: "`CREATE TABLE ... CLONE` is not supported");
        polars_ensure!(cluster_by.is_none(), SQLInterface: "table `CLUSTER BY` clauses are not supported");
        polars_ensure!(clustered_by.is_none(), SQLInterface: "table `CLUSTERED BY` clauses are not supported");
        polars_ensure!(comment.is_none(), SQLInterface: "table `COMMENT` clauses are not supported");
        polars_ensure!(constraints.is_empty() || !for_catalog, SQLInterface: "only NOT NULL constraints are supported for catalog tables");
        polars_ensure!(constraints.is_empty(), SQLInterface: "table constraints are not supported");
        polars_ensure!(data_retention_time_in_days.is_none(), SQLInterface: "`DATA_RETENTION_TIME_IN_DAYS` is not supported");
        polars_ensure!(default_ddl_collation.is_none(), SQLInterface: "`DEFAULT_DDL_COLLATION` is not supported");
        polars_ensure!(distkey.is_none(), SQLInterface: "`DISTKEY` is not supported");
        polars_ensure!(diststyle.is_none(), SQLInterface: "`DISTSTYLE` is not supported");
        polars_ensure!(enable_schema_evolution.is_none(), SQLInterface: "`ENABLE_SCHEMA_EVOLUTION` is not supported");
        polars_ensure!(external_volume.is_none(), SQLInterface: "`EXTERNAL_VOLUME` is not supported");
        polars_ensure!(file_format.is_none(), SQLInterface: "table `STORED AS` clauses are not supported");
        polars_ensure!(for_values.is_none(), SQLInterface: "`FOR VALUES` clauses are not supported");
        polars_ensure!(global.is_none(), SQLInterface: "`CREATE GLOBAL/LOCAL TABLE` is not supported");
        // sqlparser keeps `LOCATION` in the Hive format.
        let hive_format = |f: &HiveFormat| match for_catalog {
            true => HiveFormat {
                location: None,
                ..f.clone()
            },
            false => f.clone(),
        };
        polars_ensure!(hive_formats.as_ref().is_none_or(|f| hive_format(f) == HiveFormat::default()), SQLInterface: "Hive table format clauses are not supported");
        polars_ensure!(inherits.is_none(), SQLInterface: "table `INHERITS` clauses are not supported");
        polars_ensure!(initialize.is_none(), SQLInterface: "`INITIALIZE` is not supported");
        polars_ensure!(location.is_none(), SQLInterface: "table `LOCATION` clauses are not supported");
        let partitioned = matches!(hive_distribution, HiveDistributionStyle::PARTITIONED { .. });
        polars_ensure!(matches!(hive_distribution, HiveDistributionStyle::NONE) || partitioned, SQLInterface: "Hive table distribution clauses are not supported");
        polars_ensure!(!partitioned || for_catalog, SQLInterface: "`PARTITIONED BY` is supported only for catalog tables");
        polars_ensure!(for_catalog || matches!(table_options, CreateTableOptions::None), SQLInterface: "table `WITH`/`OPTIONS` clauses are not supported");
        polars_ensure!(max_data_extension_time_in_days.is_none(), SQLInterface: "`MAX_DATA_EXTENSION_TIME_IN_DAYS` is not supported");
        polars_ensure!(on_cluster.is_none(), SQLInterface: "`ON CLUSTER` clauses are not supported");
        polars_ensure!(on_commit.is_none(), SQLInterface: "`ON COMMIT` clauses are not supported");
        polars_ensure!(order_by.is_none(), SQLInterface: "table `ORDER BY` clauses are not supported");
        polars_ensure!(partition_by.is_none() || for_catalog, SQLInterface: "`PARTITION BY` is supported only for catalog tables");
        polars_ensure!(partition_of.is_none(), SQLInterface: "`PARTITION OF` clauses are not supported");
        polars_ensure!(primary_key.is_none(), SQLInterface: "inline `PRIMARY KEY` clauses are not supported");
        polars_ensure!(refresh_mode.is_none(), SQLInterface: "`REFRESH_MODE` is not supported");
        polars_ensure!(sortkey.is_none(), SQLInterface: "`SORTKEY` is not supported");
        polars_ensure!(storage_serialization_policy.is_none(), SQLInterface: "`STORAGE_SERIALIZATION_POLICY` is not supported");
        polars_ensure!(target_lag.is_none(), SQLInterface: "`TARGET_LAG` is not supported");
        polars_ensure!(version.is_none(), SQLInterface: "table version (time-travel) qualifiers are not supported");
        polars_ensure!(warehouse.is_none(), SQLInterface: "`WAREHOUSE` is not supported");
        polars_ensure!(with_aggregation_policy.is_none(), SQLInterface: "`WITH AGGREGATION POLICY` is not supported");
        polars_ensure!(with_row_access_policy.is_none(), SQLInterface: "`WITH ROW ACCESS POLICY` is not supported");
        polars_ensure!(with_storage_lifecycle_policy.is_none(), SQLInterface: "`WITH STORAGE LIFECYCLE POLICY` is not supported");
        polars_ensure!(with_tags.is_none(), SQLInterface: "`WITH TAG` is not supported");
        polars_ensure!(with_connection.is_none(), SQLInterface: "`WITH CONNECTION` is not supported");
        polars_ensure!(with_data.is_none(), SQLInterface: "`WITH [NO] DATA` is not supported");

        Ok(())
    }

    /// Check that the QUERY only contains supported clauses.
    fn validate_query(&self, query: &Query) -> PolarsResult<()> {
        // As with "Select" validation (above) destructure "Query" exhaustively
        let Query {
            // Supported clauses
            with: _,
            body: _,
            order_by: _,
            limit_clause: _,
            fetch,

            // Unsupported clauses
            for_clause,
            format_clause,
            locks,
            pipe_operators,
            settings,
        } = query;

        // Raise specific error messages for unsupported attributes
        polars_ensure!(for_clause.is_none(), SQLInterface: "`FOR` clause is not supported");
        polars_ensure!(format_clause.is_none(), SQLInterface: "`FORMAT` clause is not supported");
        polars_ensure!(locks.is_empty(), SQLInterface: "`FOR UPDATE/SHARE` locking clause is not supported");
        polars_ensure!(pipe_operators.is_empty(), SQLInterface: "pipe operators are not supported");
        polars_ensure!(settings.is_none(), SQLInterface: "`SETTINGS` clause is not supported");

        // Validate FETCH clause options (if present)
        if let Some(Fetch {
            quantity: _, // supported
            percent,
            with_ties,
        }) = fetch
        {
            polars_ensure!(!percent, SQLInterface: "`FETCH` with `PERCENT` is not supported");
            polars_ensure!(!with_ties, SQLInterface: "`FETCH` with `WITH TIES` is not supported");
        }
        Ok(())
    }

    /// Register a `GROUPING()` call of the current query block, returning the
    /// placeholder column that stands for its value. Repeating a call yields the
    /// same placeholder, so every clause of the block refers to one column.
    pub(crate) fn register_grouping_call(&mut self, args: Vec<SQLExpr>) -> PlSmallStr {
        let calls = &mut self.group_scope.grouping_calls;
        match calls.iter().find(|c| c.args == args) {
            Some(call) => call.placeholder.clone(),
            None => {
                let placeholder = new_placeholder();
                calls.push(GroupingCall {
                    args,
                    placeholder: placeholder.clone(),
                });
                placeholder
            },
        }
    }

    /// `schema` with the placeholder columns that the parsed expressions of the block can
    /// read: the partition of whole-frame windows, the `GROUPING()` values and the SELECT
    /// aliases of the clause being parsed.
    pub(crate) fn with_placeholder_columns(&self, schema: &Schema) -> Schema {
        let mut schema = schema.clone();
        for (name, dtype) in self.group_scope.alias_types.iter() {
            if !schema.contains(name) {
                schema.with_column(name.clone(), dtype.clone());
            }
        }
        if let Some(partition) = &self.group_scope.whole_frame_partition {
            schema.with_column(partition.clone(), DataType::Int32);
        }
        for call in &self.group_scope.grouping_calls {
            schema.with_column(call.placeholder.clone(), DataType::Int64);
        }
        schema
    }

    /// The type of `expr` over `schema`, or else over `schema` with the placeholder columns
    /// of the block; `None` if it cannot be resolved.
    pub(crate) fn expr_dtype(&self, expr: &Expr, schema: Option<&Schema>) -> Option<DataType> {
        resolve_expr_dtype(expr, schema).or_else(|| {
            let schema = self.with_placeholder_columns(schema?);
            resolve_expr_dtype(expr, Some(&schema))
        })
    }

    /// The partition column of the current block's whole-frame windows.
    pub(crate) fn whole_frame_partition(&mut self) -> PlSmallStr {
        self.group_scope
            .whole_frame_partition
            .get_or_insert_with(|| {
                format_pl_smallstr!("__POLARS_WHOLE_FRAME_{}", unique_column_name())
            })
            .clone()
    }

    /// Lower the whole-frame windows of a block without group keys back to their
    /// bare expression.
    fn resolve_whole_frame_windows(&self, expr: Expr) -> Expr {
        self.map_whole_frame_windows(expr, |function| function.clone())
    }

    /// Replace each whole-frame window in `expr` by `f` of its function.
    fn map_whole_frame_windows(&self, expr: Expr, f: impl Fn(&Expr) -> Expr) -> Expr {
        let Some(partition) = &self.group_scope.whole_frame_partition else {
            return expr;
        };
        expr.map_expr(|e| match &e {
            Expr::Over {
                function,
                partition_by,
                order_by: None,
                ..
            } if matches!(partition_by.as_slice(), [Expr::Column(name)] if name == partition) => {
                f(function)
            },
            _ => e,
        })
    }

    /// Run `f` with the aggregate calls it parses marked (see `GroupScope::mark_aggregates`).
    pub(crate) fn marking_aggregates<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let mark_aggregates = std::mem::replace(&mut self.group_scope.mark_aggregates, true);
        let result = f(self);
        self.group_scope.mark_aggregates = mark_aggregates;
        result
    }

    fn contains_grouping_placeholder(&self, expr: &Expr) -> bool {
        contains_grouping_placeholder(
            expr,
            self.group_scope
                .grouping_calls
                .iter()
                .map(|c| &c.placeholder),
        )
    }

    /// Execute the 'SELECT' part of the query.
    fn execute_select(
        &mut self,
        select_stmt: &Select,
        query_order_by: &Option<OrderBy>,
    ) -> PolarsResult<LazyFrame> {
        let has_group_by = match &select_stmt.group_by {
            GroupByExpr::Expressions(exprs, _) => !exprs.is_empty(),
            GroupByExpr::All(_) => true,
        };
        let scope = GroupScope {
            mark_whole_frame_windows: has_group_by,
            ..Default::default()
        };
        let outer_scope = std::mem::replace(&mut self.group_scope, scope);
        let hoisted = self.hoist_outer_select_items(select_stmt);
        let select_stmt = hoisted.as_ref().unwrap_or(select_stmt);
        let result = check_random_items(self, select_stmt, query_order_by)
            .and_then(|_| self.execute_select_block(select_stmt, query_order_by));
        self.group_scope = outer_scope;
        result
    }

    fn execute_select_block(
        &mut self,
        select_stmt: &Select,
        query_order_by: &Option<OrderBy>,
    ) -> PolarsResult<LazyFrame> {
        // Check that the statement doesn't contain unsupported SELECT clauses
        self.validate_select(select_stmt)?;

        // Parse named windows first, as they may be referenced in the SELECT clause
        self.register_named_windows(&select_stmt.named_window)?;

        // Get `FROM` table/data
        let mut implicit_join_filter: Option<SQLExpr> = None;
        let mut from_order: Option<Vec<PlSmallStr>> = None;
        let mut lf = if select_stmt.from.is_empty() {
            self.active_relations.clear();
            DataFrame::new(1, vec![])?.lazy()
        } else {
            let from = &select_stmt.from;
            let first = from.first().unwrap();
            // Set before the relations are resolved, so a join constraint
            // resolves against them.
            self.active_relations = declared_relations(from, &self.catalog_spellings);
            let mut lf = self.execute_from_statement(first)?;
            if from.len() > 1 {
                let (filter, order) =
                    self.process_implicit_joins(&mut lf, from, &select_stmt.selection)?;
                implicit_join_filter = filter;
                from_order = Some(order);
            }
            lf
        };

        self.set_join_base(&select_stmt.from);
        let mut schema = self.get_frame_schema(&mut lf)?;
        self.check_select_column_refs(select_stmt, &schema)?;

        // Apply `WHERE` constraint (using residual filter for implicit joins)
        let where_expr = if implicit_join_filter.is_some() {
            implicit_join_filter.as_ref()
        } else {
            select_stmt.selection.as_ref()
        };

        // Shared by every pass over this frame: WHERE, the projection list and HAVING.
        let mut bindings = SubqueryBindings::new();

        lf = self.filter_on_where(
            lf,
            &mut schema,
            where_expr,
            &mut bindings,
            Some(select_stmt),
        )?;

        // Restore FROM order after WHERE, so its semi joins still push below the joins.
        if let Some(from_order) = from_order {
            let placed: PlIndexSet<PlSmallStr> = from_order
                .into_iter()
                .filter(|name| schema.contains(name))
                .collect();
            let order: Vec<PlSmallStr> = placed
                .iter()
                .chain(schema.iter_names().filter(|name| !placed.contains(*name)))
                .cloned()
                .collect();
            if !order.iter().eq(schema.iter_names()) {
                lf = lf.select(order.into_iter().map(col).collect::<Vec<_>>());
                schema = self.get_frame_schema(&mut lf)?;
            }
        }

        // HAVING is parsed further below but lowered here, against the pre-aggregation
        // frame.
        let mut lowered_projection: Option<Vec<SelectItem>> = None;
        let mut lowered_having: Option<Cow<'_, SQLExpr>> = None;
        {
            let mut changed = false;
            for (idx, item) in select_stmt.projection.iter().enumerate() {
                let (SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. }) = item
                else {
                    continue;
                };
                let lowered;
                (lf, lowered) = self.lower_correlated_subqueries(
                    lf,
                    &schema,
                    e,
                    LowerScope::ScalarAndPredicates,
                    &mut bindings,
                    None,
                )?;
                if let Cow::Owned(lowered) = lowered {
                    changed = true;
                    let items =
                        lowered_projection.get_or_insert_with(|| select_stmt.projection.clone());
                    match &mut items[idx] {
                        SelectItem::UnnamedExpr(slot)
                        | SelectItem::ExprWithAlias { expr: slot, .. } => *slot = lowered,
                        _ => unreachable!("only expression items are lowered"),
                    }
                }
            }
            if let Some(having) = &select_stmt.having {
                let lowered;
                (lf, lowered) = self.lower_correlated_subqueries(
                    lf,
                    &schema,
                    having,
                    LowerScope::ScalarAndPredicates,
                    &mut bindings,
                    None,
                )?;
                changed |= matches!(lowered, Cow::Owned(_));
                lowered_having = Some(lowered);
            }
            if changed {
                schema = self.get_frame_schema(&mut lf)?;
            }
        }
        let projection: &[SelectItem] = lowered_projection
            .as_deref()
            .unwrap_or(&select_stmt.projection);

        if let Some(qualify) = &select_stmt.qualify {
            check_qualify(qualify, &select_stmt.projection)?;
        }

        let mark_whole_frame_windows =
            std::mem::replace(&mut self.group_scope.mark_whole_frame_windows, true);
        let mut projections_with_flags = self.marking_aggregates(|ctx| {
            ctx.column_projections(projection, select_stmt.flavor, &schema)
        })?;
        self.group_scope.mark_whole_frame_windows = mark_whole_frame_windows;
        let mut subquery_names;
        (lf, subquery_names) = self.process_subqueries(
            lf,
            projections_with_flags.iter_mut().map(|(e, _)| e).collect(),
            SubqueryShape::Scalar,
        )?;
        for (expr, _) in projections_with_flags.iter_mut() {
            *expr = broadcast_subqueries_in_inputs(
                expr.clone(),
                &subquery_names,
                &self.group_scope.subqueries_read_per_row,
            );
        }
        schema = self.get_frame_schema(&mut lf)?;

        // Placeholder names are generated per execution, so an unaliased projection
        // named after one gets the name given to any other unnamed scalar expression.
        // Matching on the output name rather than the expression shape also catches
        // projections that merely derive their name from a placeholder.
        if !subquery_names.is_empty() {
            for (expr, is_explicit_alias) in projections_with_flags.iter_mut() {
                if *is_explicit_alias {
                    continue;
                }
                let is_placeholder_name = expr
                    .to_field(&schema)
                    .is_ok_and(|f| subquery_names.contains(&f.name));
                if is_placeholder_name {
                    *expr = expr.clone().alias(PlSmallStr::from_static("literal"));
                }
            }
        }

        // QUALIFY filters on windows over the rows the SELECT list reads, so it is computed
        // with the SELECT list, as a hidden column. It can name SELECT aliases, which read the
        // subqueries of the SELECT list resolved above.
        let qualify_column = format_pl_smallstr!("__POLARS_QUALIFY_{}", unique_column_name());
        let mut qualify = match &select_stmt.qualify {
            Some(qualify) => {
                let projections: Vec<Expr> = projections_with_flags
                    .iter()
                    .map(|(e, _)| e.clone())
                    .collect();
                let output_names = OutputNames::new(
                    &projections,
                    &schema,
                    &self.with_placeholder_columns(&schema),
                );
                let output_schema = output_names.extend_schema(&schema);
                let mark_whole_frame_windows =
                    std::mem::replace(&mut self.group_scope.mark_whole_frame_windows, true);
                let parsed = self
                    .marking_aggregates(|ctx| parse_sql_expr(qualify, ctx, Some(&output_schema)));
                self.group_scope.mark_whole_frame_windows = mark_whole_frame_windows;
                let mut qualify = output_names.resolve(parsed?);
                if qualify.clone().meta().has_multiple_outputs() {
                    qualify = all_horizontal([qualify])?;
                }
                let qualify_subquery_names;
                (lf, qualify_subquery_names) =
                    self.process_subqueries(lf, vec![&mut qualify], SubqueryShape::Scalar)?;
                if !qualify_subquery_names.is_empty() {
                    subquery_names.extend(qualify_subquery_names);
                    schema = self.get_frame_schema(&mut lf)?;
                }
                let qualify = broadcast_subqueries_in_inputs(
                    qualify,
                    &subquery_names,
                    &self.group_scope.subqueries_read_per_row,
                );
                Some(qualify.alias(qualify_column.clone()))
            },
            None => None,
        };

        let (mut projections, mut explicit_aliases): (Vec<Expr>, Vec<bool>) =
            projections_with_flags.into_iter().unzip();

        // Apply `UNNEST` expressions
        let mut explode_names = Vec::new();
        let mut explode_exprs = Vec::new();
        let mut explode_lookup = PlHashMap::new();

        for expr in &projections {
            for e in expr {
                if let Expr::Explode { input, .. } = e {
                    match input.as_ref() {
                        Expr::Column(name) => explode_names.push(name.clone()),
                        other_expr => {
                            // Note: skip aggregate expressions; those are handled in the GROUP BY phase
                            if !has_expr(other_expr, |e| matches!(e, Expr::Agg(_) | Expr::Len)) {
                                let temp_name =
                                    format_pl_smallstr!("__POLARS_UNNEST_{}", explode_exprs.len());
                                explode_exprs.push(other_expr.clone().alias(temp_name.as_str()));
                                explode_lookup.insert(other_expr.clone(), temp_name.clone());
                                explode_names.push(temp_name);
                            }
                        },
                    }
                }
            }
        }
        if !explode_names.is_empty() {
            if !explode_exprs.is_empty() {
                lf = lf.with_columns(explode_exprs);
            }
            lf = lf.explode(
                Selector::ByName {
                    names: Arc::from(explode_names),
                    strict: true,
                },
                UNNEST_OPTIONS,
            );
            projections = projections
                .into_iter()
                .map(|p| {
                    // Update "projections" with column refs to the now-exploded expressions
                    p.map_expr(|e| match e {
                        Expr::Explode { input, .. } => explode_lookup
                            .get(input.as_ref())
                            .map(|name| Expr::Column(name.clone()))
                            .unwrap_or_else(|| input.as_ref().clone()),
                        _ => e,
                    })
                })
                .collect();

            schema = self.get_frame_schema(&mut lf)?;
        }

        // Check for "GROUP BY ..." (after determining projections)
        let mut group_by_keys: Vec<Expr> = Vec::new();
        let mut grouping_sets: Option<Vec<Vec<usize>>> = None;
        match &select_stmt.group_by {
            // Standard "GROUP BY x, y, z" syntax (also recognising ordinal values)
            GroupByExpr::Expressions(group_by_exprs, modifiers) => {
                if !modifiers.is_empty() {
                    polars_bail!(SQLInterface: "GROUP BY does not support CUBE, ROLLUP, or TOTALS modifiers")
                }
                let expanded = expand_grouping_sets(group_by_exprs)?;
                let key_exprs: &[SQLExpr] = expanded
                    .as_ref()
                    .map_or(group_by_exprs, |expanded| &expanded.keys);
                // Translate the group expressions, resolving ordinal values and SELECT aliases
                group_by_keys.reserve(key_exprs.len());
                for e in key_exprs {
                    // A grouping set may replace the values of a key by NULL, which a repeated
                    // subquery outside the key would not see.
                    if expanded.is_some() || !expr_contains_subquery(e) {
                        group_by_keys.push(self.resolve_group_by_key(
                            e,
                            &projections,
                            &schema,
                            true,
                        )?);
                        continue;
                    }
                    if let Some(index) = repeated_select_item(e, &select_stmt.projection) {
                        group_by_keys.push(strip_outer_alias(&projections[index]));
                        continue;
                    }
                    let lowered;
                    (lf, lowered) = self.lower_correlated_subqueries(
                        lf,
                        &schema,
                        e,
                        LowerScope::ScalarAndPredicates,
                        &mut bindings,
                        None,
                    )?;
                    schema = self.get_frame_schema(&mut lf)?;
                    let mut key =
                        self.resolve_group_by_key(&lowered, &projections, &schema, true)?;
                    let names;
                    (lf, names) =
                        self.process_subqueries(lf, vec![&mut key], SubqueryShape::Broadcast)?;
                    if !names.is_empty() {
                        subquery_names.extend(names);
                        schema = self.get_frame_schema(&mut lf)?;
                    }
                    group_by_keys.push(key);
                }
                if let Some(expanded) = expanded {
                    let (keys, sets) = canonicalize_keys(group_by_keys, expanded.sets);
                    group_by_keys = keys;
                    grouping_sets = Some(sets);
                }
            },
            // "GROUP BY ALL" syntax; automatically adds expressions that do not contain
            // nested agg/window funcs to the group key (also ignores literals).
            GroupByExpr::All(modifiers) => {
                if !modifiers.is_empty() {
                    polars_bail!(SQLInterface: "GROUP BY does not support CUBE, ROLLUP, or TOTALS modifiers")
                }
                projections.iter().for_each(|expr| match expr {
                    // immediately match the most common cases (col|agg|len|lit, optionally aliased).
                    Expr::Agg(_) | Expr::Len | Expr::Literal(_) => (),
                    _ if self.contains_grouping_placeholder(expr) => (),
                    Expr::Column(_) => group_by_keys.push(expr.clone()),
                    Expr::Alias(e, _)
                        if matches!(&**e, Expr::Agg(_) | Expr::Len | Expr::Literal(_)) => {},
                    Expr::Alias(e, _) if matches!(&**e, Expr::Column(_)) => {
                        if let Expr::Column(name) = &**e {
                            group_by_keys.push(col(name.clone()));
                        }
                    },
                    _ => {
                        // If not quick-matched, add if no nested agg/window expressions
                        if !has_expr(expr, |e| {
                            is_marked_aggregate(e)
                                || matches!(e, Expr::Agg(_))
                                || matches!(e, Expr::Len)
                                || matches!(e, Expr::Over { .. })
                                || {
                                    #[cfg(feature = "dynamic_group_by")]
                                    {
                                        matches!(e, Expr::Rolling { .. })
                                    }
                                    #[cfg(not(feature = "dynamic_group_by"))]
                                    {
                                        false
                                    }
                                }
                        }) {
                            group_by_keys.push(expr.clone())
                        }
                    },
                });
            },
        };
        for e in &group_by_keys {
            reject_unresolved_subquery(e, "GROUP BY")?;
            polars_ensure!(
                !self.contains_grouping_placeholder(e),
                SQLSyntax: "GROUPING() is not allowed in the GROUP BY clause"
            );
        }
        if grouping_sets.is_none() {
            let mut seen: Vec<Expr> = Vec::with_capacity(group_by_keys.len());
            group_by_keys.retain(|key| {
                let stripped = strip_outer_alias(key);
                let is_new = !seen.contains(&stripped);
                if is_new {
                    seen.push(stripped);
                }
                is_new
            });
            // Literal keys do not split the groups. `GROUPING()` needs every key.
            let order_by_exprs = match query_order_by {
                Some(OrderBy {
                    kind: OrderByKind::Expressions(exprs),
                    ..
                }) => exprs.iter().map(|ob| &ob.expr).collect(),
                _ => vec![],
            };
            let uses_grouping = !self.group_scope.grouping_calls.is_empty()
                || select_stmt
                    .having
                    .iter()
                    .chain(&select_stmt.qualify)
                    .chain(order_by_exprs)
                    .any(|e| !collect_grouping_calls(e).is_empty());
            if !uses_grouping {
                let is_literal = |key: &Expr| matches!(strip_outer_alias(key), Expr::Literal(_));
                if group_by_keys.iter().all(is_literal) {
                    group_by_keys.truncate(1);
                } else {
                    group_by_keys.retain(|key| !is_literal(key));
                }
            }
        }
        // Unnamed constant keys would all be called `literal`.
        for key in group_by_keys.iter_mut() {
            if !matches!(key, Expr::Alias(..)) && is_constant(key) {
                *key = key.clone().alias(unique_column_name());
            }
        }

        let has_group_by = !group_by_keys.is_empty() || grouping_sets.is_some();
        if !has_group_by {
            polars_ensure!(
                self.group_scope.grouping_calls.is_empty(),
                SQLSyntax: "GROUPING() requires a GROUP BY clause"
            );
        }
        // Without GROUP BY, a block with aggregates or HAVING is one group, and its windows,
        // `RANDOM()` calls and subqueries outside its aggregates run on that one row.
        let all_projections = projections
            .iter()
            .chain(&qualify)
            .cloned()
            .collect::<Vec<_>>();
        let distinct_on: &[SQLExpr] = match &select_stmt.distinct {
            Some(Distinct::On(keys)) => {
                polars_ensure!(!keys.is_empty(), SQLSyntax: "DISTINCT ON requires at least one expression");
                keys
            },
            _ => &[],
        };
        let mut distinct_on_keys: DistinctOnKeys;
        lf = if !has_group_by
            && lowered_having.is_none()
            && !has_windows_over_aggregates(&all_projections)
            && !has_subquery_outside_aggregates(&all_projections, &subquery_names)
            && !(all_projections.iter().any(has_marked_aggregate)
                && all_projections.iter().any(has_random_outside_aggregates))
        {
            // `GROUP BY ALL` may infer no keys; nothing here runs in a group context.
            self.group_scope.mark_whole_frame_windows = false;
            projections = all_projections;
            explicit_aliases.extend(qualify.is_some().then_some(true));
            // Aggregates are marked only until the projections are resolved below.
            check_columns_in_aggregates(&projections, &subquery_names)?;

            // Initialize containing InheritsContext to handle empty projection case.
            let mut projection_heights = ExprSqlProjectionHeightBehavior::InheritsContext;
            for p in &projections {
                // A window over the whole frame has one value per row, so for the output
                // height it counts like a literal.
                let height_expr = self.map_whole_frame_windows(p.clone(), |_| lit(1));
                projection_heights |= ExprSqlProjectionHeightBehavior::identify_from_expr(
                    &without_resolved_subqueries(&height_expr, &subquery_names),
                );
            }
            projections = projections
                .into_iter()
                .map(|e| strip_aggregate_marks(self.resolve_whole_frame_windows(e)))
                .collect();

            // Disambiguate SELECT-list output-name collisions.
            projections = disambiguate_output_names(
                projections.into_iter().zip(explicit_aliases).collect(),
                &schema,
            )?;

            let names = projections
                .iter()
                .map(|p| Ok(p.to_field(&schema)?.name))
                .collect::<PolarsResult<Vec<_>>>()?;
            let all_output_names: PlHashSet<&str> = names.iter().map(|n| n.as_str()).collect();
            let have_order_by = query_order_by.is_some();
            // DISTINCT ON keys other than output names and ordinals read the input columns.
            let sort_frame = have_order_by
                || distinct_on.iter().any(|k| {
                    !is_ordinal_literal(k)
                        && whole_item_name(k).is_none_or(|n| !all_output_names.contains(n))
                });
            // Without FROM the frame has one row, or none when WHERE removes it.
            let reads_frame = !select_stmt.from.is_empty() || select_stmt.selection.is_some();
            let extends_frame = sort_frame
                && reads_frame
                && (projection_heights.contains(ExprSqlProjectionHeightBehavior::MaintainsColumn)
                    || projection_heights == ExprSqlProjectionHeightBehavior::InheritsContext);

            // Note: if there is an 'order by' then we project everything (original cols
            // and new projections) and *then* select the final cols by name. If there's no
            // 'order by', clause then we can project the final column *expressions* directly.
            let mut final_cols = Vec::with_capacity(projections.len());
            let mut final_names = Vec::with_capacity(projections.len());
            let mut output_names = Vec::with_capacity(projections.len());
            let mut output_aliases = OutputAliases::new();
            for (i, (p, name)) in projections
                .iter_mut()
                .zip(names.iter().cloned())
                .enumerate()
            {
                final_cols.push(if !sort_frame {
                    p.clone()
                } else if extends_frame && shadows_input_column(p, &name, &schema) {
                    // ORDER BY reads both, so the output takes a hidden name.
                    let hidden = hidden_output_name(i, |n| {
                        schema.contains(n) || all_output_names.contains(n)
                    });
                    *p = p.clone().alias(hidden.clone());
                    output_aliases.insert(name.clone(), hidden.clone());
                    col(hidden).alias(name.clone())
                } else {
                    col(name.clone())
                });
                final_names.push(col(name.clone()));
                output_names.push(name);
            }

            // Establish the final projection
            if sort_frame {
                if !reads_frame {
                    lf = lf.select(projections);
                } else if extends_frame {
                    // We can safely use `with_columns()` and avoid a join if:
                    // * There is already a projection that projects to the table height.
                    // * All projection heights inherit from context (e.g. all scalar literals that
                    //   are to be broadcasted to table height).
                    lf = lf.with_columns(projections)
                } else {
                    // We hit this branch if the output height is not guaranteed to match the table
                    // height. E.g.:
                    //
                    // * SELECT COUNT(*) FROM df ORDER BY sort_key;
                    //
                    // For these cases we truncate / extend the sorting columns with NULLs to match
                    // the output height. We do this by projecting independently and then joining
                    // back the original frame on the row index.
                    let (index, suffix) = order_by_join_helper_names(&schema, &output_names);
                    // The row index pairs the two sides, so both must read one
                    // materialisation of the frame.
                    let cached = lf.cache();
                    lf = cached
                        .clone()
                        .select(projections)
                        .with_row_index(index.clone(), None)
                        .join(
                            cached.with_row_index(index.clone(), None),
                            [col(index.clone())],
                            [col(index)],
                            JoinArgs {
                                how: JoinType::Left,
                                validation: Default::default(),
                                suffix: Some(suffix),
                                slice: None,
                                nulls_equal: false,
                                coalesce: Default::default(),
                                maintain_order: MaintainOrderJoin::Left,
                                build_side: None,
                            },
                        )?;
                }
            }
            let n_selected = final_cols.len() - usize::from(qualify.is_some());
            let frame_keys = if sort_frame { distinct_on } else { &[] };
            self.check_order_by_output_names(query_order_by, frame_keys, &output_aliases)?;
            (lf, distinct_on_keys) = self.process_order_by_and_distinct_on(
                lf,
                query_order_by,
                Some(&final_cols[..n_selected]),
                &output_aliases,
                frame_keys,
                None,
            )?;
            final_cols.extend(distinct_on_keys.helpers.iter().cloned().map(col));

            // Note: If `sort_frame`, with_columns is already done above.
            if projection_heights == ExprSqlProjectionHeightBehavior::InheritsContext
                && !sort_frame
                && reads_frame
                && !final_cols.is_empty()
            {
                // All projections need to be broadcasted to table height, so evaluate in `with_columns()`
                lf = lf.with_columns(final_cols).select(final_names.clone());
            } else {
                lf = lf.select(final_cols);
            }
            if !sort_frame && !distinct_on.is_empty() {
                // Every key is an output name or ordinal.
                (lf, distinct_on_keys) = self.process_order_by_and_distinct_on(
                    lf,
                    &None,
                    Some(&final_names[..n_selected]),
                    &OutputAliases::new(),
                    distinct_on,
                    None,
                )?;
            }
            lf
        } else {
            // HAVING can read SELECT aliases.
            let having = lowered_having
                .as_deref()
                .map(|expr| {
                    let alias_types = OutputNames::new(
                        &projections,
                        &schema,
                        &self.with_placeholder_columns(&schema),
                    )
                    .extend_schema(&Schema::default());
                    let outer_alias_types =
                        std::mem::replace(&mut self.group_scope.alias_types, alias_types);
                    let having =
                        self.marking_aggregates(|ctx| parse_sql_expr(expr, ctx, Some(&schema)));
                    self.group_scope.alias_types = outer_alias_types;
                    having
                })
                .transpose()?;
            let grouping = self.bind_grouping_sets(
                &group_by_keys,
                grouping_sets,
                &projections,
                &schema,
                query_order_by,
            )?;
            let (output_names, output_aliases, order_by);
            (lf, output_names, output_aliases, order_by) = self.process_group_by(
                lf,
                &group_by_keys,
                projections,
                &explicit_aliases,
                having,
                qualify.take().map(|e| (qualify_column.clone(), e)),
                query_order_by,
                grouping.as_ref(),
                &subquery_names,
                &bindings,
            )?;
            // The remaining clauses run on the aggregated frame.
            self.group_scope.mark_whole_frame_windows = false;
            let visible_cols: Vec<_> = output_names
                .iter()
                .map(|name| match output_aliases.get(name) {
                    Some(hidden) => col(hidden.clone()).alias(name.clone()),
                    None => col(name.clone()),
                })
                .collect();
            // Before the rewrite of ORDER BY items with aggregates, which hides their names.
            self.check_order_by_output_names(query_order_by, distinct_on, &output_aliases)?;
            // Keys stored under their own name; a renamed or computed key is reached by its
            // output name.
            let grouping_columns: PlHashSet<PlSmallStr> = group_by_keys
                .iter()
                .filter_map(|k| {
                    let mut inner = k;
                    while let Expr::Alias(e, _) = inner {
                        inner = e;
                    }
                    match (inner, k) {
                        (Expr::Column(name), Expr::Column(_)) => Some(name.clone()),
                        (Expr::Column(name), Expr::Alias(_, alias)) if name == alias => {
                            Some(name.clone())
                        },
                        _ => None,
                    }
                })
                .collect();
            (lf, distinct_on_keys) = self.process_order_by_and_distinct_on(
                lf,
                &order_by,
                Some(&visible_cols),
                &output_aliases,
                distinct_on,
                Some(&grouping_columns),
            )?;

            // Drop any extra columns (eg: added to maintain ORDER BY access to original cols).
            let mut output_cols = visible_cols;
            if select_stmt.qualify.is_some() {
                output_cols.push(col(qualify_column.clone()));
            }
            output_cols.extend(distinct_on_keys.helpers.iter().cloned().map(col));
            lf.select(&output_cols)
        };

        if select_stmt.qualify.is_some() {
            lf = lf
                .filter(col(qualify_column.clone()))
                .drop(Selector::ByName {
                    names: Arc::from([qualify_column]),
                    strict: true,
                });
        }

        // Apply optional DISTINCT clause.
        lf = match &select_stmt.distinct {
            Some(Distinct::Distinct) => lf.unique_stable(None, UniqueKeepStrategy::Any),
            Some(Distinct::On(_)) => {
                // The frame is sorted already, so the first row per key is the one to keep.
                let lf = lf.unique_stable(
                    Some(Selector::ByName {
                        names: distinct_on_keys.names.into(),
                        strict: true,
                    }),
                    UniqueKeepStrategy::First,
                );
                if distinct_on_keys.helpers.is_empty() {
                    lf
                } else {
                    lf.drop(Selector::ByName {
                        names: distinct_on_keys.helpers.into(),
                        strict: true,
                    })
                }
            },
            // Note: `ALL` explicitly keeps duplicate rows (the default), so it's a no-op.
            Some(Distinct::All) | None => lf,
        };
        Ok(lf)
    }

    /// Returns each projection alongside whether it came from an explicit `AS` alias.
    fn column_projections(
        &mut self,
        projection: &[SelectItem],
        flavor: SelectFlavor,
        schema: &Arc<Schema>,
    ) -> PolarsResult<Vec<(Expr, bool)>> {
        if projection.is_empty() && flavor == SelectFlavor::FromFirstNoSelect {
            // eg: bare "FROM tbl" is equivalent to "SELECT * FROM tbl".
            return Ok(schema
                .iter_names()
                .filter(|name| !is_correlated_result_col(name) && !is_hidden_from_column(name))
                .map(|name| (col(name.clone()), false))
                .collect());
        }
        let outer_aliases = std::mem::take(&mut self.select_aliases);
        let items = self.projection_items(projection, schema);
        self.select_aliases = outer_aliases;
        let (items, has_qualified_wildcard) = items?;

        // Disambiguate qualified wildcards (if any) and flatten expressions
        let exprs: Vec<(Expr, bool)> = if has_qualified_wildcard {
            disambiguate_projection_cols(items, schema)?
        } else {
            items
                .into_iter()
                .flat_map(|item| match item {
                    ProjectionItem::Exprs(exprs, is_explicit_alias) => exprs
                        .into_iter()
                        .map(|e| (e, is_explicit_alias))
                        .collect::<Vec<_>>(),
                    ProjectionItem::QualifiedExprs(_, exprs) => {
                        exprs.into_iter().map(|e| (e, false)).collect()
                    },
                })
                .collect()
        };
        Ok(exprs
            .into_iter()
            .flat_map(|(expr, is_explicit_alias)| {
                expand_exprs(expr, schema)
                    .into_iter()
                    .map(move |e| (e, is_explicit_alias))
            })
            .collect())
    }

    /// The items of a SELECT list, and whether one is a qualified wildcard. An item reads the
    /// aliases of the items before it.
    fn projection_items(
        &mut self,
        projection: &[SelectItem],
        schema: &Arc<Schema>,
    ) -> PolarsResult<(Vec<ProjectionItem>, bool)> {
        let mut items: Vec<ProjectionItem> = Vec::with_capacity(projection.len());
        let mut has_qualified_wildcard = false;
        // Aliases that hold a window function or RANDOM(), directly or through other aliases.
        let mut window_aliases: PlHashSet<String> = PlHashSet::new();

        for select_item in projection {
            // A name reads an alias unless an input column or, with a qualifier, a relation
            // takes it.
            let is_window_alias = |idents: &[Ident]| {
                let root = &idents[0].value;
                window_aliases.contains(root)
                    && !schema.contains(root)
                    && (idents.len() == 1
                        || !matches!(
                            self.resolve_qualifier(idents),
                            Ok(Some((name, _))) if matches!(self.get_relation_frame(&name), Ok(Some(_)))
                        ))
            };
            let window_alias_reads = |expr: &SQLExpr| {
                let reads = alias_reads(expr, &is_window_alias, &|window| {
                    self.resolve_window(window).ok()
                });
                if let Some(name) = &reads.in_window {
                    polars_bail!(
                        SQLSyntax: "window functions cannot read SELECT alias '{}', as it holds a window function or RANDOM()", name
                    );
                }
                Ok(reads)
            };
            if let SelectItem::UnnamedExpr(expr) = select_item {
                window_alias_reads(expr)?;
            }
            let aliases = item_aliases(
                select_item,
                |expr| {
                    let reads = window_alias_reads(expr)?;
                    Ok(reads.any || reads.has_window_functions || contains_random(expr, false))
                },
                |idents| is_window_alias(idents),
            )?;
            // A RENAME may not apply, so it keeps an earlier window alias of the same name.
            let is_rename = !matches!(select_item, SelectItem::ExprWithAlias { .. });
            for (alias, holds) in aliases {
                if holds {
                    window_aliases.insert(alias.to_owned());
                } else if !is_rename {
                    window_aliases.remove(alias);
                }
            }
            match select_item {
                SelectItem::UnnamedExpr(expr) => {
                    let mut parsed = parse_sql_expr(expr, self, Some(schema))?;
                    // An item that only names an alias keeps that name.
                    let mut bare = expr;
                    while let SQLExpr::Nested(inner) = bare {
                        bare = inner;
                    }
                    if let SQLExpr::Identifier(ident) = bare
                        && !schema.contains(&ident.value)
                        && self.select_aliases.contains_key(ident.value.as_str())
                    {
                        parsed = parsed.alias(ident.value.as_str());
                    }
                    items.push(ProjectionItem::Exprs(vec![parsed], false));
                },
                SelectItem::ExprWithAlias { expr, alias } => {
                    let expr = parse_sql_expr(expr, self, Some(schema))?;
                    let name = PlSmallStr::from_str(alias.value.as_str());
                    self.select_aliases.insert(name.clone(), expr.clone());
                    items.push(ProjectionItem::Exprs(vec![expr.alias(name)], true));
                },
                SelectItem::ExprWithAliases { .. } => {
                    polars_bail!(SQLSyntax: "multiple aliases per expression are not supported: `{}`", select_item)
                },
                SelectItem::QualifiedWildcard(kind, wildcard_options) => match kind {
                    SelectItemQualifiedWildcardKind::ObjectName(obj_name) => {
                        let tbl_name = obj_name
                            .0
                            .last()
                            .and_then(|p| p.as_ident())
                            .map(|i| PlSmallStr::from_str(&i.value))
                            .unwrap_or_default();
                        let exprs =
                            self.process_qualified_wildcard(obj_name, wildcard_options, schema)?;
                        items.push(ProjectionItem::QualifiedExprs(tbl_name, exprs));
                        has_qualified_wildcard = true;
                    },
                    SelectItemQualifiedWildcardKind::Expr(_) => {
                        polars_bail!(SQLSyntax: "qualified wildcard on expressions not yet supported: `{}`", select_item)
                    },
                },
                SelectItem::Wildcard(wildcard_options) => {
                    let cols = schema
                        .iter_names()
                        .filter(|name| {
                            !is_correlated_result_col(name) && !is_hidden_from_column(name)
                        })
                        .map(|name| col(name.clone()))
                        .collect();
                    items.push(ProjectionItem::Exprs(
                        self.process_wildcard_additional_options(cols, wildcard_options, schema)?,
                        false,
                    ));
                },
            }
        }

        Ok((items, has_qualified_wildcard))
    }

    /// Filter `lf`, whose schema is `schema`, on the WHERE condition `where_expr`, lowering
    /// its correlated subqueries. The columns of the lowered subqueries stay in the result,
    /// and `schema` becomes its schema. `select_stmt` is the block the condition belongs to.
    fn filter_on_where(
        &mut self,
        mut lf: LazyFrame,
        schema: &mut Arc<Schema>,
        where_expr: Option<&SQLExpr>,
        bindings: &mut SubqueryBindings,
        select_stmt: Option<&Select>,
    ) -> PolarsResult<LazyFrame> {
        if let Some(where_expr) = where_expr {
            self.reject_aggregate_in_where(where_expr)?;
        }
        let quantified = where_expr.and_then(|where_expr| {
            let conjuncts = flatten_and_conditions(where_expr);
            let rewritten: Vec<_> = conjuncts
                .iter()
                .map(|conj| quantified_as_exists(self, conj))
                .collect();
            rewritten.iter().any(Option::is_some).then(|| {
                let conjuncts = conjuncts
                    .into_iter()
                    .zip(rewritten)
                    .map(|(conj, rewritten)| rewritten.unwrap_or_else(|| conj.clone()))
                    .collect();
                combine_conditions(conjuncts, SQLBinaryOperator::And).unwrap()
            })
        });
        let where_expr = quantified.as_ref().or(where_expr);

        // A correlated scalar subquery is lowered against the frame as it stands, so
        // the conjuncts that don't need it are applied first: the lowering can then
        // restrict its aggregate to the rows that survive them.
        let mut join_tree = None;
        let where_expr: Option<Cow<'_, SQLExpr>> = match where_expr {
            Some(where_expr) if expr_contains_scalar_subquery(where_expr) => {
                let n_grouping_calls = self.group_scope.grouping_calls.len();
                let residual;
                (lf, residual) = self.rewrite_subquery_conjuncts(
                    lf,
                    where_expr,
                    FilterMode::KeepTrue,
                    schema,
                    RewriteStage::BeforeScalarLowering,
                )?;
                self.reject_grouping_in_where(n_grouping_calls)?;
                if let Some(select_stmt) = select_stmt {
                    join_tree = self.outer_join_tree(select_stmt, where_expr, &residual)?;
                }
                *schema = self.get_frame_schema(&mut lf)?;
                combine_conditions(
                    residual.into_iter().cloned().collect(),
                    SQLBinaryOperator::And,
                )
                .map(Cow::Owned)
            },
            other => other.map(Cow::Borrowed),
        };

        // Lower correlated scalar subqueries in the WHERE clause before the filter is
        // parsed, leaving `[NOT] EXISTS` to `process_where`.
        let effective_where = match where_expr.as_deref() {
            Some(where_expr) => {
                let lowered;
                (lf, lowered) = self.lower_correlated_subqueries(
                    lf,
                    schema,
                    where_expr,
                    LowerScope::ScalarOnly,
                    bindings,
                    join_tree.as_ref(),
                )?;
                if matches!(lowered, Cow::Owned(_)) {
                    *schema = self.get_frame_schema(&mut lf)?;
                }
                Some(lowered)
            },
            None => None,
        };

        self.process_where(
            lf,
            effective_where.as_deref(),
            FilterMode::KeepTrue,
            Some(schema.clone()),
        )
    }

    pub(crate) fn process_where(
        &mut self,
        mut lf: LazyFrame,
        expr: Option<&SQLExpr>,
        filter_mode: FilterMode,
        schema: Option<Arc<Schema>>,
    ) -> PolarsResult<LazyFrame> {
        if let Some(expr) = expr {
            self.reject_aggregate_in_where(expr)?;
            let schema = match schema {
                None => self.get_frame_schema(&mut lf)?,
                Some(s) => s,
            };
            // Parsing registers any `GROUPING()` call; subqueries keep their own registry.
            let n_grouping_calls = self.group_scope.grouping_calls.len();

            // A condition that reads no input (eg: "WHERE 1 = 1") is accepted as any type
            // that casts to boolean; the planner folds it.
            if let Some(predicate) = self.input_independent_predicate(expr)? {
                self.reject_grouping_in_where(n_grouping_calls)?;
                let predicate = predicate.cast(DataType::Boolean);
                return Ok(match filter_mode {
                    FilterMode::KeepTrue => lf.filter(predicate),
                    FilterMode::RemoveTrue => lf.remove(predicate),
                });
            }

            // Lower eligible `[NOT] EXISTS` / `[NOT] IN (subquery)` conjuncts
            // to semi / anti joins; whatever remains goes through the ordinary
            // filter path below.
            let residual_exprs: Vec<&SQLExpr>;
            (lf, residual_exprs) = self.rewrite_subquery_conjuncts(
                lf,
                expr,
                filter_mode,
                &schema,
                RewriteStage::AfterScalarLowering,
            )?;

            // Decorrelate any `[NOT] EXISTS` left in a residual conjunct to a boolean
            // flag column, rewriting the conjunct to reference it.
            let exists_schema = self.get_frame_schema(&mut lf)?;
            let mut bindings = SubqueryBindings::new();
            let mut lowered_residuals = Vec::with_capacity(residual_exprs.len());
            for e in &residual_exprs {
                let lowered;
                (lf, lowered) = self.lower_correlated_subqueries(
                    lf,
                    &exists_schema,
                    e,
                    LowerScope::ScalarAndPredicates,
                    &mut bindings,
                    None,
                )?;
                lowered_residuals.push(lowered);
            }

            // Whatever is still an uncorrelated `[NOT] IN` / `=` subquery conjunct
            // becomes a semi / anti join.
            #[cfg(feature = "semi_anti_join")]
            let lowered_residuals = {
                let mut kept = Vec::with_capacity(lowered_residuals.len());
                for e in lowered_residuals {
                    match self.try_rewrite_uncorrelated_subquery_conjunct(
                        &lf,
                        &e,
                        filter_mode,
                        &schema,
                    )? {
                        Some(new_lf) => lf = new_lf,
                        None => kept.push(e),
                    }
                }
                kept
            };

            // `RANDOM()` reads the row index, so a filter with it can't move below a join. The other
            // conjuncts run first, so that they can.
            let (random, plain): (Vec<_>, Vec<_>) = lowered_residuals.iter().partition(|e| {
                filter_mode == FilterMode::KeepTrue && contains_random(e.as_ref(), false)
            });
            let mut filter_expressions = Vec::with_capacity(2);
            for conjuncts in [plain, random] {
                let Some(parsed) = conjuncts
                    .iter()
                    .map(|e| parse_sql_expr(e, self, Some(&*schema)))
                    .reduce(|a, b| Ok(a?.and(b?)))
                else {
                    continue;
                };
                let mut parsed = parsed?;
                if parsed.clone().meta().has_multiple_outputs() {
                    parsed = all_horizontal([parsed])?;
                }
                filter_expressions.push(parsed);
            }
            if filter_expressions.is_empty() {
                // Every conjunct was rewritten to a join; nothing left to filter.
                return Ok(lf);
            }
            self.reject_grouping_in_where(n_grouping_calls)?;
            let mut placeholders;
            (lf, placeholders) = self.process_subqueries(
                lf,
                filter_expressions.iter_mut().collect(),
                SubqueryShape::Scalar,
            )?;
            for filter_expression in filter_expressions {
                lf = match filter_mode {
                    FilterMode::KeepTrue => lf.filter(filter_expression),
                    FilterMode::RemoveTrue => lf.remove(filter_expression),
                };
            }

            // Flag and placeholder columns exist only for the filter above. A SELECT
            // projects them away afterwards, but a DELETE returns this frame as-is.
            placeholders.extend(bindings.into_iter().map(|(_, _, name)| name));
            lf = drop_subquery_placeholders(lf, placeholders);
        }
        Ok(lf)
    }

    /// Fail on an aggregate in `WHERE`, as Postgres does; a subquery's `WHERE` is not checked.
    fn reject_aggregate_in_where(&self, expr: &SQLExpr) -> PolarsResult<()> {
        if self.nesting > 0 {
            return Ok(());
        }
        match builtin_aggregate_call(self, expr) {
            Some(name) => polars_bail!(
                SQLSyntax: "aggregate functions are not allowed in WHERE (found `{}`); filter groups with HAVING, or compare with a subquery's aggregate",
                name
            ),
            None => Ok(()),
        }
    }

    /// Fail if parsing since `n_grouping_calls` were registered added a `GROUPING()` call.
    fn reject_grouping_in_where(&self, n_grouping_calls: usize) -> PolarsResult<()> {
        polars_ensure!(
            self.group_scope.grouping_calls.len() == n_grouping_calls,
            SQLSyntax: "GROUPING() is not allowed in the WHERE clause"
        );
        Ok(())
    }

    /// Parse a condition that yields one value independent of any input frame (a literal or
    /// elementwise operations over literals); `None` for any other condition.
    fn input_independent_predicate(&mut self, expr: &SQLExpr) -> PolarsResult<Option<Expr>> {
        if expr_references_any_column(expr) || expr_contains_subquery(expr) {
            return Ok(None);
        }
        let predicate = parse_sql_expr(expr, self, None)?;
        let independent = predicate
            .clone()
            .meta()
            .is_input_independent_scalar()
            .unwrap_or(false);
        Ok(independent.then_some(predicate))
    }

    /// The key pairs of a join condition made only of `IS NOT DISTINCT FROM` comparisons that
    /// each give a join key pair, which join like `=` keys with nulls equal. `None` for any
    /// other condition.
    fn nulls_equal_join_keys(
        &mut self,
        expr: &SQLExpr,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
    ) -> Option<(Vec<Expr>, Vec<Expr>)> {
        if expr_contains_subquery(expr) || contains_random(expr, false) {
            return None;
        }
        let eq_conditions = flatten_and_conditions(expr)
            .into_iter()
            .map(|cond| match cond {
                SQLExpr::IsNotDistinctFrom(left, right) => Some(SQLExpr::BinaryOp {
                    left: left.clone(),
                    op: SQLBinaryOperator::Eq,
                    right: right.clone(),
                }),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let eq_expr = combine_conditions(eq_conditions, SQLBinaryOperator::And)?;
        let (left_on, right_on, predicates) =
            process_join_constraint(&JoinConstraint::On(eq_expr), tbl_left, tbl_right, self)
                .ok()?;
        predicates.is_empty().then_some((left_on, right_on))
    }

    /// Join `tbl_left` with `tbl_right`. With `keep_right` (`RIGHT SEMI` / `RIGHT ANTI`),
    /// `join_type` is a semi or anti join that keeps the rows of `tbl_right`.
    pub(super) fn process_join(
        &mut self,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
        constraint: &JoinConstraint,
        join_type: JoinType,
        keep_right: bool,
    ) -> PolarsResult<LazyFrame> {
        // Other joins evaluate the condition per part of the input.
        if let JoinConstraint::On(expr) = constraint
            && join_type != JoinType::Inner
            && contains_random(expr, false)
        {
            polars_bail!(SQLInterface: "RANDOM() in a JOIN condition is only supported for INNER JOIN")
        }
        if let JoinConstraint::On(expr) = constraint
            && expr_contains_subquery(expr)
        {
            // A correlated subquery in the condition is lowered to a column of the input it
            // reads, which then only lives for the join.
            if matches!(
                join_type,
                JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full
            ) && let Some((left, right, on)) =
                self.lower_join_on_subqueries(tbl_left, tbl_right, expr, &join_type)?
            {
                let lowered: Arc<[PlSmallStr]> = left
                    .schema
                    .iter_names()
                    .filter(|name| !tbl_left.schema.contains(name))
                    .chain(
                        right
                            .schema
                            .iter_names()
                            .filter(|name| !tbl_right.schema.contains(name)),
                    )
                    .cloned()
                    .collect();
                let joined =
                    self.process_join(&left, &right, &JoinConstraint::On(on), join_type, false)?;
                return Ok(joined.drop(Selector::ByName {
                    names: lowered,
                    strict: true,
                }));
            }
            return self
                .process_join_on_subqueries(tbl_left, tbl_right, expr, join_type, keep_right);
        }
        self.join_inputs(
            tbl_left,
            tbl_right,
            Some(constraint),
            (vec![], vec![]),
            join_type,
            keep_right,
        )
    }

    /// Join on `constraint` and on the key pairs `extra_keys`. Without either, every row
    /// pairs with every row.
    fn join_inputs(
        &mut self,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
        constraint: Option<&JoinConstraint>,
        extra_keys: (Vec<Expr>, Vec<Expr>),
        join_type: JoinType,
        keep_right: bool,
    ) -> PolarsResult<LazyFrame> {
        let mut nulls_equal = false;
        let (mut left_on, mut right_on, predicates) = match constraint {
            // A condition that reads no input (eg: `ON TRUE`, `ON 1 = 1`) pairs every row with
            // every row, or none: join on the condition itself as a boolean key (a null key
            // matches nothing, like an unknown condition).
            Some(JoinConstraint::On(expr))
                if let Some(predicate) = self.input_independent_predicate(expr)? =>
            {
                (
                    vec![strip_join_aliases(predicate).cast(DataType::Boolean)],
                    vec![lit(true)],
                    vec![],
                )
            },
            // Semi and anti joins reject conditions other than key pairs, so comparisons where
            // nulls compare equal (`IS NOT DISTINCT FROM`) become keys here; other joins leave
            // this to the optimizer. Extra keys would also get nulls equal, so there must be none.
            Some(JoinConstraint::On(expr))
                if join_type.is_semi_anti()
                    && extra_keys.0.is_empty()
                    && let Some((left_on, right_on)) =
                        self.nulls_equal_join_keys(expr, tbl_left, tbl_right) =>
            {
                nulls_equal = true;
                (left_on, right_on, vec![])
            },
            Some(constraint) => {
                let keys = process_join_constraint(constraint, tbl_left, tbl_right, self)?;
                for e in keys.0.iter().chain(&keys.1).chain(&keys.2) {
                    reject_unresolved_subquery(e, "JOIN ... ON")?;
                }
                keys
            },
            None => (vec![], vec![], vec![]),
        };
        left_on.extend(extra_keys.0);
        right_on.extend(extra_keys.1);
        let suffix = join_suffix(&tbl_right.name);
        // `RANDOM()` in an inner join condition draws a value per joined row, so it filters the
        // joined rows, and the other conditions still pick how the join runs.
        let (mut random_predicates, predicates): (Vec<Expr>, Vec<Expr>) = predicates
            .into_iter()
            .partition(|p| join_type == JoinType::Inner && has_expr(p, is_random));
        if join_type == JoinType::Inner
            && left_on
                .iter()
                .chain(&right_on)
                .any(|k| has_expr(k, is_random))
        {
            let keys = std::mem::take(&mut left_on)
                .into_iter()
                .zip(std::mem::take(&mut right_on));
            for (l, r) in keys {
                if has_expr(&l, is_random) || has_expr(&r, is_random) {
                    let r = suffix_conflicting_columns(r, tbl_left, tbl_right, &suffix);
                    random_predicates.push(l.eq(r));
                } else {
                    left_on.push(l);
                    right_on.push(r);
                }
            }
        }
        if left_on.is_empty() && predicates.is_empty() {
            left_on.push(lit(true));
            right_on.push(lit(true));
        }
        let (mut left_frame, mut right_frame) = (tbl_left.frame.clone(), tbl_right.frame.clone());
        let mut key_columns: Vec<PlSmallStr> = Vec::new();
        // Semi and anti joins only keep the left columns, so their key columns stay as they are.
        let coalesced =
            matches!(constraint, Some(JoinConstraint::Natural)) && !join_type.is_semi_anti();
        if predicates.is_empty() {
            let key_dtype = |key: &Expr, schema: &Schema| match key {
                Expr::Column(name) => schema.get(name).cloned(),
                key => key.to_field(schema).ok().map(|f| f.dtype),
            };
            for (l, r) in left_on.iter_mut().zip(right_on.iter_mut()) {
                let (Some(mut l_dtype), Some(mut r_dtype)) = (
                    key_dtype(l, &tbl_left.schema),
                    key_dtype(r, &tbl_right.schema),
                ) else {
                    continue;
                };
                let (mut l_cast, mut r_cast) = (l.clone(), r.clone());
                // The time zone of a coalesced key column is that of the input it comes from.
                if coalesced {
                    let (l_to, r_to) = match join_type {
                        JoinType::Full => align_time_zones(&[l_dtype.clone(), r_dtype.clone()])
                            .map(|dtypes| <[DataType; 2]>::try_from(dtypes).unwrap().into())
                            .unwrap_or_else(|| (l_dtype.clone(), r_dtype.clone())),
                        JoinType::Right => {
                            (with_time_zones_of(&l_dtype, &r_dtype), r_dtype.clone())
                        },
                        _ => (l_dtype.clone(), with_time_zones_of(&r_dtype, &l_dtype)),
                    };
                    l_cast = cast_time_zone(l_cast, &l_dtype, &l_to);
                    r_cast = cast_time_zone(r_cast, &r_dtype, &r_to);
                    (l_dtype, r_dtype) = (l_to, r_to);
                }
                if let Some(pair) =
                    sql_join_key_pair(l_cast.clone(), &l_dtype, r_cast.clone(), &r_dtype, true)
                {
                    (l_cast, r_cast) = pair;
                }
                if l_cast == *l && r_cast == *r {
                    continue;
                }
                // A coalesced key column takes the common type.
                if coalesced && let (Expr::Column(l_name), Expr::Column(r_name)) = (&*l, &*r) {
                    left_frame = left_frame.with_column(l_cast.alias(l_name.clone()));
                    right_frame = right_frame.with_column(r_cast.alias(r_name.clone()));
                } else {
                    (*l, *r) = (l_cast, r_cast);
                }
            }
            key_columns = distinct_key_names(
                &mut left_frame,
                &mut right_frame,
                &mut left_on,
                &mut right_on,
                &tbl_left.schema,
                &tbl_right.schema,
            );
        }
        let drop_key_columns = |lf: LazyFrame| match key_columns.is_empty() {
            true => lf,
            false => lf.drop(Selector::ByName {
                names: key_columns.clone().into(),
                strict: false,
            }),
        };
        if keep_right {
            polars_ensure!(
                predicates.is_empty(),
                InvalidOperation: "'{}' join is not supported with non-equi join conditions",
                join_type
            );
            return Ok(drop_key_columns(
                right_frame
                    .join_builder()
                    .with(left_frame)
                    .left_on(right_on)
                    .right_on(left_on)
                    .how(join_type)
                    .join_nulls(nulls_equal)
                    .finish()?,
            ));
        }
        let coalesce_type = if coalesced {
            JoinCoalesce::CoalesceColumns
        } else {
            JoinCoalesce::KeepColumns
        };
        // `join_where` and the filter on the joined rows resolve the right columns that the
        // left input also has under their suffixed names.
        let mut joined_schema = (*tbl_left.schema).clone();
        if !predicates.is_empty() || !random_predicates.is_empty() {
            for (name, dtype) in tbl_right.schema.iter() {
                let name = if tbl_left.schema.contains(name) {
                    format_pl_smallstr!("{name}{suffix}")
                } else {
                    name.clone()
                };
                joined_schema.with_column(name, dtype.clone());
            }
        }

        let joined = if predicates.is_empty() {
            // Equi-join: standard left_on/right_on path
            left_frame
                .join_builder()
                .with(right_frame)
                .left_on(left_on)
                .right_on(right_on)
                .how(join_type)
                .join_nulls(nulls_equal)
                .suffix(suffix)
                .coalesce(coalesce_type)
                .finish()?
        } else {
            // Non-equi conditions: convert to predicates for `join_where`.
            // Any equi-conditions become equality predicates with right-side
            // columns suffixed to match their merged-schema names.
            let mut all_predicates = predicates;
            for (l, r) in left_on.into_iter().zip(right_on) {
                let r_suffixed = suffix_conflicting_columns(r, tbl_left, tbl_right, &suffix);
                all_predicates.push(l.eq(r_suffixed));
            }
            let all_predicates: Vec<Expr> = all_predicates
                .into_iter()
                .map(|p| {
                    sql_join_where_predicate(
                        strip_join_aliases(p),
                        &tbl_left.schema,
                        &joined_schema,
                    )
                })
                .collect();
            left_frame
                .join_builder()
                .with(right_frame)
                .how(join_type)
                .suffix(suffix)
                .coalesce(coalesce_type)
                .join_where(all_predicates)
        };
        let random_predicates = random_predicates.into_iter().map(|p| {
            sql_join_where_predicate(strip_join_aliases(p), &tbl_left.schema, &joined_schema)
        });
        Ok(drop_key_columns(
            match random_predicates.reduce(Expr::and) {
                Some(predicate) => joined.filter(predicate),
                None => joined,
            },
        ))
    }

    /// Whether the relation `name` is the right input of a join; any other relation in
    /// scope is in the left input.
    pub(crate) fn is_right_relation(&self, name: &str, tbl_right: &TableInfo) -> bool {
        name == tbl_right.name
            || (!self.active_relations.iter().any(|r| r.key() == name)
                && name.eq_ignore_ascii_case(&tbl_right.name))
    }

    /// Whether the columns of the joined relation `name` can be found by name, which is not
    /// the case for the relations inside an aliased nested join.
    pub(crate) fn is_joined_relation(&self, name: &str, tbl_left: &TableInfo) -> bool {
        name == tbl_left.name
            || name.eq_ignore_ascii_case(&tbl_left.name)
            || matches!(get_ignoring_case(&self.joined_aliases, name), Ok(Some(_)))
    }

    /// Which input of a join the column `expr` reads: `Some(true)` for the left input,
    /// `Some(false)` for the right one, and `None` if it is not a column or is in both.
    pub(crate) fn column_join_input(
        &self,
        expr: &SQLExpr,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
    ) -> Option<bool> {
        let column_side = |name: &str| match (
            tbl_left.schema.contains(name),
            tbl_right.schema.contains(name),
        ) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        match expr {
            SQLExpr::Identifier(ident) => column_side(&ident.value),
            // A table qualifier takes precedence over a struct column of the same name.
            SQLExpr::CompoundIdentifier(idents) => match self.resolve_qualifier(idents) {
                Ok(Some((name, _))) => Some(!self.is_right_relation(&name, tbl_right)),
                Ok(None) => column_side(&idents[0].value),
                // An ambiguous qualifier is reported when the condition is parsed.
                Err(_) => None,
            },
            _ => None,
        }
    }

    /// Which inputs of a join `expr` reads, as `(reads_left, reads_right)`. A column found
    /// in both inputs counts for neither.
    pub(crate) fn join_inputs_read(
        &self,
        expr: &SQLExpr,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
    ) -> (bool, bool) {
        let (mut reads_left, mut reads_right) = (false, false);
        let _ = visit_expressions(expr, |e| {
            match self.column_join_input(e, tbl_left, tbl_right) {
                Some(true) => reads_left = true,
                Some(false) => reads_right = true,
                None => {},
            }
            ControlFlow::<()>::Continue(())
        });
        (reads_left, reads_right)
    }

    /// Join on an `ON` condition that holds subqueries. A conjunct whose own columns read
    /// one input is applied to that input first: as a filter if the join drops the rows it
    /// rejects, else as a flag column joined against `TRUE`. A conjunct whose subqueries
    /// read the other input, or read an input while its own columns read both, filters an
    /// inner join of the inputs instead (see `join_then_filter`); semi and anti joins
    /// reject it.
    fn process_join_on_subqueries(
        &mut self,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
        expr: &SQLExpr,
        join_type: JoinType,
        keep_right: bool,
    ) -> PolarsResult<LazyFrame> {
        // Whether the join drops the rows of an input that match no row of the other.
        let (filter_left, filter_right) = match (&join_type, keep_right) {
            (JoinType::Inner, _) => (true, true),
            (JoinType::Left, _) => (false, true),
            (JoinType::Right, _) => (true, false),
            #[cfg(feature = "semi_anti_join")]
            (JoinType::Semi, _) => (true, true),
            #[cfg(feature = "semi_anti_join")]
            (JoinType::Anti, false) => (false, true),
            #[cfg(feature = "semi_anti_join")]
            (JoinType::Anti, true) => (true, false),
            _ => (false, false),
        };
        let mut left = tbl_left.clone();
        let mut right = tbl_right.clone();
        let (mut left_on, mut right_on) = (vec![], vec![]);
        let mut flags = vec![];
        let mut residual = vec![];
        let can_defer = !keep_right
            && matches!(
                join_type,
                JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full
            );
        let mut deferred = vec![];
        for conjunct in flatten_and_conditions(expr) {
            if !expr_contains_subquery(conjunct) {
                residual.push(conjunct.clone());
                continue;
            }
            if can_defer && self.has_subquery_per_outer_row(conjunct) {
                deferred.push(conjunct.clone());
                continue;
            }
            let (subqueries_read_left, subqueries_read_right) = if can_defer {
                self.subqueries_join_inputs(conjunct, tbl_left, tbl_right)
                    .unwrap_or_default()
            } else {
                (false, false)
            };
            let is_left = match self.conjunct_join_inputs(conjunct, tbl_left, tbl_right) {
                JoinInputs::Left => true,
                JoinInputs::Right => false,
                JoinInputs::Neither => !filter_right && filter_left,
                inputs @ (JoinInputs::Both | JoinInputs::Unknown) => {
                    if subqueries_read_left || subqueries_read_right {
                        deferred.push(conjunct.clone());
                        continue;
                    }
                    // Its uncorrelated subqueries become columns of an input.
                    let lifted = if matches!(inputs, JoinInputs::Both)
                        && self.is_joined_rows_condition(conjunct, &left, &right)?
                    {
                        self.lift_uncorrelated_subqueries(
                            conjunct, &mut left, &mut right, &mut flags,
                        )?
                    } else {
                        None
                    };
                    residual.push(lifted.unwrap_or_else(|| conjunct.clone()));
                    continue;
                },
            };
            if if is_left {
                subqueries_read_right
            } else {
                subqueries_read_left
            } {
                deferred.push(conjunct.clone());
                continue;
            }
            let (tbl, filter) = if is_left {
                (&mut left, filter_left)
            } else {
                (&mut right, filter_right)
            };
            // Planning the subqueries here also rejects those that read the other input.
            let mut condition =
                strip_join_aliases(parse_sql_expr(conjunct, self, Some(&tbl.schema))?);
            let placeholders;
            (tbl.frame, placeholders) = self.process_subqueries(
                tbl.frame.clone(),
                vec![&mut condition],
                SubqueryShape::Scalar,
            )?;
            let condition = condition.cast(DataType::Boolean);
            if filter {
                tbl.frame =
                    drop_subquery_placeholders(tbl.frame.clone().filter(condition), placeholders);
                continue;
            }
            let name = unique_column_name();
            tbl.frame = drop_subquery_placeholders(
                tbl.frame.clone().with_column(condition.alias(name.clone())),
                placeholders,
            );
            tbl.schema = self.get_frame_schema(&mut tbl.frame)?;
            let (own_keys, other_keys) = if is_left {
                (&mut left_on, &mut right_on)
            } else {
                (&mut right_on, &mut left_on)
            };
            own_keys.push(col(name.clone()));
            other_keys.push(lit(true));
            flags.push(name);
        }
        let residual = combine_conditions(residual, SQLBinaryOperator::And).map(JoinConstraint::On);
        let joined = match combine_conditions(deferred, SQLBinaryOperator::And) {
            Some(deferred) => self.join_then_filter(
                &left,
                &right,
                residual.as_ref(),
                (left_on, right_on),
                &deferred,
                join_type,
            )?,
            None => self.join_inputs(
                &left,
                &right,
                residual.as_ref(),
                (left_on, right_on),
                join_type,
                keep_right,
            )?,
        };
        Ok(if flags.is_empty() {
            joined
        } else {
            joined.drop(Selector::ByName {
                names: flags.into(),
                strict: false,
            })
        })
    }

    /// Join `left` with `right` on `constraint` and `keys`, keeping only the pairs of rows
    /// that satisfy `condition`, whose subqueries may read both inputs. The condition
    /// filters an inner join of the inputs like a WHERE clause. An outer join then joins
    /// the pairs that pass back to its inputs by row index.
    fn join_then_filter(
        &mut self,
        left: &TableInfo,
        right: &TableInfo,
        constraint: Option<&JoinConstraint>,
        keys: (Vec<Expr>, Vec<Expr>),
        condition: &SQLExpr,
        join_type: JoinType,
    ) -> PolarsResult<LazyFrame> {
        if join_type == JoinType::Inner {
            return self.filtered_inner_join(left, right, constraint, keys, condition);
        }
        // Not a `_POLARS_TMP` name, which a join with a literal key drops.
        let prefix = format_pl_smallstr!("{CORRELATED_COL_PREFIX}{}_", unique_column_name());
        let left_index = format_pl_smallstr!("{prefix}left");
        let right_index = format_pl_smallstr!("{prefix}right");
        let pair_index = format_pl_smallstr!("{prefix}pair");
        let mut row_indexed = |tbl: &TableInfo, name: &PlSmallStr| -> PolarsResult<TableInfo> {
            let mut frame = row_indexed_once(tbl.frame.clone(), name.clone());
            let schema = self.get_frame_schema(&mut frame)?;
            Ok(TableInfo {
                frame,
                schema,
                ..tbl.clone()
            })
        };
        let left = row_indexed(left, &left_index)?;
        let right = row_indexed(right, &right_index)?;
        let pairs = self
            .filtered_inner_join(&left, &right, constraint, keys, condition)?
            .select([
                col(left_index.clone()),
                col(right_index.clone()).alias(pair_index.clone()),
            ]);
        // Each left row with the right rows it pairs with: only the paired left rows for a
        // right join, else every left row, with a null pair index if it has no pair.
        let mut paired = left
            .frame
            .clone()
            .join_builder()
            .with(pairs)
            .on([col(left_index.clone())])
            .how(if join_type == JoinType::Right {
                JoinType::Inner
            } else {
                JoinType::Left
            })
            .coalesce(JoinCoalesce::CoalesceColumns)
            .finish()?;
        let paired = TableInfo {
            schema: self.get_frame_schema(&mut paired)?,
            frame: paired,
            ..left
        };
        let joined = self.join_inputs(
            &paired,
            &right,
            None,
            (
                vec![col(pair_index.clone())],
                vec![col(right_index.clone())],
            ),
            join_type,
            false,
        )?;
        Ok(joined.drop(Selector::ByName {
            names: [left_index, pair_index, right_index].into(),
            strict: true,
        }))
    }

    /// Inner join `left` with `right` on `constraint` and `keys`, then filter on
    /// `condition` like a WHERE clause over the joined relations.
    fn filtered_inner_join(
        &mut self,
        left: &TableInfo,
        right: &TableInfo,
        constraint: Option<&JoinConstraint>,
        keys: (Vec<Expr>, Vec<Expr>),
        condition: &SQLExpr,
    ) -> PolarsResult<LazyFrame> {
        let mut joined = self.join_inputs(left, right, constraint, keys, JoinType::Inner, false)?;
        let mut schema = self.get_frame_schema(&mut joined)?;
        // Resolves the right columns that the join renamed.
        self.record_joined_aliases(&right.name, &[], &left.schema, &right.schema, &schema)?;
        // An unqualified column of both inputs is ambiguous, also in the subqueries.
        check_for_ambiguous_column_refs(
            condition,
            &self.joined_aliases,
            &left.name,
            &self.join_using_cols,
            &self.active_relations,
            &schema,
        )?;
        let join_base = self.join_base.replace(JoinBase {
            table_name: left.name.to_string(),
            using_cols: self.join_using_cols.clone(),
        });
        let columns: Vec<Expr> = schema.iter_names().cloned().map(col).collect();
        let filtered = self.filter_on_where(
            joined,
            &mut schema,
            Some(condition),
            &mut SubqueryBindings::new(),
            None,
        );
        self.join_base = join_base;
        Ok(filtered?.select(columns))
    }

    /// Which inputs of a join the conjunct `expr` reads, leaving out the inside of its
    /// subqueries. `Unknown` if a column is in neither input or, unqualified, in both.
    fn conjunct_join_inputs(
        &self,
        expr: &SQLExpr,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
    ) -> JoinInputs {
        struct Reads<'a> {
            ctx: &'a SQLContext,
            left: &'a TableInfo,
            right: &'a TableInfo,
            subquery_depth: usize,
            reads_left: bool,
            reads_right: bool,
            unknown: bool,
        }

        impl Reads<'_> {
            fn column(&mut self, name: &str) {
                match (
                    self.left.schema.contains(name),
                    self.right.schema.contains(name),
                ) {
                    (true, false) => self.reads_left = true,
                    (false, true) => self.reads_right = true,
                    _ => self.unknown = true,
                }
            }
        }

        impl sqlparser::ast::Visitor for Reads<'_> {
            type Break = ();

            fn pre_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
                self.subquery_depth += 1;
                ControlFlow::Continue(())
            }

            fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
                self.subquery_depth -= 1;
                ControlFlow::Continue(())
            }

            fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
                if self.subquery_depth > 0 {
                    return ControlFlow::Continue(());
                }
                match expr {
                    SQLExpr::Identifier(ident) => self.column(&ident.value),
                    SQLExpr::CompoundIdentifier(idents) => match self.ctx.resolve_qualifier(idents)
                    {
                        Ok(Some((name, _))) => match (
                            self.left.relations.contains(&name),
                            self.right.relations.contains(&name),
                        ) {
                            (true, false) => self.reads_left = true,
                            (false, true) => self.reads_right = true,
                            _ => self.unknown = true,
                        },
                        Ok(None) => self.column(&idents[0].value),
                        Err(_) => self.unknown = true,
                    },
                    _ => {},
                }
                ControlFlow::Continue(())
            }
        }

        let mut reads = Reads {
            ctx: self,
            left: tbl_left,
            right: tbl_right,
            subquery_depth: 0,
            reads_left: false,
            reads_right: false,
            unknown: false,
        };
        let _ = dyn_visit::visit(expr, &mut reads);
        match (reads.unknown, reads.reads_left, reads.reads_right) {
            (true, _, _) => JoinInputs::Unknown,
            (false, true, true) => JoinInputs::Both,
            (false, true, false) => JoinInputs::Left,
            (false, false, true) => JoinInputs::Right,
            (false, false, false) => JoinInputs::Neither,
        }
    }

    /// Whether the condition `expr`, which reads both inputs of a join, can be planned on
    /// their joined rows: each qualifier names a visible relation, and it has no aggregate or
    /// window call outside its subqueries. Raises on an ambiguous column.
    fn is_joined_rows_condition(
        &self,
        expr: &SQLExpr,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
    ) -> PolarsResult<bool> {
        struct Check<'a> {
            ctx: &'a SQLContext,
            subquery_depth: usize,
        }

        impl sqlparser::ast::Visitor for Check<'_> {
            type Break = ();

            fn pre_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
                self.subquery_depth += 1;
                ControlFlow::Continue(())
            }

            fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
                self.subquery_depth -= 1;
                ControlFlow::Continue(())
            }

            fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
                if self.subquery_depth > 0 {
                    return ControlFlow::Continue(());
                }
                let is_valid = match expr {
                    // Not a struct field, such as `s.f` for a struct column `s`.
                    SQLExpr::CompoundIdentifier(idents) => {
                        matches!(self.ctx.resolve_qualifier(idents), Ok(Some(_)))
                    },
                    // A user-defined function may be an aggregate.
                    SQLExpr::Function(function) => {
                        function.over.is_none()
                            && !PolarsSQLFunctions::try_from_sql(function, self.ctx).is_ok_and(
                                |f| {
                                    f.is_builtin_aggregate()
                                        || matches!(f, PolarsSQLFunctions::Udf(_))
                                },
                            )
                    },
                    _ => true,
                };
                if is_valid {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            }
        }

        let mut check = Check {
            ctx: self,
            subquery_depth: 0,
        };
        if self
            .subqueries_join_inputs(expr, tbl_left, tbl_right)
            .is_none()
            || dyn_visit::visit(expr, &mut check).is_break()
        {
            return Ok(false);
        }
        // `check` passed qualified columns only, so no struct path needs the joined schema.
        check_for_ambiguous_column_refs(
            expr,
            &self.joined_aliases,
            &tbl_left.name,
            &self.join_using_cols,
            &self.active_relations,
            &tbl_left.schema,
        )?;
        Ok(true)
    }

    /// Plan the scalar and `EXISTS` subqueries of `conjunct`, a condition that reads both inputs
    /// of a join, as columns of the input that the comparison operand holding them reads (else
    /// the left input), and return the condition reading those columns, whose names are
    /// added to `columns`. `None` if it has a correlated or another kind of subquery.
    fn lift_uncorrelated_subqueries(
        &mut self,
        conjunct: &SQLExpr,
        left: &mut TableInfo,
        right: &mut TableInfo,
        columns: &mut Vec<PlSmallStr>,
    ) -> PolarsResult<Option<SQLExpr>> {
        struct Lift {
            subquery_depth: usize,
            subqueries: Vec<(PlSmallStr, SQLExpr)>,
        }

        impl VisitorMut for Lift {
            type Break = ();

            fn pre_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
                self.subquery_depth += 1;
                ControlFlow::Continue(())
            }

            fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
                self.subquery_depth -= 1;
                ControlFlow::Continue(())
            }

            fn pre_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
                // A subquery operand of ANY/ALL is a set, not a value.
                if self.subquery_depth == 0
                    && matches!(expr, SQLExpr::AnyOp { .. } | SQLExpr::AllOp { .. })
                {
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            }

            fn post_visit_expr(&mut self, expr: &mut SQLExpr) -> ControlFlow<()> {
                if self.subquery_depth == 0
                    && matches!(expr, SQLExpr::Subquery(_) | SQLExpr::Exists { .. })
                {
                    let name =
                        format_pl_smallstr!("{CORRELATED_COL_PREFIX}{}", unique_column_name());
                    let column = SQLExpr::Identifier(Ident::with_quote('"', name.as_str()));
                    self.subqueries
                        .push((name, std::mem::replace(expr, column)));
                }
                ControlFlow::Continue(())
            }
        }

        let mut lifted = conjunct.clone();
        // The subqueries of each operand of a comparison go to the input it reads.
        let operands = match &mut lifted {
            SQLExpr::BinaryOp {
                left: lhs,
                right: rhs,
                ..
            } => vec![&mut **lhs, &mut **rhs],
            expr => vec![expr],
        };
        let (mut left_subqueries, mut right_subqueries) = (vec![], vec![]);
        for operand in operands {
            let on_right = matches!(
                self.conjunct_join_inputs(operand, left, right),
                JoinInputs::Right
            );
            let mut lift = Lift {
                subquery_depth: 0,
                subqueries: vec![],
            };
            if dyn_visit::visit_mut(operand, &mut lift).is_break() {
                return Ok(None);
            }
            if on_right {
                right_subqueries.extend(lift.subqueries);
            } else {
                left_subqueries.extend(lift.subqueries);
            }
        }
        if expr_contains_subquery(&lifted)
            || left_subqueries
                .iter()
                .chain(&right_subqueries)
                .any(|(_, subquery)| {
                    matches!(
                        subquery,
                        SQLExpr::Subquery(query) | SQLExpr::Exists { subquery: query, .. }
                            if is_correlated_subquery(query, self.catalog_spellings())
                    )
                })
        {
            return Ok(None);
        }
        self.add_subquery_columns(left, left_subqueries, columns)?;
        self.add_subquery_columns(right, right_subqueries, columns)?;
        Ok(Some(lifted))
    }

    /// Add the values of the uncorrelated `subqueries` to `tbl` as the columns they
    /// name, and those names to `columns`.
    fn add_subquery_columns(
        &mut self,
        tbl: &mut TableInfo,
        subqueries: Vec<(PlSmallStr, SQLExpr)>,
        columns: &mut Vec<PlSmallStr>,
    ) -> PolarsResult<()> {
        if subqueries.is_empty() {
            return Ok(());
        }
        let mut values = subqueries
            .iter()
            .map(|(_, subquery)| parse_sql_expr(subquery, self, Some(&tbl.schema)))
            .collect::<PolarsResult<Vec<_>>>()?;
        let (frame, placeholders) = self.process_subqueries(
            tbl.frame.clone(),
            values.iter_mut().collect(),
            SubqueryShape::Broadcast,
        )?;
        let values: Vec<Expr> = values
            .into_iter()
            .zip(&subqueries)
            .map(|(value, (name, _))| value.alias(name.clone()))
            .collect();
        tbl.frame = drop_subquery_placeholders(frame.with_columns(values), placeholders);
        tbl.schema = self.get_frame_schema(&mut tbl.frame)?;
        columns.extend(subqueries.into_iter().map(|(name, _)| name));
        Ok(())
    }

    /// Which input an `ASOF JOIN` match operand reads: `Some(true)` for the left input,
    /// `Some(false)` for the right one, and `None` if all its columns are in both.
    #[cfg(feature = "asof_join")]
    fn asof_operand_is_left(
        &self,
        expr: &SQLExpr,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
    ) -> PolarsResult<Option<bool>> {
        let (reads_left, reads_right) = self.join_inputs_read(expr, tbl_left, tbl_right);
        polars_ensure!(
            !(reads_left && reads_right),
            SQLSyntax: "ASOF JOIN MATCH_CONDITION operand {} reads both tables", expr
        );
        Ok(match (reads_left, reads_right) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        })
    }

    /// `ASOF JOIN r MATCH_CONDITION (l.t >= r.t) [ON l.k = r.k AND ... | USING (k, ...)]`.
    ///
    /// Every left row is kept, paired with the closest right row that satisfies the match
    /// condition and has equal keys, or with nulls if there is none.
    #[cfg(feature = "asof_join")]
    fn process_asof_join(
        &mut self,
        tbl_left: &TableInfo,
        tbl_right: &TableInfo,
        match_condition: &SQLExpr,
        constraint: &JoinConstraint,
    ) -> PolarsResult<LazyFrame> {
        let mut condition = match_condition;
        while let SQLExpr::Nested(inner) = condition {
            condition = inner;
        }
        let SQLExpr::BinaryOp { left, op, right } = condition else {
            polars_bail!(
                SQLSyntax: "ASOF JOIN MATCH_CONDITION must be a single `>=`, `>`, `<=` or `<` comparison, found {}",
                match_condition
            )
        };
        polars_ensure!(
            matches!(
                op,
                SQLBinaryOperator::GtEq
                    | SQLBinaryOperator::Gt
                    | SQLBinaryOperator::LtEq
                    | SQLBinaryOperator::Lt
            ),
            SQLSyntax: "ASOF JOIN MATCH_CONDITION must be a single `>=`, `>`, `<=` or `<` comparison, found {}",
            match_condition
        );
        polars_ensure!(
            expr_references_any_column(left) && expr_references_any_column(right),
            SQLSyntax: "ASOF JOIN MATCH_CONDITION must compare a column of each table, found {}",
            match_condition
        );
        let left_is_left = match (
            self.asof_operand_is_left(left, tbl_left, tbl_right)?,
            self.asof_operand_is_left(right, tbl_left, tbl_right)?,
        ) {
            (Some(l), Some(r)) if l != r => l,
            (Some(l), None) => l,
            (None, Some(r)) => !r,
            (Some(_), Some(_)) => polars_bail!(
                SQLSyntax: "ASOF JOIN MATCH_CONDITION must compare a column of each table, found {}",
                match_condition
            ),
            (None, None) => polars_bail!(
                SQLSyntax: "ASOF JOIN MATCH_CONDITION is ambiguous, qualify its columns with their table name: {}",
                match_condition
            ),
        };
        let swapped = !left_is_left;
        let (left_operand, right_operand) = if swapped {
            (right, left)
        } else {
            (left, right)
        };
        let left_on =
            strip_join_aliases(parse_sql_expr(left_operand, self, Some(&tbl_left.schema))?);
        let right_on = strip_join_aliases(parse_sql_expr(
            right_operand,
            self,
            Some(&tbl_right.schema),
        )?);
        let (strategy, allow_eq) = match (op, swapped) {
            (SQLBinaryOperator::GtEq, false) | (SQLBinaryOperator::LtEq, true) => {
                (AsofStrategy::Backward, true)
            },
            (SQLBinaryOperator::Gt, false) | (SQLBinaryOperator::Lt, true) => {
                (AsofStrategy::Backward, false)
            },
            (SQLBinaryOperator::LtEq, false) | (SQLBinaryOperator::GtEq, true) => {
                (AsofStrategy::Forward, true)
            },
            _ => (AsofStrategy::Forward, false),
        };

        let (left_by, right_by) = match constraint {
            JoinConstraint::None => (vec![], vec![]),
            _ => {
                let (left_by, right_by, predicates) =
                    process_join_constraint(constraint, tbl_left, tbl_right, self)?;
                polars_ensure!(
                    predicates.is_empty(),
                    SQLSyntax: "ASOF JOIN only supports `=` conditions in ON; the inequality goes in MATCH_CONDITION"
                );
                (left_by, right_by)
            },
        };
        for e in [&left_on, &right_on]
            .into_iter()
            .chain(&left_by)
            .chain(&right_by)
        {
            reject_unresolved_subquery(e, "ASOF JOIN")?;
        }

        let to_supertype = |l: Expr, r: Expr| -> PolarsResult<(Expr, Expr)> {
            let l_dtype = l.to_field(&tbl_left.schema)?.dtype;
            let r_dtype = r.to_field(&tbl_right.schema)?.dtype;
            asof_key_pair(l, &l_dtype, r, &r_dtype)
        };

        // `by` keys are column names, so each key pair is computed into a temporary column
        // that is dropped after the join.
        let mut left = tbl_left.frame.clone();
        let mut right = tbl_right.frame.clone();
        let mut by_names = Vec::with_capacity(left_by.len());
        for (l, r) in left_by.into_iter().zip(right_by) {
            let (l, r) = to_supertype(l, r)?;
            let name = loop {
                let name = unique_column_name();
                if !tbl_left.schema.contains(&name) && !tbl_right.schema.contains(&name) {
                    break name;
                }
            };
            left = left.with_column(l.alias(name.clone()));
            right = right.with_column(r.alias(name.clone()));
            by_names.push(name);
        }

        // Both inputs must be sorted on the match key.
        let (left_on, right_on) = to_supertype(left_on, right_on)?;
        let left = left.sort_by_exprs([left_on.clone()], SortMultipleOptions::default());
        let right = right.sort_by_exprs([right_on.clone()], SortMultipleOptions::default());

        let has_by = !by_names.is_empty();
        let joined = left
            .join_builder()
            .with(right)
            .left_on([left_on])
            .right_on([right_on])
            .how(JoinType::AsOf(Box::new(AsOfOptions {
                strategy,
                tolerance: None,
                tolerance_str: None,
                left_by: has_by.then(|| by_names.clone()),
                right_by: has_by.then(|| by_names.clone()),
                allow_eq,
                check_sortedness: false,
            })))
            .suffix(join_suffix(&tbl_right.name))
            .coalesce(JoinCoalesce::KeepColumns)
            .finish()?;
        Ok(if has_by {
            joined.drop(Selector::ByName {
                names: Arc::from(by_names),
                strict: true,
            })
        } else {
            joined
        })
    }

    /// Process implicit (comma-separated) joins from `FROM t1, t2, ...` syntax.
    ///
    /// Extracts join predicates from the WHERE clause, joining each additional table with
    /// either an INNER JOIN (cross-table predicates found) or a CROSS JOIN (no predicates).
    /// Tables are joined in the order they become connectable rather than source order.
    /// Returns the residual WHERE conditions not consumed as join predicates, and the
    /// columns of the joined frame in FROM order.
    fn process_implicit_joins(
        &mut self,
        lf: &mut LazyFrame,
        from: &[TableWithJoins],
        where_clause: &Option<SQLExpr>,
    ) -> PolarsResult<(Option<SQLExpr>, Vec<PlSmallStr>)> {
        let first = from.first().unwrap();
        let mut remaining_where = where_clause.clone();
        let mut joined_table_names: Vec<String> = kept_factors(first)
            .into_iter()
            .filter_map(get_table_name)
            .collect();
        // Resolving is `&mut self`, so all relations must be resolved up-front rather than
        // mid-probe while picking a join order below. A derived table that fails to resolve
        // may read the relations before it; it is joined as a LATERAL join after them.
        let mut pending = Vec::with_capacity(from.len() - 1);
        for (index, tbl_expr) in from.iter().enumerate().skip(1) {
            let r_name = kept_factors(tbl_expr)
                .into_iter()
                .next()
                .and_then(get_table_name)
                .unwrap_or_default();
            polars_ensure!(
                !r_name.is_empty(),
                SQLInterface: "implicit joins require named tables; please provide an alias"
            );
            let right = match self.execute_from_statement(tbl_expr) {
                Ok(mut rf) => {
                    let right_schema = self.get_frame_schema(&mut rf)?;
                    Ok((rf, right_schema))
                },
                Err(err)
                    if tbl_expr.joins.is_empty()
                        && (matches!(tbl_expr.relation, TableFactor::Derived { .. })
                            || series_call(&tbl_expr.relation).is_some()) =>
                {
                    Err(err)
                },
                Err(err) => return Err(err),
            };
            pending.push((tbl_expr, right, r_name, index));
        }

        let mut item_columns: Vec<(usize, Vec<PlSmallStr>)> = Vec::with_capacity(pending.len() + 1);
        item_columns.push((
            0,
            self.get_frame_schema(lf)?.iter_names().cloned().collect(),
        ));

        // Each round takes the first pending relation with a join predicate against the
        // tables joined so far; relations with no predicate yet are deferred. Genuinely
        // disconnected relations fall through to a cross join, in source order. A LATERAL
        // join waits for the relations before it.
        while !pending.is_empty() {
            let mut left_schema = self.get_frame_schema(lf)?;
            let columns_before = left_schema.clone();
            // Relations each pending entry brings into scope.
            let pending_relations: Vec<Vec<String>> = pending
                .iter()
                .map(|(tbl_expr, ..)| {
                    declared_relations(std::slice::from_ref(*tbl_expr), &self.catalog_spellings)
                        .iter()
                        .map(RelationName::key)
                        .collect()
                })
                .collect();
            let deferred_tables = |skip: usize| -> Vec<String> {
                pending_relations
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != skip)
                    .flat_map(|(_, names)| names.iter().cloned())
                    .collect()
            };
            let resolved = pending
                .iter()
                .position(|(_, right, ..)| right.is_err())
                .unwrap_or(pending.len());
            let next = (0..resolved)
                .find(|&i| {
                    let (_, Ok((_, right_schema)), r_name, _) = &pending[i] else {
                        unreachable!()
                    };
                    extract_join_predicates(
                        &remaining_where,
                        &joined_table_names,
                        r_name,
                        &deferred_tables(i),
                        &self.active_relations,
                        &left_schema,
                        right_schema,
                    )
                    .0
                    .is_some()
                })
                .unwrap_or(0);
            let deferred = deferred_tables(next);
            let (tbl_expr, right, r_name, index) = pending.remove(next);
            let mut lateral_keys = None;
            let (rf, right_schema) = match right {
                Ok(right) => right,
                Err(err) => {
                    // It only sees the relations before it, which are all joined.
                    let scope = std::mem::replace(
                        &mut self.active_relations,
                        declared_relations(&from[..=index], &self.catalog_spellings),
                    );
                    let lateral = self.lateral_join(
                        &tbl_expr.relation,
                        &JoinOperator::CrossJoin(JoinConstraint::None),
                        lf,
                    );
                    self.active_relations = scope;
                    let Some(lateral) = lateral else {
                        return Err(err);
                    };
                    *lf = lateral.left;
                    left_schema = self.get_frame_schema(lf)?;
                    let JoinOperator::Inner(JoinConstraint::On(key_condition)) =
                        lateral.join_operator
                    else {
                        unreachable!()
                    };
                    lateral_keys = Some((lateral.keys, key_condition));
                    let mut rf = lateral.right;
                    let right_schema = self.get_frame_schema(&mut rf)?;
                    (rf, right_schema)
                },
            };
            let (join_expr, residual) = extract_join_predicates(
                &remaining_where,
                &joined_table_names,
                &r_name,
                &deferred,
                &self.active_relations,
                &left_schema,
                &right_schema,
            );
            let join_expr = match (join_expr, &lateral_keys) {
                (Some(join_expr), Some((_, key_condition))) => Some(SQLExpr::BinaryOp {
                    left: Box::new(join_expr),
                    op: SQLBinaryOperator::And,
                    right: Box::new(key_condition.clone()),
                }),
                (None, Some((_, key_condition))) => Some(key_condition.clone()),
                (join_expr, None) => join_expr,
            };

            *lf = if let Some(on_expr) = join_expr {
                self.process_join(
                    &TableInfo {
                        frame: lf.clone(),
                        name: PlSmallStr::from_str(
                            &joined_table_names.first().cloned().unwrap_or_default(),
                        ),
                        schema: left_schema.clone(),
                        relations: joined_table_names.clone(),
                    },
                    &TableInfo {
                        frame: rf,
                        name: PlSmallStr::from_str(&r_name),
                        schema: right_schema.clone(),
                        relations: kept_factors(tbl_expr)
                            .into_iter()
                            .filter_map(get_table_name)
                            .collect(),
                    },
                    &JoinConstraint::On(on_expr),
                    JoinType::Inner,
                    false,
                )?
            } else {
                lf.clone().cross_join(rf, Some(join_suffix(&r_name)))
            };
            if let Some((keys, _)) = lateral_keys {
                *lf = lf.clone().drop(Selector::ByName {
                    names: keys.into(),
                    strict: false,
                });
            }
            remaining_where = residual;

            let joined_schema = self.get_frame_schema(lf)?;
            item_columns.push((
                index,
                joined_schema
                    .iter_names()
                    .filter(|name| !columns_before.contains(name))
                    .cloned()
                    .collect(),
            ));
            self.record_joined_aliases(
                &r_name,
                &pending_relations[next],
                &left_schema,
                &right_schema,
                &joined_schema,
            )?;
            joined_table_names.extend(
                kept_factors(tbl_expr)
                    .into_iter()
                    .filter_map(get_table_name),
            );
        }

        item_columns.sort_by_key(|(index, _)| *index);
        let from_order = item_columns
            .into_iter()
            .flat_map(|(_, names)| names)
            .collect();
        Ok((remaining_where, from_order))
    }

    /// Resolve `Expr::SubPlan` nodes in `exprs` into columns of `lf`, returning the updated
    /// frame together with the set of placeholder column names the subqueries were bound to.
    ///
    /// `shape` selects how the placeholder is referenced; see [`SubqueryShape`].
    pub(crate) fn process_subqueries(
        &mut self,
        lf: LazyFrame,
        exprs: Vec<&mut Expr>,
        shape: SubqueryShape,
    ) -> PolarsResult<(LazyFrame, PlHashSet<PlSmallStr>)> {
        let mut subplans = vec![];
        let mut subplan_names = PlHashSet::new();

        for e in exprs {
            *e = e.clone().try_map_expr(|e| {
                if let Expr::SubPlan(lp, names) = e {
                    assert_eq!(
                        names.len(),
                        1,
                        "multiple columns in subqueries not yet supported"
                    );

                    let select_expr = names[0].1.clone();
                    let mut lf = LazyFrame::from((**lp).clone());
                    let schema = self.get_frame_schema(&mut lf)?;
                    polars_ensure!(schema.len() == 1,  SQLSyntax: "SQL subquery returns more than one column");
                    let lf = lf.select([select_expr.clone()]);

                    // A window lowering can repeat a subquery, as in `SUM((SELECT 1)) OVER ()`.
                    if subplan_names.insert(names[0].0.clone()) {
                        self.group_scope
                            .subquery_plans
                            .insert(names[0].0.clone(), lf.clone());
                        subplans.push(lf);
                    }
                    let placeholder = Expr::Column(names[0].0.clone());
                    Ok(match shape {
                        SubqueryShape::Scalar => placeholder.first(),
                        SubqueryShape::Broadcast => placeholder,
                    })
                } else {
                    Ok(e)
                }
            })?;
        }

        if subplans.is_empty() {
            Ok((lf, subplan_names))
        } else {
            subplans.insert(0, lf);
            Ok((
                concat_lf_horizontal(
                    subplans,
                    HConcatOptions {
                        broadcast_unit_length: true,
                        ..Default::default()
                    },
                )?,
                subplan_names,
            ))
        }
    }

    fn describe_create_table(&mut self, stmt: &Statement) -> PolarsResult<ContextChange> {
        if let Statement::CreateTable(create_table) = stmt {
            self.validate_create_table(create_table, false)?;
            let CreateTable {
                if_not_exists,
                or_replace,
                temporary,
                name,
                query,
                columns,
                like,
                ..
            } = create_table;

            if *temporary {
                // A temporary table is always a registered table.
                let named = name_parts(name).and_then(|parts| self.catalogs.named_catalog(&parts));
                if let Some(catalog) = named {
                    polars_bail!(SQLInterface: "temporary tables cannot be created in catalog '{}'", catalog);
                }
            } else {
                // The caller creates catalog tables (see `catalog_statement`); here they are an error.
                self.catalog_create_target(name)?;
                self.ensure_not_catalog_table(name, "CREATE TABLE")?;
            }
            let tbl_name = object_name_to_string(name);
            let existing = self.registered_table_key(&tbl_name)?;
            if let Some(existing) = &existing {
                if *if_not_exists {
                    // `IF NOT EXISTS` leaves the existing table as it is.
                    return Ok(ContextChange::responding(
                        ContextEdit::Nothing,
                        df! { "Response" => [format!("CREATE TABLE {existing}")] }?.lazy(),
                    ));
                }
                polars_ensure!(
                    !self.views.read().unwrap().contains_key(existing),
                    SQLInterface: "'{}' is a view, not a table", existing
                );
                polars_ensure!(
                    *or_replace,
                    SQLInterface: "table '{}' already exists; use `CREATE OR REPLACE {}TABLE`, or `DROP TABLE` first",
                    existing, if *temporary { "TEMP " } else { "" }
                );
            }
            // A table matching ignoring case is replaced under its existing name.
            let tbl_name = existing.unwrap_or(tbl_name);
            let tbl_name = tbl_name.as_str();
            let lf = match (query, columns.is_empty(), like) {
                (Some(query), true, None) => {
                    // ----------------------------------------------------
                    // CREATE [OR REPLACE] [TEMP] TABLE [IF NOT EXISTS] <name> AS <query>
                    // ----------------------------------------------------
                    self.execute_query(query)?
                },
                (None, false, None) => {
                    // ----------------------------------------------------
                    // CREATE [OR REPLACE] [TEMP] TABLE [IF NOT EXISTS] <name> (<coldef>, ...)
                    // ----------------------------------------------------
                    let mut schema = Schema::with_capacity(columns.len());
                    for col in columns {
                        let col_name = col.name.value.as_str();
                        let dtype = map_sql_dtype_to_polars(&col.data_type)?;
                        schema.insert_at_index(schema.len(), col_name.into(), dtype)?;
                    }
                    DataFrame::empty_with_schema(&schema).lazy()
                },
                (None, true, Some(like_kind)) => {
                    // ----------------------------------------------------
                    // CREATE [OR REPLACE] [TEMP] TABLE [IF NOT EXISTS] <name> LIKE <table>
                    // ----------------------------------------------------
                    let like_name = match like_kind {
                        CreateTableLikeKind::Plain(like)
                        | CreateTableLikeKind::Parenthesized(like) => &like.name,
                    };
                    let like_table = object_name_to_string(like_name);
                    match self
                        .table_map
                        .read()
                        .unwrap()
                        .get_ignoring_case(&like_table)?
                    {
                        Some(table) => table.clone().clear(),
                        None => {
                            let catalog_table = name_parts(like_name)
                                .is_some_and(|parts| self.catalogs.resolve(&parts).is_some());
                            polars_ensure!(!catalog_table, SQLInterface: "`CREATE TABLE ... LIKE` is not supported for catalog tables");
                            polars_bail!(SQLInterface: "table given in LIKE does not exist: {}", like_table)
                        },
                    }
                },
                // No valid options provided
                (None, true, None) => {
                    polars_bail!(SQLInterface: "CREATE TABLE expected a query, column definitions, or LIKE clause")
                },
                // Mutually exclusive options
                _ => {
                    polars_bail!(
                        SQLInterface: "CREATE TABLE received mutually exclusive options:\nquery = {:?}\ncolumns = {:?}\nlike = {:?}",
                        query,
                        columns,
                        like,
                    )
                },
            };
            let response = df! { "Response" => [format!("CREATE TABLE {tbl_name}")] }?.lazy();
            Ok(ContextChange::responding(
                ContextEdit::Table(TableEdit::Set {
                    key: tbl_name.to_owned(),
                    plan: Box::new(lf),
                    compute: false,
                    target: Target::New {
                        or_replace: *or_replace,
                        if_not_exists: *if_not_exists,
                    },
                }),
                response,
            ))
        } else {
            unreachable!()
        }
    }

    pub(crate) fn get_table(
        &mut self,
        relation: &TableFactor,
    ) -> PolarsResult<(String, LazyFrame)> {
        if let Some((factor, _)) = &self.planned_from_item
            && factor == relation
        {
            return Ok(self.planned_from_item.take().unwrap().1);
        }
        if let Some(name) = get_table_name(relation) {
            self.from_item_frames.remove(&name);
        }
        match relation {
            TableFactor::Table {
                name, alias, args, ..
            } => {
                self.validate_table_factor(relation)?;
                if let Some(args) = args {
                    return self.execute_table_function(name, alias, &args.args);
                }
                if let Some(from_item) = self.read_quoted_path(name)? {
                    return self.table_function_item(from_item, alias);
                }
                // A qualified name (`schema.table`) is looked up as a whole, among CTEs,
                // registered tables, views and catalog tables: the alias of another FROM item is
                // not a table.
                let (tbl_name, lf) = self.get_named_table(name)?;
                let is_columns_table = is_information_schema_columns(&tbl_name);
                let name = match alias {
                    Some(alias) => {
                        self.table_aliases
                            .insert(alias.name.value.clone(), tbl_name);
                        alias.name.value.clone()
                    },
                    None => tbl_name,
                };
                // Qualified columns read the frame from here, as no table holds it.
                if is_columns_table {
                    self.from_item_frames.insert(name.clone(), lf.clone());
                }
                Ok((name, lf))
            },
            // A LATERAL derived table that reads the relations before it fails here, and the
            // join plans it (see `lateral_join`).
            TableFactor::Derived {
                lateral: _,
                subquery,
                alias,
                sample,
            } => {
                polars_ensure!(sample.is_none(), SQLInterface: "table `SAMPLE` clause is not supported");

                // Execute the subquery in isolation so that outer join state
                // doesn't leak into it and cause spurious ambiguous-column errors
                let strict = alias
                    .as_ref()
                    .is_some_and(|alias| alias.name.value.starts_with(NESTED_PREFIX));
                let lf = self.execute_isolated(|ctx| {
                    ctx.strict_relations |= strict;
                    ctx.execute_query(subquery)
                })?;
                self.derived_from_item(lf, alias.as_ref())
            },
            TableFactor::Pivot {
                table,
                aggregate_functions,
                value_column,
                value_source,
                default_on_null,
                alias,
            } => {
                polars_ensure!(
                    default_on_null.is_none(),
                    SQLInterface: "PIVOT does not support `DEFAULT ON NULL`"
                );
                let lf =
                    self.execute_pivot(table, aggregate_functions, value_column, value_source)?;
                self.derived_from_item(lf, alias.as_ref())
            },
            #[cfg(feature = "pivot")]
            TableFactor::Unpivot {
                table,
                value,
                name,
                columns,
                null_inclusion,
                alias,
            } => {
                let lf =
                    self.execute_unpivot(table, value, name, columns, null_inclusion.as_ref())?;
                self.derived_from_item(lf, alias.as_ref())
            },
            TableFactor::UNNEST {
                alias,
                array_exprs,
                with_offset,
                with_offset_alias: _,
                with_ordinality,
            } => {
                if let Some(alias) = alias {
                    let column_names: Vec<Option<PlSmallStr>> = alias
                        .columns
                        .iter()
                        .map(|c| {
                            if c.name.value.is_empty() {
                                None
                            } else {
                                Some(PlSmallStr::from_str(c.name.value.as_str()))
                            }
                        })
                        .collect();

                    let column_values: Vec<Series> = array_exprs
                        .iter()
                        .map(|arr| parse_sql_array(arr, self))
                        .collect::<Result<_, _>>()?;

                    polars_ensure!(!column_names.is_empty(),
                        SQLSyntax:
                        "UNNEST table alias must also declare column names, eg: {} (a,b,c)", alias.name.to_string()
                    );
                    // WITH ORDINALITY may name its column after those of the values
                    let column_names =
                        match *with_ordinality && column_names.len() == column_values.len() + 1 {
                            true => column_names[..column_values.len()].to_vec(),
                            false => column_names,
                        };
                    if column_names.len() != column_values.len() {
                        let n = column_values.len();
                        let plural = if n > 1 { "s" } else { "" };
                        let with_ordinality = match *with_ordinality {
                            true => format!(", or {} with the WITH ORDINALITY column", n + 1),
                            false => String::new(),
                        };
                        polars_bail!(
                            SQLSyntax:
                            "UNNEST table alias requires {} column name{}{}, found {}", n, plural, with_ordinality, column_names.len()
                        );
                    }
                    let column_series: Vec<Column> = column_values
                        .into_iter()
                        .zip(column_names)
                        .map(|(s, name)| {
                            if let Some(name) = name {
                                s.with_name(name)
                            } else {
                                s
                            }
                        })
                        .map(Column::from)
                        .collect();

                    let mut df = DataFrame::new_infer_height(column_series)?;
                    polars_ensure!(!*with_offset, SQLInterface: "UNNEST tables do not support WITH OFFSET; use WITH ORDINALITY");
                    if *with_ordinality {
                        let name = ordinality_name(alias, array_exprs.len());
                        polars_ensure!(
                            !df.schema().contains(&name),
                            SQLInterface: "the WITH ORDINALITY column '{}' is a column already; give it another name in the alias", name
                        );
                        let positions: Vec<i64> = (1..=df.height() as i64).collect();
                        df.with_column(Column::new(name, positions))?;
                    }
                    let lf = df.lazy();
                    let table_name = alias.name.value.clone();
                    self.from_item_frames.insert(table_name.clone(), lf.clone());
                    Ok((table_name, lf))
                } else {
                    polars_bail!(SQLSyntax: "UNNEST table must have an alias");
                }
            },
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                // Only an alias makes the parenthesized join a scope of its own; bare parens
                // just group, so their relation aliases stay visible to the enclosing query.
                match alias {
                    Some(alias) => {
                        let mut lf = self
                            .execute_isolated(|ctx| ctx.execute_from_statement(table_with_joins))?;
                        // The hidden columns go out of scope with its relations.
                        let hidden: Vec<PlSmallStr> = self
                            .get_frame_schema(&mut lf)?
                            .iter_names()
                            .filter(|name| is_hidden_from_column(name))
                            .cloned()
                            .collect();
                        if !hidden.is_empty() {
                            lf = lf.drop(Selector::ByName {
                                names: hidden.into(),
                                strict: true,
                            });
                        }
                        let lf = self.rename_columns_from_table_alias(lf, alias)?;
                        let name = alias.name.value.clone();
                        self.from_item_frames.insert(name.clone(), lf.clone());
                        Ok((name, lf))
                    },
                    None => Ok((
                        String::new(),
                        self.execute_from_statement(table_with_joins)?,
                    )),
                }
            },
            // Support bare table, optionally with an alias, for now
            _ => polars_bail!(SQLInterface: "not yet implemented: {}", relation),
        }
    }

    /// A FROM item computed from other relations, known by its alias, if any.
    fn derived_from_item(
        &mut self,
        lf: LazyFrame,
        alias: Option<&TableAlias>,
    ) -> PolarsResult<(String, LazyFrame)> {
        let Some(alias) = alias else {
            return Ok((String::new(), lf));
        };
        let lf = self.rename_columns_from_table_alias(lf, alias)?;
        let name = alias.name.value.clone();
        self.from_item_frames.insert(name.clone(), lf.clone());
        Ok((name, lf))
    }

    fn execute_table_function(
        &mut self,
        name: &ObjectName,
        alias: &Option<TableAlias>,
        args: &[FunctionArg],
    ) -> PolarsResult<(String, LazyFrame)> {
        let tbl_fn = object_name_to_string(name);
        let tbl_fn = tbl_fn.as_str();
        let read_fn = tbl_fn.parse::<PolarsTableFunctions>()?;
        let from_item = read_fn.execute(args, self)?;
        self.table_function_item(from_item, alias)
    }

    /// The FROM item of what a table function or a quoted path reads.
    fn table_function_item(
        &mut self,
        (tbl_name, mut lf): (String, LazyFrame),
        alias: &Option<TableAlias>,
    ) -> PolarsResult<(String, LazyFrame)> {
        let tbl_name = match alias {
            Some(alias) => {
                lf = self.rename_columns_from_table_alias(lf, alias)?;
                alias.name.value.clone()
            },
            None => tbl_name,
        };
        self.from_item_frames.insert(tbl_name.clone(), lf.clone());
        Ok((tbl_name, lf))
    }

    fn process_order_by(
        &mut self,
        lf: LazyFrame,
        order_by: &Option<OrderBy>,
        selected: Option<&[Expr]>,
        output_aliases: &OutputAliases,
    ) -> PolarsResult<LazyFrame> {
        let (lf, _) = self.process_order_by_and_distinct_on(
            lf,
            order_by,
            selected,
            output_aliases,
            &[],
            None,
        )?;
        Ok(lf)
    }

    /// Sort by the ORDER BY items, and add the DISTINCT ON keys, which resolve as ORDER BY
    /// items on the same frame. A key that is a `selected` column is used as it is, any
    /// other becomes a helper column. On an aggregated frame, `grouping_columns` are the
    /// GROUP BY columns that other keys may read.
    fn process_order_by_and_distinct_on(
        &mut self,
        mut lf: LazyFrame,
        order_by: &Option<OrderBy>,
        selected: Option<&[Expr]>,
        output_aliases: &OutputAliases,
        distinct_on: &[SQLExpr],
        grouping_columns: Option<&PlHashSet<PlSmallStr>>,
    ) -> PolarsResult<(LazyFrame, DistinctOnKeys)> {
        let no_order_by = order_by.as_ref().is_none_or(|ob| match &ob.kind {
            OrderByKind::Expressions(exprs) => exprs.is_empty(),
            OrderByKind::All(_) => false,
        });
        if no_order_by && distinct_on.is_empty() {
            return Ok((lf, DistinctOnKeys::default()));
        }
        let schema = self.get_frame_schema(&mut lf)?;
        let columns_iter = schema.iter_names().map(|e| col(e.clone()));
        let no_items = OrderBy {
            kind: OrderByKind::Expressions(vec![]),
            interpolate: None,
        };
        let order_by_kind = match order_by {
            Some(ob) if !no_order_by => &ob.kind,
            _ => &no_items.kind,
        };
        let (order_by, order_by_all, n_order_cols) = match order_by_kind {
            OrderByKind::Expressions(exprs) => {
                // TODO: will look at making an upstream PR that allows us to more easily
                //  create a GenericDialect variant supporting "OrderByKind::All" instead
                if exprs.len() == 1
                    && matches!(&exprs[0].expr, SQLExpr::Identifier(ident)
                        if ident.value.to_uppercase() == "ALL"
                        && !schema.iter_names().any(|name| name.to_uppercase() == "ALL"))
                {
                    // Treat as ORDER BY ALL
                    let n_cols = if let Some(selected) = selected {
                        selected.len()
                    } else {
                        schema.len()
                    };
                    (vec![], Some(&exprs[0].options), n_cols)
                } else {
                    (exprs.clone(), None, exprs.len())
                }
            },
            OrderByKind::All(opts) => {
                let n_cols = if let Some(selected) = selected {
                    selected.len()
                } else {
                    schema.len()
                };
                (vec![], Some(opts), n_cols)
            },
        };
        let mut descending = Vec::with_capacity(n_order_cols);
        let mut nulls_last = Vec::with_capacity(n_order_cols);
        let mut by: Vec<Expr> = Vec::with_capacity(n_order_cols);
        // A fresh set: the final projection has already dropped the columns any earlier
        // pass materialised. Shared by ORDER BY and DISTINCT ON, which often repeat items.
        let mut bindings = SubqueryBindings::new();

        if let Some(opts) = order_by_all {
            if let Some(selected) = selected {
                by.extend(selected.iter().cloned());
            } else {
                by.extend(columns_iter);
            };
            let options = order_by_sort_options(opts);
            nulls_last.resize(by.len(), options.nulls_last);
            descending.resize(by.len(), options.descending);
        } else {
            let columns = &columns_iter.collect::<Vec<_>>();
            for ob in order_by {
                let options = order_by_sort_options(&ob.options);
                nulls_last.push(options.nulls_last);
                descending.push(options.descending);

                let lowered;
                (lf, lowered) = self.lower_correlated_subqueries(
                    lf,
                    &schema,
                    &ob.expr,
                    LowerScope::ScalarAndPredicates,
                    &mut bindings,
                    None,
                )?;

                // The lowered expression reads the columns that lowering added.
                let lowered_schema = match &lowered {
                    Cow::Owned(_) => self.get_frame_schema(&mut lf)?,
                    Cow::Borrowed(_) => schema.clone(),
                };
                // translate order expression, allowing ordinal values
                by.push(self.marking_aggregates(|ctx| {
                    ctx.expr_or_ordinal(
                        &lowered,
                        columns,
                        selected,
                        Some(&lowered_schema),
                        output_aliases,
                        "ORDER BY",
                    )
                })?)
            }
        }

        let columns = &schema
            .iter_names()
            .map(|e| col(e.clone()))
            .collect::<Vec<_>>();
        if grouping_columns.is_some()
            && let Some(key) = distinct_on.iter().find(|k| expr_contains_subquery(k))
        {
            polars_bail!(SQLInterface: "in an aggregate query, DISTINCT ON does not support subquery keys; found {}", key);
        }
        // Without ORDER BY the first row per key is kept, so keep the frame order through
        // the joins that correlated subquery keys add.
        let row_order = (no_order_by && distinct_on.iter().any(expr_contains_subquery))
            .then(|| hidden_name("__POLARS_DISTINCT_ON_ROW_", 0, |n| schema.contains(n)));
        if let Some(name) = &row_order {
            lf = lf.with_row_index(name.clone(), None);
        }
        let mut joined = false;
        let mut keys = Vec::with_capacity(distinct_on.len());
        for key in distinct_on {
            let lowered;
            (lf, lowered) = self.lower_correlated_subqueries(
                lf,
                &schema,
                key,
                LowerScope::ScalarAndPredicates,
                &mut bindings,
                None,
            )?;
            joined |= matches!(lowered, Cow::Owned(_));
            let lowered_schema = match &lowered {
                Cow::Owned(_) => self.get_frame_schema(&mut lf)?,
                Cow::Borrowed(_) => schema.clone(),
            };
            let expr = self.marking_aggregates(|ctx| {
                ctx.expr_or_ordinal(
                    &lowered,
                    columns,
                    selected,
                    Some(&lowered_schema),
                    output_aliases,
                    "DISTINCT ON",
                )
            })?;
            let grouped = grouping_columns.is_some();
            let without_windows = expr.clone().map_expr(|e| match e {
                Expr::Over { .. } => lit(1),
                e => e,
            });
            // On the aggregated frame these would see the groups, not the group's rows.
            polars_ensure!(
                !has_marked_aggregate(&without_windows) && !(grouped && without_windows != expr),
                SQLInterface: "DISTINCT ON does not support aggregate{} keys; select the expression and use its output name",
                if grouped { " or window" } else { "" }
            );
            keys.push(expr);
        }

        let mut by: Vec<Expr> = by.into_iter().map(strip_aggregate_marks).collect();
        let mut keys: Vec<Expr> = keys.into_iter().map(strip_aggregate_marks).collect();
        let subquery_names;
        (lf, subquery_names) = self.process_subqueries(
            lf,
            by.iter_mut().chain(keys.iter_mut()).collect(),
            SubqueryShape::Broadcast,
        )?;

        let mut distinct_on_keys = DistinctOnKeys::default();
        let selected = selected.unwrap_or_default();
        let selected_names = if keys.is_empty() {
            vec![]
        } else {
            selected
                .iter()
                .map(|e| Ok(e.to_field(&schema)?.name))
                .collect::<PolarsResult<Vec<_>>>()?
        };
        let mut helper_cols = Vec::new();
        for (i, key) in keys.into_iter().enumerate() {
            // The aggregated frame holds outputs, which output names and ordinals read, and
            // the GROUP BY columns that keep their name; any other key would read the wrong
            // column, or none.
            if let Some(grouping_columns) = grouping_columns {
                let sql_key = &distinct_on[i];
                let reads_output = is_ordinal_literal(sql_key)
                    || whole_item_name(sql_key).is_some_and(|n| {
                        selected_names.iter().any(|s| s == n) || output_aliases.contains_key(n)
                    });
                polars_ensure!(
                    reads_output
                        || expr_to_leaf_column_names_iter(&key).all(|n| grouping_columns.contains(&n)),
                    SQLInterface: "in an aggregate query, DISTINCT ON supports output names, ordinals and expressions over columns named in GROUP BY; found {}",
                    sql_key
                );
            }
            let output = selected
                .iter()
                .position(|s| *s == key || strip_outer_alias(s) == key);
            let name = match output {
                Some(j) => selected_names[j].clone(),
                None => {
                    let name = hidden_name("__POLARS_DISTINCT_ON_", i, |n| {
                        schema.contains(n) || selected_names.iter().any(|s| s == n)
                    });
                    helper_cols.push(key.alias(name.clone()));
                    distinct_on_keys.helpers.push(name.clone());
                    name
                },
            };
            distinct_on_keys.names.push(name);
        }
        if !helper_cols.is_empty() {
            lf = lf.with_columns(helper_cols);
        }

        if !no_order_by {
            lf = lf.sort_by_exprs(
                &by,
                SortMultipleOptions::default()
                    .with_order_descending_multi(descending)
                    .with_nulls_last_multi(nulls_last),
            );
        }
        if let Some(name) = row_order {
            if joined {
                lf = lf.sort([name.clone()], Default::default());
            }
            lf = lf.drop(Selector::ByName {
                names: Arc::from([name]),
                strict: true,
            });
        }
        Ok((
            drop_subquery_placeholders(lf, subquery_names),
            distinct_on_keys,
        ))
    }

    /// Point every aggregate restated in `ORDER BY` at the column that holds it.
    ///
    /// One the `SELECT` list already computes is reached by its output name;
    /// any other is returned for the `GROUP BY` to add.
    fn resolve_order_by_aggregates(
        &mut self,
        order_by: &Option<OrderBy>,
        projections: &[Expr],
        schema: &Schema,
        stored_keys: &[(Expr, PlSmallStr)],
    ) -> PolarsResult<ResolvedOrderBy> {
        let mut clause = order_by.clone();
        let mut extra: Vec<(PlSmallStr, Expr)> = Vec::new();

        if let Some(OrderBy {
            kind: OrderByKind::Expressions(exprs),
            ..
        }) = &mut clause
        {
            let output_names = OutputNames::new(projections, schema, schema);
            let output_schema = output_names.extend_schema(schema);
            let selected_names = projections
                .iter()
                .map(|p| Ok(p.to_field(schema)?.name))
                .collect::<PolarsResult<PlHashSet<_>>>()?;
            for ob in exprs {
                // A whole item that names an output reads that output.
                if whole_item_name(&ob.expr).is_some_and(|n| selected_names.contains(n)) {
                    continue;
                }
                // Anything without an aggregate or a computed key already resolves
                // against the aggregated frame.
                let Ok(parsed) = self
                    .marking_aggregates(|ctx| parse_sql_expr(&ob.expr, ctx, Some(&output_schema)))
                else {
                    continue;
                };
                if !has_expr(&parsed, |e| {
                    is_marked_aggregate(e)
                        || matches!(e, Expr::Agg(_) | Expr::Len)
                        || stored_keys.iter().any(|(key, _)| key == e)
                }) {
                    continue;
                }
                let parsed = output_names.resolve(strip_outer_alias(&parsed));
                let name = match projections.iter().find(|p| strip_outer_alias(p) == parsed) {
                    Some(projection) => projection.to_field(schema)?.name,
                    None => {
                        let name = format_pl_smallstr!("__POLARS_ORDERAGG_{}", extra.len());
                        extra.push((name.clone(), parsed.alias(name.clone())));
                        name
                    },
                };
                ob.expr = SQLExpr::Identifier(Ident::new(name.as_str()));
            }
        }
        Ok((clause, extra))
    }

    /// Translate one `GROUP BY` item, resolving SELECT aliases and, for the clause
    /// itself, ordinal values. A `GROUPING()` argument is an expression to match
    /// against the keys, so an integer there is a literal.
    fn resolve_group_by_key(
        &mut self,
        e: &SQLExpr,
        projections: &[Expr],
        schema: &Schema,
        allow_ordinal: bool,
    ) -> PolarsResult<Expr> {
        let resolve = |ctx: &mut Self, e: &SQLExpr| {
            if allow_ordinal {
                ctx.expr_or_ordinal(
                    e,
                    projections,
                    None,
                    Some(schema),
                    &OutputAliases::new(),
                    "GROUP BY",
                )
            } else {
                parse_sql_expr(e, ctx, Some(schema))
            }
        };
        match e {
            SQLExpr::Identifier(ident) => {
                match resolve_select_alias(&ident.value, projections, schema) {
                    Some(aliased) => Ok(aliased),
                    None => resolve(self, e),
                }
            },
            // A constant key, as `GROUP BY 'all'`; numbers are ordinals.
            SQLExpr::Value(ValueWithSpan { value, .. })
                if !matches!(value, SQLValue::Number(..)) =>
            {
                parse_sql_expr(e, self, Some(schema))
            },
            // Drop the alias that restores the unqualified name, so two
            // relations sharing a column name give distinct keys.
            SQLExpr::CompoundIdentifier(_) => resolve(self, e).map(|e| strip_outer_alias(&e)),
            _ => resolve(self, e),
        }
    }

    /// Bind the grouping sets and every `GROUPING()` call of the block to the
    /// resolved keys. A plain `GROUP BY` that uses `GROUPING()` is a single set
    /// holding every key.
    fn bind_grouping_sets(
        &mut self,
        group_by_keys: &[Expr],
        grouping_sets: Option<Vec<Vec<usize>>>,
        projections: &[Expr],
        schema: &Schema,
        order_by: &Option<OrderBy>,
    ) -> PolarsResult<Option<GroupingSets>> {
        // Calls in clauses parsed after aggregation must be registered before the
        // branches are built; their validation happens when those clauses are parsed.
        let order_by_exprs = match order_by {
            Some(OrderBy {
                kind: OrderByKind::Expressions(exprs),
                ..
            }) => exprs.iter().map(|ob| &ob.expr).collect(),
            _ => vec![],
        };
        for expr in order_by_exprs {
            for args in collect_grouping_calls(expr) {
                self.register_grouping_call(args);
            }
        }
        let sets = match grouping_sets {
            Some(sets) => sets,
            None if self.group_scope.grouping_calls.is_empty() => return Ok(None),
            None => vec![(0..group_by_keys.len()).collect()],
        };
        // Later parses of the same calls must still find these registrations.
        let calls = std::mem::take(&mut self.group_scope.grouping_calls);
        let resolved_args = calls
            .iter()
            .map(|call| {
                call.args
                    .iter()
                    .map(|arg| self.resolve_group_by_key(arg, projections, schema, false))
                    .collect::<PolarsResult<Vec<_>>>()
            })
            .collect::<PolarsResult<Vec<_>>>();
        self.group_scope.grouping_calls = calls;
        let grouping = GroupingSets::new(
            group_by_keys.to_vec(),
            sets,
            &self.group_scope.grouping_calls,
            resolved_args?,
        )?;
        Ok(Some(grouping))
    }

    #[allow(clippy::too_many_arguments)]
    fn process_group_by(
        &mut self,
        mut lf: LazyFrame,
        group_by_keys: &[Expr],
        projections: Vec<Expr>,
        explicit_aliases: &[bool],
        having: Option<Expr>,
        qualify: Option<(PlSmallStr, Expr)>,
        order_by: &Option<OrderBy>,
        grouping: Option<&GroupingSets>,
        subquery_names: &PlHashSet<PlSmallStr>,
        bindings: &SubqueryBindings,
    ) -> PolarsResult<(LazyFrame, Vec<PlSmallStr>, OutputAliases, Option<OrderBy>)> {
        // Ordinary grouping stores each computed key in a hidden column. The other
        // expressions read that column, as the key's output name can be taken by
        // an input column or by another key.
        let mut stored_keys: Vec<(Expr, PlSmallStr)> = Vec::new();
        let column_keys: Vec<Expr>;
        let group_by_keys = if grouping.is_none() {
            let mut prepared = Vec::new();
            column_keys = group_by_keys
                .iter()
                .map(|key| {
                    let stripped = strip_outer_alias(key);
                    // A renamed column is stored too, so that other expressions can read it.
                    let is_column = match (key, &stripped) {
                        (Expr::Alias(_, alias), Expr::Column(name)) => alias == name,
                        (_, stripped) => matches!(stripped, Expr::Column(_)),
                    };
                    if is_column || is_constant(&stripped) {
                        return key.clone();
                    }
                    let name = unique_column_name();
                    prepared.push(stripped.clone().alias(name.clone()));
                    stored_keys.push((stripped, name.clone()));
                    col(name)
                })
                .collect();
            if !prepared.is_empty() {
                lf = lf.with_columns(prepared);
            }
            &column_keys[..]
        } else {
            group_by_keys
        };
        let mut schema_before = self.get_frame_schema(&mut lf)?;
        let key_schema =
            expressions_to_schema(group_by_keys, &schema_before, |duplicate_name: &str| {
                format!("group_by keys contained duplicate output name '{duplicate_name}'")
            })?;
        if let Some(grouping) = grouping {
            stored_keys = grouping.stored_keys(&key_schema);
        }
        let mut group_by_keys_schema = key_schema.clone();
        // Columns the parsed expressions may name before the aggregation resolves them:
        // the whole-frame window partition, and `GROUPING()` values, which are
        // per-set constants the projections treat like group keys.
        let whole_frame_partition = self.group_scope.whole_frame_partition.clone();
        let placeholders: Vec<PlSmallStr> = grouping
            .map(|g| g.placeholders().cloned().collect())
            .unwrap_or_default();
        if whole_frame_partition.is_some() || !placeholders.is_empty() {
            let mut extended = Arc::unwrap_or_clone(schema_before);
            if let Some(partition) = &whole_frame_partition {
                extended.with_column(partition.clone(), DataType::Int32);
            }
            for placeholder in &placeholders {
                extended.with_column(placeholder.clone(), DataType::Int64);
                group_by_keys_schema.with_column(placeholder.clone(), DataType::Int64);
            }
            schema_before = Arc::new(extended);
        }

        // Disambiguate SELECT-list output-name collisions.
        let projections = disambiguate_output_names(
            projections
                .into_iter()
                .zip(explicit_aliases.iter().copied())
                .collect(),
            &schema_before,
        )?;
        // Hidden output columns: the ORDER BY items with aggregates or computed keys, and
        // the QUALIFY predicate that the block filters on after the aggregation.
        let (order_by, mut extra_projections) =
            self.resolve_order_by_aggregates(order_by, &projections, &schema_before, &stored_keys)?;
        let projections = if grouping.is_none() && !stored_keys.is_empty() {
            projections
                .into_iter()
                .map(|p| {
                    let stripped = strip_outer_alias(&p);
                    let bound = bind_stored_keys(stripped.clone(), &stored_keys);
                    Ok(if bound == stripped {
                        p
                    } else {
                        bound.alias(p.to_field(&schema_before)?.name)
                    })
                })
                .collect::<PolarsResult<Vec<_>>>()?
        } else {
            projections
        };

        let reduce_correlated_cols = |e| {
            reduce_correlated_cols_in_group_context(e, &|e| {
                grouping.is_some_and(|grouping| grouping.is_key(e))
            })
        };
        let projections: Vec<Expr> = projections
            .into_iter()
            .map(reduce_correlated_cols)
            .collect();

        // Note: HAVING is evaluated in the group context (`group_by().having(...)` for
        // ordinary grouping, a post-union filter for grouping sets), so any reference
        // to a SELECT alias is resolved to the aggregate it names.
        let mut having = having.map(|having_expr| {
            let having_expr = having_expr.map_expr(|e| match &e {
                Expr::Column(name) => resolve_select_alias(name, &projections, &schema_before)
                    .map_or(e, |resolved| strip_outer_alias(&resolved)),
                _ => e,
            });
            let having_expr = match grouping {
                // Grouping sets bind the keys once HAVING runs on the combined rows.
                Some(_) => having_expr,
                None => bind_stored_keys(having_expr, &stored_keys),
            };
            reduce_correlated_cols(having_expr)
        });

        // Resolve scalar subqueries in HAVING and the ORDER BY aggregates against the
        // pre-aggregation frame.
        let new_subquery_names;
        let mut exprs: Vec<&mut Expr> = extra_projections.iter_mut().map(|(_, e)| e).collect();
        exprs.extend(having.as_mut());
        (lf, new_subquery_names) = self.process_subqueries(lf, exprs, SubqueryShape::Scalar)?;
        if !new_subquery_names.is_empty() {
            let schema = self.get_frame_schema(&mut lf)?;
            let schema_before = Arc::make_mut(&mut schema_before);
            for name in &new_subquery_names {
                schema_before.with_column(name.clone(), schema.get(name).unwrap().clone());
            }
        }
        for e in extra_projections
            .iter_mut()
            .map(|(_, e)| e)
            .chain(having.as_mut())
        {
            *e = broadcast_subqueries_in_inputs(
                e.clone(),
                &new_subquery_names,
                &self.group_scope.subqueries_read_per_row,
            );
        }
        let mut subquery_names = subquery_names.clone();
        subquery_names.extend(new_subquery_names);

        extra_projections.extend(qualify.map(|(name, e)| (name, reduce_correlated_cols(e))));

        // Note: remove the `group_by` keys as Polars adds those implicitly.
        let mut aliased_aggregations: PlHashMap<PlSmallStr, PlSmallStr> = PlHashMap::new();
        let mut post_agg_projection: Vec<Expr> = Vec::new();
        let mut projection_overrides = PlHashMap::with_capacity(projections.len());
        let mut projection_aliases = PlHashSet::new();
        let mut group_key_aliases = PlHashSet::new();
        // Projections computed from the group keys alone, re-evaluated on the aggregated rows.
        let mut key_expressions = PlHashSet::new();

        // Pre-compute group key data (alias-stripped expression + aggregated output
        // name) to avoid repeated work matching projections against the group keys
        let group_key_data: Vec<_> = group_by_keys
            .iter()
            .map(|gk| {
                (
                    strip_outer_alias(gk),
                    gk.to_field(&schema_before).ok().map(|f| f.name),
                )
            })
            .collect();

        // ORDER BY extras were parsed above and may have registered the partition.
        let whole_frame_partition = self.group_scope.whole_frame_partition.clone();
        let mut splitter = GroupContextSplitter {
            keys: &group_by_keys_schema,
            key_exprs: group_key_data
                .iter()
                .filter_map(|(key, name)| Some((key.clone(), name.clone()?)))
                .chain(match grouping {
                    Some(_) => vec![],
                    None => stored_keys.clone(),
                })
                .collect(),
            whole_frame_partition: whole_frame_partition.as_ref(),
            subquery_names: &subquery_names,
            subqueries_after_aggregation: grouping.is_none() && group_by_keys.is_empty(),
            correlated_after_aggregation: grouping.is_some_and(GroupingSets::omits_keys),
            subqueries_read_after: PlIndexSet::new(),
            aggregates: AggregateOutputs::with_capacity(projections.len()),
        };
        if let Some(having) = &having {
            splitter.check_columns_per_group(having)?;
        }
        // Post-aggregation expressions read computed keys from their stored columns.
        let bind_keys = |e: Expr| bind_stored_keys(e, &stored_keys);

        let projection_group_key: Vec<Option<PlSmallStr>> = projections
            .iter()
            .map(|p| {
                let p_stripped = strip_outer_alias(p);
                group_key_data.iter().find_map(|(gk_stripped, gk_name)| {
                    (*gk_stripped == p_stripped)
                        .then(|| gk_name.clone())
                        .flatten()
                })
            })
            .collect();

        for (e, group_key) in projections.iter().zip(&projection_group_key) {
            let matches_group_key = group_key.is_some();
            // Computed and renamed keys are read from the columns that store them.
            let is_non_group_key_expr =
                !matches_group_key && splitter.requires_group_processing(&bind_keys(e.clone()));

            // Note: if simple aliased expression we defer aliasing until after the group_by.
            // Use `e_inner` to track the potentially unwrapped expression for field lookup.
            let mut e_inner = e;
            if let Expr::Alias(expr, alias) = e {
                if e.clone().meta().is_simple_projection(Some(&schema_before)) {
                    group_key_aliases.insert(alias.as_ref());
                    e_inner = expr
                } else if let Expr::Function {
                    function: FunctionExpr::StructExpr(StructFunction::FieldByName(name)),
                    ..
                } = expr.deref()
                    && matches_group_key
                {
                    projection_overrides
                        .insert(alias.as_ref(), col(name.clone()).alias(alias.clone()));
                } else if !is_non_group_key_expr && !group_by_keys_schema.contains(alias) {
                    projection_aliases.insert(alias.as_ref());
                }
            }
            let field = e_inner.to_field(&schema_before)?;
            if is_non_group_key_expr {
                splitter.check_columns_per_group(e)?;
                // Window functions run on the aggregated frame; only the aggregates
                // inside them run in the group context. The same holds for anything
                // combining aggregates with grouped keys or `GROUPING()` values.
                let bound = bind_keys(strip_outer_alias(e));
                // An output named like a group key is stored under another name, so that
                // it does not replace the key that other projections read.
                let mut name = field.name.clone();
                if group_by_keys_schema.get(&field.name).is_some() {
                    name = format_pl_smallstr!("__POLARS_AGG_{}", field.name);
                    aliased_aggregations.insert(field.name.clone(), name.clone());
                }
                if splitter.needs_post_aggregation(&bound) {
                    let post_agg_expr = splitter.hoist(bound)?;
                    post_agg_projection.push(post_agg_expr.alias(name));
                    continue;
                }
                let e = if name == field.name {
                    e.clone()
                } else {
                    e.clone().alias(name)
                };
                splitter.aggregates.push(e);
            } else if !matches_group_key {
                // Non-aggregated columns must be part of the GROUP BY clause
                if let Expr::Column(_)
                | Expr::Function {
                    function: FunctionExpr::StructExpr(StructFunction::FieldByName(_)),
                    ..
                } = e_inner
                {
                    if !group_by_keys_schema.contains(&field.name) {
                        polars_bail!(SQLSyntax: "'{}' should participate in the GROUP BY clause or an aggregate function", &field.name);
                    }
                } else {
                    splitter.check_columns_per_group(e_inner)?;
                    key_expressions.insert(field.name.clone());
                }
            }
        }

        for (name, e) in &extra_projections {
            let bound = bind_keys(strip_outer_alias(e));
            if splitter.needs_post_aggregation(&bound) {
                let rest = splitter.hoist(bound)?;
                post_agg_projection.push(rest.alias(name.clone()));
            } else if !splitter.requires_group_processing(&bound) {
                post_agg_projection.push(bound.alias(name.clone()));
            } else {
                splitter.aggregates.push(e.clone());
            }
        }

        if let Some(grouping) = grouping {
            polars_ensure!(
                !splitter.aggregates.iter().any(|e| grouping.contains_placeholder(e)),
                SQLSyntax: "GROUPING() cannot be used inside an aggregate function"
            );
        }

        // With GROUP BY, HAVING runs per group or before the projections, so a `RANDOM()`
        // outside its aggregates would not be the value the SELECT list shows.
        polars_ensure!(
            (grouping.is_none() && group_by_keys.is_empty())
                || !having.as_ref().is_some_and(has_random_outside_aggregates),
            SQLInterface: "RANDOM() outside an aggregate in HAVING is not supported with GROUP BY"
        );
        let aggregated = match grouping {
            None if group_by_keys.is_empty() => {
                // Without GROUP BY there is one aggregated row, which HAVING filters.
                let having = having.map(|having| splitter.hoist(having)).transpose()?;
                let mut aggregates = splitter.aggregates.into_exprs();
                // The row also exists when nothing is aggregated, as in `SELECT 1 ... HAVING`.
                if aggregates.is_empty() {
                    aggregates.push(len());
                }
                let mut aggregated = lf.select(aggregates);
                if !splitter.subqueries_read_after.is_empty() {
                    let mut frames = vec![aggregated];
                    frames.extend(
                        splitter
                            .subqueries_read_after
                            .iter()
                            .map(|name| self.group_scope.subquery_plans[name].clone()),
                    );
                    aggregated = concat_lf_horizontal(
                        frames,
                        HConcatOptions {
                            broadcast_unit_length: true,
                            ..Default::default()
                        },
                    )?;
                }
                match having {
                    Some(having) => aggregated.filter(having.cast(DataType::Boolean)),
                    None => aggregated,
                }
            },
            None => {
                // With a column key, every group has a row. A group-by on scalar keys only runs
                // as a select over all rows, which may be none.
                let has_column_key = group_by_keys
                    .iter()
                    .any(|key| matches!(strip_outer_alias(key), Expr::Column(_)));
                let in_groups = |e: Expr| {
                    if has_column_key {
                        assume_groups_have_rows(e)
                    } else {
                        e
                    }
                };
                let mut having = having
                    .map(|having| strip_aggregate_marks(splitter.read_keys_per_group(having)));
                let mut aggregates = splitter.aggregates.into_exprs();
                lf = draw_random_before_grouping(
                    lf,
                    aggregates.iter_mut().chain(having.as_mut()),
                    &schema_before,
                )?;
                let mut group_by = lf.group_by(group_by_keys);
                if !has_column_key {
                    // That select returns a row even when there are no input rows.
                    group_by = group_by.having(len().gt(lit(0)));
                }
                match having {
                    Some(having) => group_by.having(in_groups(having)),
                    None => group_by,
                }
                .agg(aggregates.into_iter().map(in_groups).collect::<Vec<_>>())
            },
            Some(grouping) => {
                // HAVING runs on the combined rows, where it can also see `GROUPING()`.
                let having = having
                    .map(|having| {
                        let having = bind_stored_keys(having, &stored_keys);
                        splitter.hoist(having)
                    })
                    .transpose()?;
                let mut aggregation_projection = splitter.aggregates.into_exprs();
                let agg_names = aggregation_projection
                    .iter()
                    .map(|e| Ok(e.to_field(&schema_before)?.name))
                    .collect::<PolarsResult<Vec<_>>>()?;
                lf = draw_random_before_grouping(
                    lf,
                    aggregation_projection.iter_mut(),
                    &schema_before,
                )?;
                let mut aggregated = grouping.aggregate(
                    lf,
                    &schema_before,
                    &key_schema,
                    &aggregation_projection,
                    &agg_names,
                    having.as_ref(),
                )?;
                if !splitter.subqueries_read_after.is_empty() {
                    aggregated = self.lower_on_grouped_rows(
                        aggregated,
                        grouping.column_keys(&key_schema),
                        &splitter.subqueries_read_after,
                        bindings,
                    )?;
                }
                match having {
                    Some(having) => aggregated.filter(having.cast(DataType::Boolean)),
                    None => aggregated,
                }
            },
        };

        let aggregated = if post_agg_projection.is_empty() {
            aggregated
        } else {
            aggregated.with_columns(&post_agg_projection)
        };

        let projection_schema =
            expressions_to_schema(&projections, &schema_before, |duplicate_name: &str| {
                format!("group_by aggregations contained duplicate output name '{duplicate_name}'")
            })?;

        // A final projection to get the proper order and any deferred transforms/aliases
        // (will also drop any temporary columns created for the HAVING post-filter)
        let final_projection = projection_schema
            .iter_names()
            .zip(projections.iter().zip(&projection_group_key))
            .map(|(name, (projection_expr, group_key))| {
                if let Some(expr) = projection_overrides.get(name.as_str()) {
                    expr.clone()
                } else if let Some(aliased_name) = aliased_aggregations.get(name) {
                    col(aliased_name.clone()).alias(name.clone())
                } else if let Some(key_name) = group_key {
                    // projection is a group key; reference aggregated key col rather than
                    // re-evaluating against aggregated frame (incorrect for computed keys)
                    if key_name == name {
                        col(name.clone())
                    } else {
                        col(key_name.clone()).alias(name.clone())
                    }
                } else if group_by_keys_schema.get(name).is_some()
                    || projection_aliases.contains(name.as_str())
                    || group_key_aliases.contains(name.as_str())
                {
                    if has_expr(projection_expr, |e| {
                        matches!(e, Expr::Agg(_) | Expr::Len | Expr::Over { .. })
                    }) {
                        col(name.clone())
                    } else {
                        bind_keys(projection_expr.clone())
                    }
                } else if is_constant(projection_expr) {
                    // Constants are not part of the aggregation; re-evaluate them.
                    projection_expr.clone()
                } else if key_expressions.contains(name) {
                    bind_keys(projection_expr.clone()).alias(name.clone())
                } else {
                    col(name.clone())
                }
            })
            .collect::<Vec<_>>();

        // Keep the GROUP BY columns for ORDER BY access. An output that takes a key's name
        // gets a hidden name, so ORDER BY can read both.
        let mut output_projection = final_projection;
        let mut output_names: Vec<PlSmallStr> = projection_schema.iter_names_cloned().collect();
        let mut output_aliases = OutputAliases::new();
        let taken = |name: &str| {
            projection_schema.contains(name)
                || group_by_keys_schema.contains(name)
                || extra_projections.iter().any(|(n, _)| n == name)
        };
        let mut hidden_keys = Vec::new();
        for (name, _) in &extra_projections {
            hidden_keys.push(name.clone());
        }
        for key_name in group_by_keys_schema.iter_names() {
            if !projection_schema.contains(key_name) {
                hidden_keys.push(key_name.clone());
            } else if group_by_keys.iter().any(|k| is_simple_col_ref(k, key_name)) {
                let shadowing = projection_schema
                    .iter_names()
                    .zip(projections.iter())
                    .position(|(name, p)| name == key_name && !is_simple_col_ref(p, key_name));
                if let Some(i) = shadowing {
                    let hidden = hidden_output_name(i, taken);
                    output_projection[i] = output_projection[i].clone().alias(hidden.clone());
                    output_names[i] = hidden.clone();
                    output_aliases.insert(key_name.clone(), hidden);
                    hidden_keys.push(key_name.clone());
                }
            }
        }
        for name in hidden_keys {
            output_projection.push(col(name.clone()));
            output_names.push(name);
        }
        // A literal-only projection (`SELECT 1 ... GROUP BY ()` or `SELECT 1 ... HAVING`)
        // must keep the height of the aggregated rows, so the columns are added before the
        // frame is narrowed.
        let projected = if grouping.is_some() || group_by_keys.is_empty() {
            aggregated
                .with_columns(&output_projection)
                .select(output_names.into_iter().map(col).collect::<Vec<_>>())
        } else {
            aggregated.select(&output_projection)
        };
        Ok((
            projected,
            projection_schema.iter_names_cloned().collect(),
            output_aliases,
            order_by,
        ))
    }

    fn process_limit_offset(
        &mut self,
        lf: LazyFrame,
        limit_clause: &Option<LimitClause>,
        fetch: &Option<Fetch>,
    ) -> PolarsResult<LazyFrame> {
        // Extract limit and offset from LimitClause
        let (limit, offset) = match limit_clause {
            Some(LimitClause::LimitOffset {
                limit,
                offset,
                limit_by,
            }) => {
                if !limit_by.is_empty() {
                    // TODO: might be able to support as an aggregate `top_k_by` operation?
                    //  (https://clickhouse.com/docs/sql-reference/statements/select/limit-by)
                    polars_bail!(SQLSyntax: "`LIMIT <n> BY <exprs>` clause is not supported");
                }
                (limit.as_ref(), offset.as_ref().map(|o| &o.value))
            },
            Some(LimitClause::OffsetCommaLimit { offset, limit }) => (Some(limit), Some(offset)),
            None => (None, None),
        };

        // Handle FETCH clause (alternative to LIMIT, mutually exclusive); without a
        // quantity it fetches one row.
        let one_row = SQLExpr::value(SQLValue::Number("1".to_string(), false));
        let limit = match (fetch, limit) {
            (Some(fetch), None) => Some(fetch.quantity.as_ref().unwrap_or(&one_row)),
            (Some(_), Some(_)) => {
                polars_bail!(SQLSyntax: "cannot use both `LIMIT` and `FETCH` in the same query")
            },
            (None, limit) => limit,
        };

        // Apply limit and/or offset
        let number = |expr: &SQLExpr| match expr {
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::Number(n, _),
                ..
            }) => Some(n.clone()),
            _ => None,
        };
        let offset_literal = offset.map(|e| number(e).and_then(|n| n.parse::<i64>().ok()));
        let limit_literal = limit.map(|e| {
            number(e)
                .and_then(|n| n.parse::<i64>().ok())
                .and_then(|n| usize::try_from(n).ok())
        });
        match (offset_literal, limit_literal) {
            (Some(Some(offset)), Some(Some(limit))) => Ok(lf.slice((offset, limit))),
            (Some(Some(offset)), None) => Ok(match Slice::new(offset, None) {
                Some(slice) => lf.slice(slice),
                None => lf,
            }),
            (None, Some(Some(limit))) => Ok(lf.slice(Slice::head(limit))),
            (None, None) => Ok(lf),
            _ => self.slice_by_exprs(lf, offset, limit),
        }
    }

    /// Apply LIMIT/OFFSET values other than integer literals, such as scalar subqueries.
    /// A value is a row count: a float rounds half to even and a decimal half away from
    /// zero, a negative one raises, a NULL limit is no limit and a NULL offset is 0.
    fn slice_by_exprs(
        &mut self,
        mut lf: LazyFrame,
        offset: Option<&SQLExpr>,
        limit: Option<&SQLExpr>,
    ) -> PolarsResult<LazyFrame> {
        let mut columns: Vec<Expr> = self
            .get_frame_schema(&mut lf)?
            .iter_names()
            .cloned()
            .map(Expr::Column)
            .collect();
        // Slice a placeholder column if there are none, so the row counts are still evaluated
        // and can raise.
        let placeholder = columns.is_empty().then(|| {
            let name = format_pl_smallstr!("__POLARS_SLICE_{}", unique_column_name());
            lf = lf
                .clone()
                .with_column(int_range(lit(0), len(), 1, IDX_DTYPE).alias(name.clone()));
            columns.push(Expr::Column(name.clone()));
            name
        });
        let mut parse = |expr: &SQLExpr| -> PolarsResult<Expr> {
            check_query_independent_value(expr, self)?;
            parse_sql_expr(expr, self, Some(&Schema::default())).map(random_once)
        };
        let mut offset = offset.map(&mut parse).transpose()?;
        let mut limit = limit.map(&mut parse).transpose()?;
        let (mut frame, placeholders) = self.process_subqueries(
            lf,
            offset.iter_mut().chain(limit.iter_mut()).collect(),
            SubqueryShape::Scalar,
        )?;
        let schema = self.get_frame_schema(&mut frame)?;
        let row_count = |value: Expr, clause: &str| -> PolarsResult<Expr> {
            polars_ensure!(
                expr_to_leaf_column_names_iter(&value).all(|name| placeholders.contains(&name)),
                SQLSyntax: "LIMIT/OFFSET/FETCH cannot reference columns"
            );
            let value = match value.to_field(&schema)?.dtype {
                dtype if dtype.is_integer() || dtype.is_null() => value,
                DataType::Float32 | DataType::Float64 => value.round(0, RoundMode::HalfToEven),
                DataType::Decimal(_, _) => value.round(0, RoundMode::HalfAwayFromZero),
                DataType::String => value.strict_cast(DataType::Int64),
                dtype => polars_bail!(
                    SQLSyntax: "LIMIT/OFFSET/FETCH must be a number, found {}", dtype
                ),
            };
            polars_ensure!(
                value.clone().meta().is_scalar(Some(&schema))?,
                SQLSyntax: "{clause} must be a single value"
            );
            Ok(value
                .strict_cast(DataType::UInt64)
                .strict_cast(DataType::Int64))
        };
        let offset = match offset {
            Some(offset) => row_count(offset, "OFFSET")?.fill_null(lit(0i64)),
            None => lit(0i64),
        };
        let length = match limit {
            Some(limit) => row_count(limit, "LIMIT")?,
            None => lit(NULL).cast(DataType::Int64),
        };
        let frame = frame.select(
            columns
                .into_iter()
                .map(|column| column.slice(offset.clone(), length.clone()))
                .collect::<Vec<_>>(),
        );
        Ok(match placeholder {
            Some(name) => frame.drop(Selector::ByName {
                names: Arc::from([name]),
                strict: true,
            }),
            None => frame,
        })
    }

    fn process_qualified_wildcard(
        &mut self,
        name: &ObjectName,
        options: &WildcardAdditionalOptions,
        schema: &Schema,
    ) -> PolarsResult<Vec<Expr>> {
        let mut exprs = resolve_compound_identifier(self, &wildcard_parts(name), Some(schema))?;
        exprs.retain(|e| !matches!(e, Expr::Column(name) if is_hidden_from_column(name)));
        self.process_wildcard_additional_options(exprs, options, schema)
    }

    /// Apply the options of a wildcard to the columns it selects, in this order: `EXCLUDE`,
    /// `EXCEPT` and `ILIKE` drop columns, then `REPLACE` changes them, then `RENAME` renames
    /// them.
    fn process_wildcard_additional_options(
        &mut self,
        exprs: Vec<Expr>,
        options: &WildcardAdditionalOptions,
        schema: &Schema,
    ) -> PolarsResult<Vec<Expr>> {
        if options.opt_except.is_some() && options.opt_exclude.is_some() {
            polars_bail!(SQLInterface: "EXCLUDE and EXCEPT wildcard options cannot be used together (prefer EXCLUDE)")
        } else if options.opt_exclude.is_some() && options.opt_ilike.is_some() {
            polars_bail!(SQLInterface: "EXCLUDE and ILIKE wildcard options cannot be used together")
        }

        // SELECT * EXCLUDE, SELECT * EXCEPT
        let exclude = excluded_names(options);

        // SELECT * ILIKE
        let ilike = ilike_pattern(options);

        // Each column keeps its name in the wildcard, also after a rename, so
        // `RENAME (a AS b, b AS c)` renames the input `b` and not the renamed `a`.
        let mut named_exprs = Vec::with_capacity(exprs.len());
        for expr in exprs {
            let name = match expr.to_field(schema) {
                Ok(field) => field.name,
                // A field of a SELECT alias can read a subquery or a window placeholder.
                Err(err) => {
                    let typed = self.with_typed_subqueries(&expr)?;
                    let schema = self.with_placeholder_columns(schema);
                    typed.to_field(&schema).map_err(|_| err)?.name
                },
            };
            if !exclude.contains(name.as_str())
                && ilike.as_ref().is_none_or(|rx| rx.is_match(&name))
            {
                named_exprs.push((name, expr));
            }
        }

        // SELECT * REPLACE
        if let Some(replacements) = &options.opt_replace {
            for rp in &replacements.items {
                let name = rp.column_name.value.as_str();
                let Some((_, expr)) = named_exprs.iter_mut().find(|(n, _)| n == name) else {
                    polars_bail!(SQLSyntax: "REPLACE column '{}' is not selected by the wildcard", name)
                };
                *expr = parse_sql_expr(&rp.expr, self, Some(schema))?.alias(name);
            }
        }

        // SELECT * RENAME
        for rn in rename_items(options) {
            let before = rn.ident.value.as_str();
            if let Some((_, expr)) = named_exprs.iter_mut().find(|(n, _)| n == before) {
                let renamed = strip_outer_alias(expr);
                // Later SELECT items can read the new name.
                let name = PlSmallStr::from_str(rn.alias.value.as_str());
                self.select_aliases.insert(name.clone(), renamed.clone());
                *expr = renamed.alias(name);
            }
        }
        Ok(named_exprs.into_iter().map(|(_, expr)| expr).collect())
    }

    fn rename_columns_from_table_alias(
        &mut self,
        mut lf: LazyFrame,
        alias: &TableAlias,
    ) -> PolarsResult<LazyFrame> {
        if alias.columns.is_empty() {
            Ok(lf)
        } else {
            let schema = self.get_frame_schema(&mut lf)?;
            if alias.columns.len() != schema.len() {
                polars_bail!(
                    SQLSyntax: "number of columns ({}) in alias '{}' does not match the number of columns in the table/query ({})",
                    alias.columns.len(), alias.name.value, schema.len()
                )
            } else {
                let existing_columns: Vec<_> = schema.iter_names().collect();
                let new_columns: Vec<_> =
                    alias.columns.iter().map(|c| c.name.value.clone()).collect();
                Ok(lf.rename(existing_columns, new_columns, true))
            }
        }
    }
}

impl SQLContext {
    /// Create a new SQLContext from a table map. For internal use only
    pub fn new_from_table_map(table_map: PlHashMap<String, LazyFrame>) -> Self {
        Self {
            table_map: Arc::new(RwLock::new(Tables::new(table_map))),
            ..Default::default()
        }
    }
}

fn expand_exprs(expr: Expr, schema: &Arc<Schema>) -> Vec<Expr> {
    match expr {
        Expr::Selector(s) => s
            .into_columns(schema, &Default::default())
            .unwrap()
            .into_iter()
            .map(col)
            .collect::<Vec<_>>(),
        _ => vec![expr],
    }
}

/// Render an `ObjectName` (dot-separated identifier parts) back to a string.
pub(crate) fn object_name_to_string(name: &ObjectName) -> String {
    name.0
        .iter()
        .filter_map(|p| p.as_ident())
        .map(|i| i.value.as_str())
        .collect::<Vec<_>>()
        .join(".")
}

/// The aliases that `item` defines, each with whether `holds` is true for its expression. A
/// wildcard defines its `RENAME` targets, which take `holds` of their `REPLACE` expression, else
/// `qualifier_holds` of the wildcard's qualifier followed by `*`.
fn item_aliases(
    item: &SelectItem,
    mut holds: impl FnMut(&SQLExpr) -> PolarsResult<bool>,
    qualifier_holds: impl Fn(&[Ident]) -> bool,
) -> PolarsResult<Vec<(&str, bool)>> {
    let options = match item {
        SelectItem::ExprWithAlias { expr, alias } => {
            return Ok(vec![(alias.value.as_str(), holds(expr)?)]);
        },
        SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options) => options,
        _ => return Ok(Vec::new()),
    };
    let from_qualifier = match item {
        SelectItem::QualifiedWildcard(SelectItemQualifiedWildcardKind::ObjectName(name), _) => {
            qualifier_holds(&wildcard_parts(name))
        },
        _ => false,
    };
    let mut replaced = PlHashMap::new();
    for element in options.opt_replace.iter().flat_map(|r| &r.items) {
        replaced.insert(element.column_name.value.as_str(), holds(&element.expr)?);
    }
    Ok(rename_items(options)
        .iter()
        .map(|rename| {
            let holds = replaced
                .get(rename.ident.value.as_str())
                .copied()
                .unwrap_or(from_qualifier);
            (rename.alias.value.as_str(), holds)
        })
        .collect())
}

/// The names of `name.*`, with the wildcard as the last one.
pub(crate) fn wildcard_parts(name: &ObjectName) -> Vec<Ident> {
    let parts = name.0.iter().filter_map(ObjectNamePart::as_ident).cloned();
    parts.chain([Ident::new("*")]).collect()
}

/// The pattern that the columns of a wildcard match, if it has an `ILIKE`.
pub(crate) fn ilike_pattern(options: &WildcardAdditionalOptions) -> Option<regex::Regex> {
    let item = options.opt_ilike.as_ref()?;
    let rx = regex::escape(item.pattern.as_str())
        .replace('%', ".*")
        .replace('_', ".");
    Some(polars_utils::regex_cache::compile_regex(format!("^(?is){rx}$").as_str()).unwrap())
}

/// The names in `EXCLUDE` and `EXCEPT` of a wildcard.
pub(crate) fn excluded_names(options: &WildcardAdditionalOptions) -> PlHashSet<String> {
    let mut names = PlHashSet::new();
    match &options.opt_exclude {
        Some(ExcludeSelectItem::Single(name)) => {
            names.insert(object_name_to_string(name));
        },
        Some(ExcludeSelectItem::Multiple(excluded)) => {
            names.extend(excluded.iter().map(object_name_to_string));
        },
        None => {},
    }
    if let Some(except) = &options.opt_except {
        names.insert(except.first_element.value.clone());
        names.extend(except.additional_elements.iter().map(|e| e.value.clone()));
    }
    names
}

/// The `RENAME` items of a wildcard.
pub(crate) fn rename_items(options: &WildcardAdditionalOptions) -> &[IdentWithAlias] {
    match &options.opt_rename {
        Some(RenameSelectItem::Single(rename)) => std::slice::from_ref(rename),
        Some(RenameSelectItem::Multiple(renames)) => renames,
        None => &[],
    }
}

/// Refuse a change of a catalog table by a name that a read does not look up in the catalog.
fn check_is_no_local_read(name: &ObjectName) -> PolarsResult<()> {
    // The path is not shown, as a URL can hold a secret.
    polars_ensure!(
        !is_quoted_location(name),
        SQLInterface: "a path in single quotes is a file; write a catalog table of that name in double quotes"
    );
    polars_ensure!(
        !name_parts(name).is_some_and(|parts| is_built_in(&parts)),
        SQLInterface: "`information_schema.columns` cannot be changed; write the full name for a catalog table"
    );
    Ok(())
}

fn is_information_schema_columns(name: &str) -> bool {
    name.eq_ignore_ascii_case("information_schema.columns")
}

/// Join identifier parts with dots, as relation names are spelled.
pub(crate) fn join_idents(idents: &[Ident]) -> String {
    idents
        .iter()
        .map(|i| i.value.as_str())
        .collect::<Vec<_>>()
        .join(".")
}

/// Whether `qualifier` names `relation`: the whole name or a trailing run of its dot-separated
/// parts (`lineitem` and `tpch.lineitem` both name `tpch.lineitem`), ignoring case.
fn qualifier_names(relation: &str, qualifier: &str) -> bool {
    let relation = unversioned_key(relation);
    let Some(start) = relation.len().checked_sub(qualifier.len()) else {
        return false;
    };
    (start == 0 || relation.as_bytes()[start - 1] == b'.')
        && relation
            .get(start..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(qualifier))
}

/// A relation's name in scope, in the parts `FROM` wrote: an alias or a quoted `"a.b"` is one
/// part, `tpch.lineitem` two. A catalog table, whose name is rewritten to its full name, is also
/// known by the name written for it at that place.
#[derive(Clone, Debug)]
pub(crate) struct RelationName {
    parts: Vec<String>,
    written: Option<Vec<String>>,
    /// Whether the alias of a join in parentheses hides the relation in SQL.
    hidden: bool,
}

impl PartialEq for RelationName {
    fn eq(&self, other: &Self) -> bool {
        self.parts == other.parts && self.written == other.written
    }
}

impl RelationName {
    pub(crate) fn new(parts: Vec<String>) -> Self {
        Self {
            parts,
            written: None,
            hidden: false,
        }
    }

    pub(crate) fn parts(&self) -> &[String] {
        &self.parts
    }

    /// The dotted name, which looks the relation up and identifies it.
    pub(crate) fn key(&self) -> String {
        self.parts.join(".")
    }

    /// The parts that qualify a column of the relation, which leave out its version.
    pub(crate) fn qualifier(&self) -> &[String] {
        split_version(&self.parts).0
    }

    /// Add the name the statement wrote at `factor` for this catalog table.
    pub(crate) fn spelled(mut self, factor: &TableFactor, spellings: &CatalogSpellings) -> Self {
        if let TableFactor::Table {
            name, alias: None, ..
        } = factor
            && let Some(written) = name_position(name).and_then(|at| spellings.get(&at))
            && *written != self.parts
        {
            self.written = Some(written.clone());
        }
        self
    }

    /// Whether `qualifier` equals the trailing parts of one of the names, ignoring case unless
    /// `exact`.
    pub(crate) fn named_by(&self, qualifier: &[Ident], exact: bool) -> bool {
        let ends_with = |name: &[String]| {
            let Some(start) = name.len().checked_sub(qualifier.len()) else {
                return false;
            };
            name[start..].iter().zip(qualifier).all(|(part, ident)| {
                if exact {
                    *part == ident.value
                } else {
                    part.eq_ignore_ascii_case(&ident.value)
                }
            })
        };
        // a versioned table is qualified by its name alone
        ends_with(split_version(&self.parts).0) || self.written.as_deref().is_some_and(ends_with)
    }
}

/// The relations that the longest leading run of `idents` (leaving at least one part) names,
/// with the run's length. Exact-case matches win over those equal only ignoring case.
pub(crate) fn match_qualifier<'a>(
    idents: &[Ident],
    relations: impl Iterator<Item = &'a RelationName> + Clone,
) -> Option<(Vec<&'a RelationName>, usize)> {
    let start = is_outer_name(idents) as usize;
    (start + 1..idents.len()).rev().find_map(|len| {
        let qualifier = &idents[start..len];
        let matches: Vec<&RelationName> = relations
            .clone()
            .filter(|relation| relation.named_by(qualifier, false))
            .collect();
        let exact: Vec<&RelationName> = matches
            .iter()
            .copied()
            .filter(|relation| relation.named_by(qualifier, true))
            .collect();
        match (exact.is_empty(), matches.is_empty()) {
            (false, _) => Some((exact, len)),
            (true, false) => Some((matches, len)),
            (true, true) => None,
        }
    })
}

/// Error for a qualifier naming several relations in scope.
fn ambiguous_relation_err(qualifier: &str, relations: &[&RelationName]) -> PolarsError {
    // versions of one table share a name, which only aliases tell apart
    let distinct: PlIndexSet<String> = relations
        .iter()
        .map(|r| unversioned_key(&r.key()).to_owned())
        .collect();
    if distinct.len() < relations.len() {
        polars_err!(
            SQLInterface: "ambiguous reference to table \"{}\" (it appears more than once in FROM; give each an alias)",
            qualifier
        )
    } else {
        let names: Vec<String> = distinct.into_iter().collect();
        let (last, init) = names.split_last().unwrap();
        polars_err!(
            SQLInterface: "ambiguous reference to table \"{}\" (use: {} or {})",
            qualifier, init.join(", "), last
        )
    }
}

/// Casts an `ASOF JOIN` key pair to one dtype. Temporal keys of different dtypes become Int128
/// counts of the finest time unit: a common temporal dtype would lose either precision (with the
/// coarser unit) or range (with the finer unit).
#[cfg(feature = "asof_join")]
fn asof_key_pair(
    l: Expr,
    l_dtype: &DataType,
    r: Expr,
    r_dtype: &DataType,
) -> PolarsResult<(Expr, Expr)> {
    if l_dtype == r_dtype {
        return Ok((l, r));
    }
    if let Some((l_to, r_to)) = align_operand_time_zones(l_dtype, r_dtype, false, false) {
        let (l, r) = (
            cast_time_zone(l, l_dtype, &l_to),
            cast_time_zone(r, r_dtype, &r_to),
        );
        return asof_key_pair(l, &l_to, r, &r_to);
    }
    let supertype = try_get_supertype(l_dtype, r_dtype)?;
    if !matches!(supertype, DataType::Datetime(..) | DataType::Duration(_)) {
        return Ok((l.cast(supertype.clone()), r.cast(supertype)));
    }
    let ticks_per_second = |tu: TimeUnit| -> i64 {
        match tu {
            TimeUnit::Nanoseconds => 1_000_000_000,
            TimeUnit::Microseconds => 1_000_000,
            TimeUnit::Milliseconds => 1_000,
        }
    };
    let unit = [l_dtype, r_dtype]
        .into_iter()
        .filter_map(|dtype| match dtype {
            DataType::Datetime(tu, _) | DataType::Duration(tu) => Some(*tu),
            _ => None,
        })
        .max_by_key(|tu| ticks_per_second(*tu))
        .unwrap_or(TimeUnit::Milliseconds);
    let to_ticks = |e: Expr, dtype: &DataType| -> Expr {
        let (e, ticks_per_value) = match (dtype, &supertype) {
            (DataType::Datetime(tu, _) | DataType::Duration(tu), _) => {
                (e, ticks_per_second(unit) / ticks_per_second(*tu))
            },
            // Milliseconds hold every date without overflow.
            (DataType::Date, DataType::Datetime(_, tz)) => (
                e.cast(DataType::Datetime(TimeUnit::Milliseconds, tz.clone())),
                ticks_per_second(unit) / ticks_per_second(TimeUnit::Milliseconds),
            ),
            (_, DataType::Datetime(_, tz)) => (e.cast(DataType::Datetime(unit, tz.clone())), 1),
            _ => (e.cast(DataType::Duration(unit)), 1),
        };
        e.to_physical().cast(DataType::Int128) * lit(ticks_per_value)
    };
    Ok((to_ticks(l, l_dtype), to_ticks(r, r_dtype)))
}

/// The `WITH ORDINALITY` column of an `UNNEST` of `n_values` arrays: its alias or `ordinality`.
fn ordinality_name(alias: &TableAlias, n_values: usize) -> PlSmallStr {
    alias
        .columns
        .get(n_values)
        .map(|c| c.name.value.as_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("ordinality")
        .into()
}

/// Extract column names from a USING clause in a JoinOperator (if present).
fn get_using_cols(op: &JoinOperator) -> Option<impl Iterator<Item = String> + '_> {
    use JoinOperator::*;
    match op {
        Join(JoinConstraint::Using(cols))
        | Inner(JoinConstraint::Using(cols))
        | Left(JoinConstraint::Using(cols))
        | LeftOuter(JoinConstraint::Using(cols))
        | Right(JoinConstraint::Using(cols))
        | RightOuter(JoinConstraint::Using(cols))
        | FullOuter(JoinConstraint::Using(cols))
        | Semi(JoinConstraint::Using(cols))
        | Anti(JoinConstraint::Using(cols))
        | LeftSemi(JoinConstraint::Using(cols))
        | LeftAnti(JoinConstraint::Using(cols))
        | RightSemi(JoinConstraint::Using(cols))
        | RightAnti(JoinConstraint::Using(cols))
        | AsOf {
            constraint: JoinConstraint::Using(cols),
            ..
        } => Some(cols.iter().filter_map(|c| {
            c.0.first()
                .and_then(|p| p.as_ident())
                .map(|i| i.value.clone())
        })),
        _ => None,
    }
}

/// Look up a relation name, falling back to the only case-insensitive match (error if several).
fn get_ignoring_case<'a, V>(
    map: &'a PlHashMap<String, V>,
    name: &str,
) -> PolarsResult<Option<&'a V>> {
    Ok(key_ignoring_case(map, name)?.map(|key| &map[key]))
}

/// The key of `map` that `name` refers to: an exact match, else the only key equal to it
/// ignoring case. Several keys equal to it ignoring case are an error.
fn key_ignoring_case<'a, V>(
    map: &'a PlHashMap<String, V>,
    name: &str,
) -> PolarsResult<Option<&'a String>> {
    if let Some((key, _)) = map.get_key_value(name) {
        return Ok(Some(key));
    }
    let mut matches = map.keys().filter(|key| key.eq_ignore_ascii_case(name));
    let first = matches.next();
    if matches.next().is_some() {
        let mut names: Vec<String> = map
            .keys()
            .filter(|key| key.eq_ignore_ascii_case(name))
            .map(|key| format!("'{key}'"))
            .collect();
        names.sort();
        polars_bail!(
            SQLInterface: "relation '{}' matches more than one table ignoring case ({}); write the name with its exact case",
            name, names.join(", ")
        );
    }
    Ok(first)
}

/// Prefix for the internal outer columns produced by correlated-subquery decorrelation.
pub(crate) const CORRELATED_COL_PREFIX: &str = "__POLARS_CORR_";

pub(crate) fn is_correlated_result_col(name: &str) -> bool {
    name.starts_with(CORRELATED_COL_PREFIX)
}

/// The prefix of the columns that only a qualified name reads: the left keys of a USING join
/// that `merge_using_keys` replaces, and the lists that `process_unnest_lateral` replaces.
static HIDDEN_FROM_COL_PREFIX: LazyLock<String> =
    LazyLock::new(|| internal_name("__POLARS_HIDDEN_FROM"));

fn hidden_from_column() -> String {
    format!("{}{}", *HIDDEN_FROM_COL_PREFIX, unique_column_name())
}

pub(crate) fn is_hidden_from_column(name: &str) -> bool {
    name.starts_with(HIDDEN_FROM_COL_PREFIX.as_str())
}

/// The relations of a `FROM` (see `factor_relations`).
pub(crate) fn declared_relations(
    from: &[TableWithJoins],
    spellings: &CatalogSpellings,
) -> Vec<RelationName> {
    from.iter()
        .flat_map(|tbl| factor_relations(kept_factors(tbl).into_iter(), spellings))
        .collect()
}

/// Whether a join returns the columns of its left and of its right input.
pub(crate) fn join_keeps_inputs(op: &JoinOperator) -> (bool, bool) {
    match op {
        JoinOperator::Semi(_)
        | JoinOperator::LeftSemi(_)
        | JoinOperator::Anti(_)
        | JoinOperator::LeftAnti(_) => (true, false),
        JoinOperator::RightSemi(_) | JoinOperator::RightAnti(_) => (false, true),
        _ => (true, true),
    }
}

/// The table factors of `tbl` whose columns it returns, as a semi or anti join drops one
/// of its inputs.
pub(crate) fn kept_factors(tbl: &TableWithJoins) -> Vec<&TableFactor> {
    let mut factors = vec![&tbl.relation];
    for join in &tbl.joins {
        let (keep_left, keep_right) = join_keeps_inputs(&join.join_operator);
        if !keep_left {
            factors.clear();
        }
        if keep_right {
            factors.push(&join.relation);
        }
    }
    factors
}

/// The relations that table factors bring into scope. A nested join is flattened rather than
/// bound to its alias, so its own relations are declared too.
pub(crate) fn factor_relations<'a>(
    factors: impl Iterator<Item = &'a TableFactor>,
    spellings: &CatalogSpellings,
) -> Vec<RelationName> {
    let mut names = Vec::new();
    for factor in factors {
        let name = relation_name(factor).map(|name| name.spelled(factor, spellings));
        names.extend(name.clone());
        if let TableFactor::NestedJoin {
            table_with_joins, ..
        } = factor
        {
            // A child named like the join's alias is hidden by it, not a second occurrence.
            let children = declared_relations(std::slice::from_ref(table_with_joins), spellings);
            names.extend(
                children
                    .into_iter()
                    .filter(|child| Some(child) != name.as_ref())
                    .map(|child| RelationName {
                        hidden: child.hidden || name.is_some(),
                        ..child
                    }),
            );
        }
    }
    names
}

/// The name a relation is known by: its alias, else its full (possibly qualified) name.
pub(crate) fn get_table_name(factor: &TableFactor) -> Option<String> {
    relation_name(factor).map(|name| name.key())
}

/// The name a relation is known by, in parts (see `RelationName`).
pub(crate) fn relation_name(factor: &TableFactor) -> Option<RelationName> {
    let alias = |alias: &Option<TableAlias>| {
        alias
            .as_ref()
            .map(|a| RelationName::new(vec![a.name.value.clone()]))
    };
    match factor {
        TableFactor::Table { name, alias: a, .. }
        | TableFactor::Function { name, alias: a, .. } => alias(a).or_else(|| {
            let parts = name.0.iter().filter_map(|p| p.as_ident());
            Some(RelationName::new(parts.map(|i| i.value.clone()).collect()))
        }),
        TableFactor::Derived { alias: a, .. }
        | TableFactor::NestedJoin { alias: a, .. }
        | TableFactor::TableFunction { alias: a, .. }
        | TableFactor::UNNEST { alias: a, .. }
        | TableFactor::Pivot { alias: a, .. }
        | TableFactor::Unpivot { alias: a, .. } => alias(a),
        _ => None,
    }
}

/// A number, a negated number, or either in parentheses.
fn is_ordinal_literal(e: &SQLExpr) -> bool {
    match e {
        SQLExpr::Value(ValueWithSpan {
            value: SQLValue::Number(..),
            ..
        }) => true,
        SQLExpr::UnaryOp {
            op: SQLUnaryOperator::Minus,
            expr,
        } => matches!(
            **expr,
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::Number(..),
                ..
            })
        ),
        _ => false,
    }
}

/// SELECT outputs that ORDER BY reaches under another name: output name -> frame column.
type OutputAliases = PlHashMap<PlSmallStr, PlSmallStr>;

/// The bare name that is the whole ORDER BY item, also in parentheses.
fn whole_item_name(e: &SQLExpr) -> Option<&str> {
    match e {
        SQLExpr::Identifier(ident) => Some(ident.value.as_str()),
        SQLExpr::Nested(inner) => whole_item_name(inner),
        _ => None,
    }
}

/// The frame column of the SELECT output that `e` names as a whole ORDER BY item, as in
/// `ORDER BY b` or `ORDER BY (b)`.
fn whole_item_alias<'a>(e: &SQLExpr, output_aliases: &'a OutputAliases) -> Option<&'a PlSmallStr> {
    whole_item_name(e).and_then(|name| output_aliases.get(name))
}

/// The column names (`b`, `t.b`, `b.x`) and named-window references that `expr` reads
/// outside its subqueries.
#[derive(Default)]
struct ColumnReads {
    columns: Vec<Vec<Ident>>,
    windows: Vec<WindowType>,
}

fn column_reads_outside_subqueries(expr: &SQLExpr) -> ColumnReads {
    #[derive(Default)]
    struct Reads {
        query_depth: usize,
        reads: ColumnReads,
    }
    impl sqlparser::ast::Visitor for Reads {
        type Break = ();

        fn pre_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
            self.query_depth += 1;
            ControlFlow::Continue(())
        }

        fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
            self.query_depth -= 1;
            ControlFlow::Continue(())
        }

        fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
            if self.query_depth > 0 {
                return ControlFlow::Continue(());
            }
            match expr {
                SQLExpr::Identifier(ident) => self.reads.columns.push(vec![ident.clone()]),
                SQLExpr::CompoundIdentifier(idents) => self.reads.columns.push(idents.clone()),
                SQLExpr::Function(function) => match &function.over {
                    Some(window @ WindowType::NamedWindow(_)) => {
                        self.reads.windows.push(window.clone())
                    },
                    Some(window @ WindowType::WindowSpec(spec)) if spec.window_name.is_some() => {
                        self.reads.windows.push(window.clone())
                    },
                    _ => {},
                },
                _ => {},
            }
            ControlFlow::Continue(())
        }
    }
    let mut reads = Reads::default();
    let _ = dyn_visit::visit(expr, &mut reads);
    reads.reads
}

/// Whether output `expr`, named `name`, would replace a different column of the frame.
fn shadows_input_column(expr: &Expr, name: &PlSmallStr, schema: &Schema) -> bool {
    fn reads_only(expr: &Expr, name: &PlSmallStr) -> bool {
        match expr {
            Expr::Column(n) => n == name,
            Expr::Alias(inner, _) => reads_only(inner, name),
            _ => false,
        }
    }
    schema.contains(name) && !reads_only(expr, name)
}

/// A name for the `i`-th SELECT output that is not `taken`. It depends only on the
/// position, so equal subplans stay equal.
fn hidden_output_name(i: usize, taken: impl Fn(&str) -> bool) -> PlSmallStr {
    hidden_name("__POLARS_OUTPUT_", i, taken)
}

/// `{prefix}{i}`, with leading underscores until it is not `taken`.
fn hidden_name(prefix: &str, i: usize, taken: impl Fn(&str) -> bool) -> PlSmallStr {
    let mut name = format_pl_smallstr!("{prefix}{i}");
    while taken(&name) {
        name = format_pl_smallstr!("_{name}");
    }
    name
}

/// The DISTINCT ON key columns of a SELECT, and which of them are helper columns to drop.
#[derive(Default)]
struct DistinctOnKeys {
    names: Vec<PlSmallStr>,
    helpers: Vec<PlSmallStr>,
}

/// Check if an expression is a simple column reference (with optional alias) to the given name.
fn is_simple_col_ref(expr: &Expr, col_name: &PlSmallStr) -> bool {
    match expr {
        Expr::Column(n) => n == col_name,
        Expr::Alias(inner, _) => matches!(inner.as_ref(), Expr::Column(n) if n == col_name),
        _ => false,
    }
}

/// Check that a LIMIT/OFFSET/FETCH value is one value for the whole query: outside its
/// subqueries it reads no column and has no aggregate, window, user-defined or `UNNEST` call.
fn check_query_independent_value(expr: &SQLExpr, ctx: &SQLContext) -> PolarsResult<()> {
    struct Check<'a> {
        ctx: &'a SQLContext,
        subquery_depth: usize,
    }

    impl sqlparser::ast::Visitor for Check<'_> {
        type Break = ();

        fn pre_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
            self.subquery_depth += 1;
            ControlFlow::Continue(())
        }

        fn post_visit_query(&mut self, _query: &Query) -> ControlFlow<()> {
            self.subquery_depth -= 1;
            ControlFlow::Continue(())
        }

        fn pre_visit_expr(&mut self, expr: &SQLExpr) -> ControlFlow<()> {
            if self.subquery_depth > 0 {
                return ControlFlow::Continue(());
            }
            let is_valid = match expr {
                SQLExpr::Identifier(_)
                | SQLExpr::CompoundIdentifier(_)
                | SQLExpr::Wildcard(_)
                | SQLExpr::QualifiedWildcard(..) => false,
                SQLExpr::Function(function) => {
                    function.over.is_none()
                        && !PolarsSQLFunctions::try_from_sql(function, self.ctx).is_ok_and(|f| {
                            f.is_builtin_aggregate()
                                || matches!(
                                    f,
                                    PolarsSQLFunctions::Udf(_) | PolarsSQLFunctions::Explode
                                )
                        })
                },
                _ => true,
            };
            if is_valid {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        }
    }

    let mut check = Check {
        ctx,
        subquery_depth: 0,
    };
    polars_ensure!(
        dyn_visit::visit(expr, &mut check).is_continue(),
        SQLSyntax: "LIMIT/OFFSET/FETCH must be one value for the query, found {}", expr
    );
    Ok(())
}

/// The position in `projection` of the item that is `expr`, if each item before it gives one
/// column.
fn repeated_select_item(expr: &SQLExpr, projection: &[SelectItem]) -> Option<usize> {
    projection
        .iter()
        .map_while(|item| match item {
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. }
                if !selects_columns(e) =>
            {
                Some(e)
            },
            _ => None,
        })
        .position(|item| strip_nested(item) == strip_nested(expr))
}

/// Reject a parsed expression that still carries an unresolved subquery, so that a
/// clause which doesn't resolve them reports that in SQL terms.
fn reject_unresolved_subquery(expr: &Expr, clause: &str) -> PolarsResult<()> {
    polars_ensure!(
        !has_expr(expr, |e| matches!(e, Expr::SubPlan(_, _))),
        SQLInterface: "subqueries are not currently supported in the {} clause", clause
    );
    Ok(())
}

/// Strip the outer alias from an expression (if present) for expression equality comparison.
/// Remove every alias, so a join key or predicate names the underlying column.
fn strip_join_aliases(expr: Expr) -> Expr {
    expr.map_expr(|e| match e {
        Expr::Alias(inner, _) => Arc::unwrap_or_clone(inner),
        e => e,
    })
}

pub(crate) fn strip_outer_alias(expr: &Expr) -> Expr {
    if let Expr::Alias(inner, _) = expr {
        inner.as_ref().clone()
    } else {
        expr.clone()
    }
}

/// Reduce decorrelated correlated-subquery columns, which hold one value per input row,
/// to the single value they take within a group. An aggregate reads them per row, and a group
/// key has one value already.
fn reduce_correlated_cols_in_group_context(expr: Expr, is_key: &dyn Fn(&Expr) -> bool) -> Expr {
    match expr {
        e if is_key(&e) => e,
        Expr::Column(name) if is_correlated_result_col(&name) => Expr::Column(name).first(),
        e if is_marked_aggregate(&e) => e,
        e => e
            .map_children(
                &mut |c, _| Ok(reduce_correlated_cols_in_group_context(c, is_key)),
                &mut (),
            )
            .unwrap(),
    }
}

/// Which inputs of a join a condition reads.
enum JoinInputs {
    Neither,
    Left,
    Right,
    Both,
    Unknown,
}

/// How a resolved subquery placeholder column should be referenced.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubqueryShape {
    /// `col(<placeholder>).first()` -- a scalar, for filter and aggregation contexts.
    Scalar,
    /// `col(<placeholder>)` -- the same value at the frame's height, for contexts that
    /// reject a length-1 series, such as sorting.
    Broadcast,
}

/// Read the resolved scalar subqueries in the inputs of the windows of `expr`, and those in
/// `read_per_row` in its aggregates, as their column, which holds the value on every row:
/// these functions read one value per row.
fn broadcast_subqueries_in_inputs(
    expr: Expr,
    subquery_names: &PlHashSet<PlSmallStr>,
    read_per_row: &PlHashSet<PlSmallStr>,
) -> Expr {
    fn broadcast(
        expr: Expr,
        in_window: bool,
        in_aggregate: bool,
        subquery_names: &PlHashSet<PlSmallStr>,
        read_per_row: &PlHashSet<PlSmallStr>,
    ) -> Expr {
        match expr {
            Expr::Agg(AggExpr::First(inner))
                if matches!(
                    inner.as_ref(),
                    Expr::Column(name) if subquery_names.contains(name)
                        && (in_window || (in_aggregate && read_per_row.contains(name)))
                ) =>
            {
                Arc::unwrap_or_clone(inner)
            },
            e => {
                let in_window = in_window || matches!(e, Expr::Over { .. });
                let in_aggregate = in_aggregate || is_marked_aggregate(&e);
                e.map_children(
                    &mut |c, _| {
                        Ok(broadcast(
                            c,
                            in_window,
                            in_aggregate,
                            subquery_names,
                            read_per_row,
                        ))
                    },
                    &mut (),
                )
                .unwrap()
            },
        }
    }
    if subquery_names.is_empty() {
        return expr;
    }
    broadcast(expr, false, false, subquery_names, read_per_row)
}

/// Replace every resolved scalar subquery in `expr` with a scalar literal, so the
/// expression can be height-classified on its own terms. The result is only inspected
/// for its shape, never evaluated.
fn without_resolved_subqueries(expr: &Expr, subquery_names: &PlHashSet<PlSmallStr>) -> Expr {
    expr.clone().map_expr(|e| {
        let is_placeholder = matches!(
            &e,
            Expr::Agg(AggExpr::First(inner))
                if matches!(inner.as_ref(), Expr::Column(n) if subquery_names.contains(n))
        );
        if is_placeholder { lit(1i32) } else { e }
    })
}

/// Drop the placeholder columns `process_subqueries` added to the frame.
fn drop_subquery_placeholders(lf: LazyFrame, names: PlHashSet<PlSmallStr>) -> LazyFrame {
    if names.is_empty() {
        return lf;
    }
    lf.drop(Selector::ByName {
        names: names.into_iter().collect(),
        strict: true,
    })
}

/// Resolve a SELECT alias to its underlying expression (for use in GROUP BY).
///
/// Returns the expression WITH alias if the name matches a projection alias and is NOT a column
/// that exists in the schema; otherwise returns `None` to use the default/standard resolution.
fn resolve_select_alias(name: &str, projections: &[Expr], schema: &Schema) -> Option<Expr> {
    // Original columns take precedence over SELECT aliases
    if schema.contains(name) {
        return None;
    }
    // Find a projection with this alias and return its expression (preserving the alias)
    projections.iter().find_map(|p| match p {
        Expr::Alias(inner, alias) if alias.as_str() == name => {
            Some(inner.as_ref().clone().alias(alias.clone()))
        },
        _ => None,
    })
}

/// Check if all columns referred to in a Polars expression exist in the given Schema.
fn expr_cols_all_in_schema(expr: &Expr, schema: &Schema) -> bool {
    let mut found_cols = false;
    let mut all_in_schema = true;
    for e in expr.into_iter() {
        if let Expr::Column(name) = e {
            found_cols = true;
            if !schema.contains(name.as_str()) {
                all_in_schema = false;
                break;
            }
        }
    }
    found_cols && all_in_schema
}

/// Determine which parsed join expressions actually belong in `left_on` and which in `right_on`.
///
/// This needs to be handled carefully because in SQL joins you can write "join on" constraints
/// either way round, and in joins with more than two tables you can also join against an earlier
/// table (e.g.: you could be joining `df1` to `df2` to `df3`, but the final join condition where
/// we join `df2` to `df3` could refer to `df1.a = df3.b`); this takes a little more work to
/// resolve as our native `join` function operates on only two tables at a time.
///
/// An operand can also be constant (`ON df1.x = df2.x AND df2.flag = 'y'`), in which case it has
/// no table of its own and takes whichever side the other operand does not.
fn determine_left_right_join_on(
    ctx: &mut SQLContext,
    expr_left: &SQLExpr,
    expr_right: &SQLExpr,
    tbl_left: &TableInfo,
    tbl_right: &TableInfo,
    join_schema: &Schema,
) -> PolarsResult<(Vec<Expr>, Vec<Expr>)> {
    // parse, removing any aliases that may have been added by `resolve_column`
    // (called inside `parse_sql_expr`) as we need the actual/underlying col
    let refers_to = |expr: &SQLExpr, tbl: &TableInfo| {
        tbl.relations
            .iter()
            .any(|name| expr_refers_to_table(expr, name, &ctx.active_relations))
    };
    let left_refs = (
        refers_to(expr_left, tbl_left),
        refers_to(expr_left, tbl_right),
    );
    let right_refs = (
        refers_to(expr_right, tbl_left),
        refers_to(expr_right, tbl_right),
    );
    // an operand's dtypes come from the table it names; the merged schema keeps the left
    // dtype for a column name that exists in both tables
    let operand_schema = |refs: (bool, bool)| -> &Schema {
        match refs {
            (true, false) => &tbl_left.schema,
            (false, true) => &tbl_right.schema,
            _ => join_schema,
        }
    };
    let (left_schema, right_schema) = (operand_schema(left_refs), operand_schema(right_refs));
    let left_on = strip_join_aliases(parse_sql_expr(expr_left, ctx, Some(left_schema))?);
    let right_on = strip_join_aliases(parse_sql_expr(expr_right, ctx, Some(right_schema))?);
    let (left_on, right_on) = convert_int_literal_for_string(
        left_on,
        right_on,
        |e| is_string_expr(e, left_schema),
        |e| is_string_expr(e, right_schema),
    );

    // a constant operand is a literal, or any other expression referencing no column (such as
    // `UPPER('it')`); it can be evaluated against either input, so it has no table affinity
    let (left_is_const, right_is_const) = (
        !expr_references_any_column(expr_left),
        !expr_references_any_column(expr_right),
    );

    // ------------------------------------------------------------------
    // simple/typical case: can fully resolve SQL-level table references
    // ------------------------------------------------------------------
    // if the SQL-level references unambiguously indicate table ownership, we're done
    match (left_refs, right_refs) {
        // standard: left expr → left table, right expr → right table
        ((true, false), (false, true)) => return Ok((vec![left_on], vec![right_on])),
        // reversed: left expr → right table, right expr → left table
        ((false, true), (true, false)) => return Ok((vec![right_on], vec![left_on])),
        // qualified column vs constant: the qualifier alone settles it (note that this also
        // covers a column name that is present in *both* schemas, which schema-based
        // resolution below cannot disambiguate)
        ((true, false), _) if right_is_const => return Ok((vec![left_on], vec![right_on])),
        ((false, true), _) if right_is_const => return Ok((vec![right_on], vec![left_on])),
        (_, (false, true)) if left_is_const => return Ok((vec![left_on], vec![right_on])),
        (_, (true, false)) if left_is_const => return Ok((vec![right_on], vec![left_on])),
        // unsupported: one side references *both* tables
        ((true, true), _) | (_, (true, true)) if tbl_left.name != tbl_right.name => {
            polars_bail!(
               SQLInterface: "unsupported join condition: {} side references both '{}' and '{}'",
               if left_refs.0 && left_refs.1 {
                    "left"
                } else {
                    "right"
                }, tbl_left.name, tbl_right.name
            )
        },
        // fall through to the more involved col/ref resolution
        _ => {},
    }

    // ------------------------------------------------------------------
    // more involved: additionally employ schema-based column resolution
    // (applies to unqualified columns and/or chained joins)
    // ------------------------------------------------------------------
    // a constant resolves against either schema, so we report it as belonging to both and let
    // the arms below take the side that the other (schema-unique) operand leaves free
    let cols_in_schemas = |expr: &Expr, is_const: bool| {
        if is_const {
            (true, true)
        } else {
            (
                expr_cols_all_in_schema(expr, &tbl_left.schema),
                expr_cols_all_in_schema(expr, &tbl_right.schema),
            )
        }
    };
    let left_on_cols_in = cols_in_schemas(&left_on, left_is_const);
    let right_on_cols_in = cols_in_schemas(&right_on, right_is_const);

    match (left_on_cols_in, right_on_cols_in) {
        // each expression's columns exist in exactly one schema
        ((true, false), (false, true)) => Ok((vec![left_on], vec![right_on])),
        ((false, true), (true, false)) => Ok((vec![right_on], vec![left_on])),
        // one expression is in both schemas (or is constant) and the other in only one;
        // the unique one decides, and the ambiguous one takes the remaining side
        ((true, true), (true, false)) => Ok((vec![right_on], vec![left_on])),
        ((true, true), (false, true)) => Ok((vec![left_on], vec![right_on])),
        ((true, false), (true, true)) => Ok((vec![left_on], vec![right_on])),
        ((false, true), (true, true)) => Ok((vec![right_on], vec![left_on])),
        // pass through as-is
        _ => Ok((vec![left_on], vec![right_on])),
    }
}

/// Returns `(left_on, right_on, join_where_predicates)`.
///
/// - Equi-conditions (`=`) are returned as paired `left_on`/`right_on` entries.
/// - Any other condition is returned as a `join_where` predicate that references columns
///   using their merged-schema names (right columns that conflict with the left schema are
///   suffixed).
fn process_join_on(
    ctx: &mut SQLContext,
    sql_expr: &SQLExpr,
    tbl_left: &TableInfo,
    tbl_right: &TableInfo,
) -> PolarsResult<(Vec<Expr>, Vec<Expr>, Vec<Expr>)> {
    match sql_expr {
        SQLExpr::BinaryOp { left, op, right } => match op {
            SQLBinaryOperator::And => {
                let (mut left_i, mut right_i, mut preds_i) =
                    process_join_on(ctx, left, tbl_left, tbl_right)?;
                let (mut left_j, mut right_j, mut preds_j) =
                    process_join_on(ctx, right, tbl_left, tbl_right)?;
                left_i.append(&mut left_j);
                right_i.append(&mut right_j);
                preds_i.append(&mut preds_j);
                Ok((left_i, right_i, preds_i))
            },
            SQLBinaryOperator::Eq => {
                // Both operands read the same input: not a key pair but a condition on
                // that input.
                let left_input = join_operand_input(ctx, left, tbl_left, tbl_right);
                if left_input.is_some()
                    && left_input == join_operand_input(ctx, right, tbl_left, tbl_right)
                {
                    return process_join_predicate(ctx, sql_expr, tbl_left, tbl_right);
                }
                // An operand that reads both inputs is no key, but a condition on the
                // joined rows.
                let inputs =
                    [left, right].map(|e| ctx.conjunct_join_inputs(e, tbl_left, tbl_right));
                if inputs.iter().any(|i| matches!(i, JoinInputs::Both))
                    && !inputs.iter().any(|i| matches!(i, JoinInputs::Unknown))
                    && ctx.is_joined_rows_condition(sql_expr, tbl_left, tbl_right)?
                {
                    return process_join_predicate(ctx, sql_expr, tbl_left, tbl_right);
                }
                let join_schema = build_join_schema(tbl_left, tbl_right)?;
                let (l, r) = determine_left_right_join_on(
                    ctx,
                    left,
                    right,
                    tbl_left,
                    tbl_right,
                    &join_schema,
                )?;
                Ok((l, r, vec![]))
            },
            _ => process_join_predicate(ctx, sql_expr, tbl_left, tbl_right),
        },
        SQLExpr::Nested(expr) => process_join_on(ctx, expr, tbl_left, tbl_right),
        _ => process_join_predicate(ctx, sql_expr, tbl_left, tbl_right),
    }
}

/// Which input of a join `expr` reads: `Some(true)` for the left input, `Some(false)` for
/// the right one, and `None` if it reads both, neither, or a column found in both.
fn join_operand_input(
    ctx: &SQLContext,
    expr: &SQLExpr,
    tbl_left: &TableInfo,
    tbl_right: &TableInfo,
) -> Option<bool> {
    let refers_to = |tbl: &TableInfo| {
        tbl.relations
            .iter()
            .any(|name| expr_refers_to_table(expr, name, &ctx.active_relations))
    };
    let in_schemas = match (refers_to(tbl_left), refers_to(tbl_right)) {
        (false, false) => (
            sql_expr_cols_all_in_schema(expr, &tbl_left.schema),
            sql_expr_cols_all_in_schema(expr, &tbl_right.schema),
        ),
        refs => refs,
    };
    match in_schemas {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

/// Parse a join condition other than a plain equality into a `join_where` predicate over
/// the joined frame, where right-table columns that also exist in the left table carry a suffix.
fn process_join_predicate(
    ctx: &mut SQLContext,
    sql_expr: &SQLExpr,
    tbl_left: &TableInfo,
    tbl_right: &TableInfo,
) -> PolarsResult<(Vec<Expr>, Vec<Expr>, Vec<Expr>)> {
    let suffix = join_suffix(&tbl_right.name);
    let conflicts = |name: &str| tbl_left.schema.contains(name) && tbl_right.schema.contains(name);

    let mut joined_schema = build_join_schema(tbl_left, tbl_right)?;
    for (name, dtype) in tbl_right.schema.iter().filter(|(name, _)| conflicts(name)) {
        joined_schema.with_column(
            PlSmallStr::from_string(format!("{name}{suffix}")),
            dtype.clone(),
        );
    }

    // `right_table.col` -> `col:right_table` when the name is also a left column
    let mut sql_expr = sql_expr.clone();
    let _ = visit_expressions_mut(&mut sql_expr, |e| {
        if let SQLExpr::CompoundIdentifier(idents) = e
            && let Ok(Some((name, len))) = ctx.resolve_qualifier(idents)
            && name == tbl_right.name.as_str()
            && conflicts(&idents[len].value)
        {
            let suffixed = Ident::new(format!("{}{suffix}", idents[len].value));
            idents.splice(0..=len, [suffixed]);
            if idents.len() == 1 {
                *e = SQLExpr::Identifier(idents.pop().unwrap());
            }
        }
        ControlFlow::<()>::Continue(())
    });
    let predicate = strip_join_aliases(parse_sql_expr(&sql_expr, ctx, Some(&joined_schema))?);
    Ok((vec![], vec![], vec![predicate]))
}

/// Check that a QUALIFY predicate reads a window function, directly or through a SELECT
/// alias. An alias holds a window when its item has one or reads an alias that holds one.
fn check_qualify(qualify: &SQLExpr, projection: &[SelectItem]) -> PolarsResult<()> {
    let (has_window_fns, column_refs) = QualifyExpression::analyze(qualify);
    let mut window_aliases: PlHashSet<String> = PlHashSet::new();
    for item in projection {
        let aliases = item_aliases(
            item,
            |expr| {
                Ok(expr_has_window_functions(expr)
                    || (!window_aliases.is_empty()
                        && QualifyExpression::analyze(expr)
                            .1
                            .iter()
                            .any(|name| window_aliases.contains(name))))
            },
            |idents| window_aliases.contains(&idents[0].value),
        )?;
        for (alias, holds) in aliases {
            if holds {
                window_aliases.insert(alias.to_owned());
            }
        }
    }
    let references_window_alias = column_refs.iter().any(|name| window_aliases.contains(name));
    polars_ensure!(
        has_window_fns || references_window_alias,
        SQLSyntax: "QUALIFY clause must reference window functions either explicitly or via SELECT aliases"
    );
    Ok(())
}

/// Every `RANDOM()` call is its own draw. A GROUP BY key, or an ORDER BY or DISTINCT ON item that
/// repeats a SELECT item, could be read as that item, so these raise rather than draw again.
fn check_random_items(
    ctx: &SQLContext,
    select: &Select,
    query_order_by: &Option<OrderBy>,
) -> PolarsResult<()> {
    polars_ensure!(
        !contains_random(&select.group_by, false),
        SQLInterface: "RANDOM() in GROUP BY is not supported; group by a SELECT alias instead"
    );
    let order_by = match query_order_by {
        Some(OrderBy {
            kind: OrderByKind::Expressions(order_by),
            ..
        }) => order_by.as_slice(),
        _ => &[],
    };
    let distinct_on = match &select.distinct {
        Some(Distinct::On(keys)) => keys.as_slice(),
        _ => &[],
    };
    let key = |e: &SQLExpr| {
        let mut e = e;
        while let SQLExpr::Nested(inner) = e {
            e = inner;
        }
        e.to_string().to_lowercase()
    };
    let is_drawn = |e: &SQLExpr| contains_random(e, false) || ctx.has_subquery_per_outer_row(e);
    let items = order_by.iter().map(|item| &item.expr).chain(distinct_on);
    for item in items.filter(|e| is_drawn(e)) {
        let item_key = key(item);
        let repeats_select_item = select.projection.iter().any(|p| match p {
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
                key(e) == item_key
            },
            _ => false,
        });
        polars_ensure!(
            !repeats_select_item,
            SQLInterface: "RANDOM() in an ORDER BY or DISTINCT ON item that repeats a SELECT item is not supported; use its alias instead"
        );
    }
    Ok(())
}

/// Stores the values of each `RANDOM()` in `exprs`, which run per group, in a column of `lf`.
/// They depend on the row index, which starts at 0 in every group. `schema` is that of `lf`.
fn draw_random_before_grouping<'a>(
    lf: LazyFrame,
    exprs: impl Iterator<Item = &'a mut Expr>,
    schema: &Schema,
) -> PolarsResult<LazyFrame> {
    let mut draws: Vec<(Expr, PlSmallStr)> = Vec::new();
    for expr in exprs {
        if !has_expr(expr, is_random) {
            continue;
        }
        let name = expr.to_field(schema)?.name;
        let drawn = std::mem::take(expr).map_expr(|e| {
            if !is_random(&e) {
                return e;
            }
            let column = match draws.iter().find(|(draw, _)| *draw == e) {
                Some((_, column)) => column.clone(),
                None => {
                    let column = unique_column_name();
                    draws.push((e, column.clone()));
                    column
                },
            };
            col(column)
        });
        *expr = drawn.alias(name);
    }
    if draws.is_empty() {
        return Ok(lf);
    }
    let draws: Vec<Expr> = draws.into_iter().map(|(e, name)| e.alias(name)).collect();
    Ok(lf.with_columns(draws))
}

/// Whether `expr` yields one value independent of any input frame.
fn is_constant(expr: &Expr) -> bool {
    expr.clone()
        .meta()
        .is_input_independent_scalar()
        .unwrap_or(false)
}

fn in_join(error: PolarsError, join: &Join) -> PolarsError {
    locate(
        error,
        SqlLocationKind::Clause("JOIN".to_string()),
        join.span(),
    )
}

/// Build a unified schema from both tables; needed for multi/chained joins where suffixed
/// intermediary/joined cols aren't in an existing schema.
fn build_join_schema(tbl_left: &TableInfo, tbl_right: &TableInfo) -> PolarsResult<Schema> {
    let mut join_schema = Schema::with_capacity(tbl_left.schema.len() + tbl_right.schema.len());
    for (name, dtype) in tbl_left.schema.iter() {
        join_schema.insert_at_index(join_schema.len(), name.clone(), dtype.clone())?;
    }
    for (name, dtype) in tbl_right.schema.iter() {
        if !join_schema.contains(name) {
            join_schema.insert_at_index(join_schema.len(), name.clone(), dtype.clone())?;
        }
    }
    Ok(join_schema)
}

/// Rename columns in `expr` that appear in *both* table schemas to their merged-schema
/// (right-side suffixed) names, so they resolve against the joined frame.
fn suffix_conflicting_columns(
    expr: Expr,
    tbl_left: &TableInfo,
    tbl_right: &TableInfo,
    suffix: &str,
) -> Expr {
    expr.map_expr(|e| match e {
        Expr::Column(ref name)
            if tbl_left.schema.contains(name.as_str())
                && tbl_right.schema.contains(name.as_str()) =>
        {
            Expr::Column(PlSmallStr::from_string(format!("{name}{suffix}")))
        },
        other => other,
    })
}

fn process_join_constraint(
    constraint: &JoinConstraint,
    tbl_left: &TableInfo,
    tbl_right: &TableInfo,
    ctx: &mut SQLContext,
) -> PolarsResult<(Vec<Expr>, Vec<Expr>, Vec<Expr>)> {
    match constraint {
        JoinConstraint::On(expr) => {
            let (left_on, right_on, predicates) = process_join_on(ctx, expr, tbl_left, tbl_right)?;
            // `a = b AND b = a` gives the same key pair twice.
            let mut keys: Vec<(Expr, Expr)> = Vec::with_capacity(left_on.len());
            for key in left_on.into_iter().zip(right_on) {
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
            let (left_on, right_on) = keys.into_iter().unzip();
            Ok((left_on, right_on, predicates))
        },
        JoinConstraint::Using(idents) if !idents.is_empty() => {
            let using: Vec<Expr> = idents
                .iter()
                .map(|ObjectName(parts)| {
                    if parts.len() != 1 {
                        polars_bail!(SQLSyntax: "JOIN \"USING\" clause expects simple column names, not qualified names");
                    }
                    match parts[0].as_ident() {
                        Some(ident) => Ok(col(ident.value.as_str())),
                        None => polars_bail!(SQLSyntax: "JOIN \"USING\" clause expects identifiers, not functions"),
                    }
                })
                .collect::<PolarsResult<Vec<_>>>()?;
            Ok((using.clone(), using, vec![]))
        },
        JoinConstraint::Natural => {
            let left_names = tbl_left.schema.iter_names().collect::<PlHashSet<_>>();
            let right_names = tbl_right.schema.iter_names().collect::<PlHashSet<_>>();
            let on: Vec<Expr> = left_names
                .intersection(&right_names)
                .map(|&name| col(name.clone()))
                .collect();
            if on.is_empty() {
                polars_bail!(SQLInterface: "no common columns found for NATURAL JOIN")
            }
            Ok((on.clone(), on, vec![]))
        },
        _ => {
            polars_bail!(SQLInterface: "`{}` join constraints are not supported", kind_of(constraint))
        },
    }
}

/// Flatten a SQL AND-expression tree into individual leaf conditions.
pub(crate) fn flatten_and_conditions(expr: &SQLExpr) -> Vec<&SQLExpr> {
    match expr {
        SQLExpr::BinaryOp {
            left,
            op: SQLBinaryOperator::And,
            right,
        } => {
            let mut conditions = flatten_and_conditions(left);
            conditions.extend(flatten_and_conditions(right));
            conditions
        },
        SQLExpr::Nested(inner) => flatten_and_conditions(inner),
        _ => vec![expr],
    }
}

/// Reconstruct a SQL AND-expression tree from a list of conditions.
/// Fold `conditions` into a single expression joined by `op`; `None` if empty.
pub(crate) fn combine_conditions(
    conditions: Vec<SQLExpr>,
    op: SQLBinaryOperator,
) -> Option<SQLExpr> {
    conditions
        .into_iter()
        .reduce(|left, right| SQLExpr::BinaryOp {
            left: Box::new(left),
            op: op.clone(),
            right: Box::new(right),
        })
}

/// Check if a SQL expression is a join condition (equi or non-equi comparison) that bridges
/// the given left table set and the right table. Operands are matched via qualified table
/// references first, falling back to schema membership for unqualified columns; an operand
/// found in both schemas (or neither) is ambiguous and matches neither side.
fn is_join_comparison(
    expr: &SQLExpr,
    left_tables: &[String],
    right_table: &str,
    deferred_tables: &[String],
    relations: &[RelationName],
    left_schema: &Schema,
    right_schema: &Schema,
) -> bool {
    let refers_to = |expr: &SQLExpr, table: &str| expr_refers_to_table(expr, table, relations);
    // A condition naming a relation joined in a later round stays in the
    // residual WHERE until that relation is present.
    if deferred_tables.iter().any(|table| refers_to(expr, table)) {
        return false;
    }
    // A subquery is not a join key; its correlated columns name outer relations.
    if expr_contains_subquery(expr) {
        return false;
    }
    if let SQLExpr::BinaryOp {
        left,
        op:
            SQLBinaryOperator::Eq
            | SQLBinaryOperator::Lt
            | SQLBinaryOperator::LtEq
            | SQLBinaryOperator::Gt
            | SQLBinaryOperator::GtEq
            | SQLBinaryOperator::NotEq,
        right,
    } = expr
    {
        let operand_side = |operand: &SQLExpr| -> (bool, bool) {
            let refs_right = refers_to(operand, right_table);
            let refs_left = left_tables.iter().any(|t| refers_to(operand, t));
            if refs_right || refs_left {
                (refs_right, refs_left)
            } else {
                let in_right = sql_expr_cols_all_in_schema(operand, right_schema);
                let in_left = sql_expr_cols_all_in_schema(operand, left_schema);
                (in_right && !in_left, in_left && !in_right)
            }
        };

        let (left_is_right, left_is_left) = operand_side(left);
        let (right_is_right, right_is_left) = operand_side(right);

        // One operand must name only a left table and the other only the right one;
        // an operand spanning both stays a filter, as it belongs to neither side.
        (left_is_right && !left_is_left && right_is_left && !right_is_right)
            || (right_is_right && !right_is_left && left_is_left && !left_is_right)
    } else {
        false
    }
}

/// Partition a WHERE clause into join predicates (bridging left tables and the
/// right table) and residual filter conditions.
fn extract_join_predicates(
    where_expr: &Option<SQLExpr>,
    left_tables: &[String],
    right_table: &str,
    deferred_tables: &[String],
    relations: &[RelationName],
    left_schema: &Schema,
    right_schema: &Schema,
) -> (Option<SQLExpr>, Option<SQLExpr>) {
    let Some(expr) = where_expr else {
        return (None, None);
    };
    let conditions = flatten_and_conditions(expr);
    let mut join_conds = Vec::new();
    let mut filter_conds = Vec::new();
    for cond in conditions {
        if is_join_comparison(
            cond,
            left_tables,
            right_table,
            deferred_tables,
            relations,
            left_schema,
            right_schema,
        ) {
            join_conds.push(cond.clone());
        } else {
            filter_conds.push(cond.clone());
        }
    }
    (
        combine_conditions(join_conds, SQLBinaryOperator::And),
        combine_conditions(filter_conds, SQLBinaryOperator::And),
    )
}

/// Extract table identifiers referenced in a SQL query; uses a visitor to
/// collect all table names that appear in FROM clauses, JOINs, TABLE refs
/// in set operations, and subqueries.
pub fn extract_table_identifiers(
    query: &str,
    include_schema: bool,
    unique: bool,
) -> PolarsResult<Vec<String>> {
    let mut tables = Vec::new();
    match iceberg_alter::parse_statements_or_alter(query)? {
        Ok(mut ast) => {
            for stmt in &mut ast {
                take_write_version(stmt)?;
            }
            for stmt in &ast {
                tables.extend(statement_table_identifiers(stmt, include_schema, false));
            }
        },
        Err(OtherStatement::Macro(_) | OtherStatement::Attach(_)) => {},
        Err(OtherStatement::Alter(alter)) => {
            let mut collector = TableIdentifierCollector {
                include_schema,
                ..Default::default()
            };
            let _ = collector.pre_visit_relation(&alter.name);
            tables = collector.tables;
        },
    }
    Ok(if unique {
        tables
            .into_iter()
            .collect::<PlIndexSet<_>>()
            .into_iter()
            .collect()
    } else {
        tables
    })
}

/// The order to register the CTEs of a `WITH RECURSIVE` in, where a CTE may read any other,
/// and whether each CTE reads itself. Each CTE comes after the other CTEs it reads; CTEs that
/// read each other are not supported.
pub(crate) fn recursive_cte_order(with: &With) -> PolarsResult<(Vec<usize>, Vec<bool>)> {
    let names: Vec<String> = with
        .cte_tables
        .iter()
        .map(|cte| cte.alias.name.value.clone())
        .collect();
    let mut seen = PlHashSet::with_capacity(names.len());
    if let Some(name) = names
        .iter()
        .find(|name| !seen.insert(name.to_ascii_lowercase()))
    {
        polars_bail!(SQLInterface: "CTE name '{}' is used more than once", name)
    }
    let mut deps: Vec<PlHashSet<usize>> = with
        .cte_tables
        .iter()
        .map(|cte| referenced_ctes(&cte.query, &names))
        .collect();
    let reads_itself: Vec<bool> = deps
        .iter_mut()
        .enumerate()
        .map(|(idx, deps)| deps.remove(&idx))
        .collect();
    let mut order = Vec::with_capacity(names.len());
    let mut done = vec![false; names.len()];
    while order.len() < names.len() {
        // Keep the written order among the CTEs that are ready.
        let Some(next) =
            (0..names.len()).find(|idx| !done[*idx] && deps[*idx].iter().all(|dep| done[*dep]))
        else {
            let cycle: Vec<&str> = (0..names.len())
                .filter(|idx| !done[*idx])
                .map(|idx| names[idx].as_str())
                .collect();
            polars_bail!(
                SQLInterface: "mutually recursive CTEs are not supported ({})", cycle.join(", ")
            )
        };
        done[next] = true;
        order.push(next);
    }
    Ok((order, reads_itself))
}

/// Table identifiers referenced by a single parsed statement.
fn statement_table_identifiers(
    stmt: &Statement,
    include_schema: bool,
    unique: bool,
) -> Vec<String> {
    let mut collector = TableIdentifierCollector {
        include_schema,
        ..Default::default()
    };
    // the visitor does not come by the table of `COPY <table>`
    if let Statement::Copy {
        source: CopySource::Table { table_name, .. },
        ..
    } = stmt
    {
        let _ = collector.pre_visit_relation(table_name);
    }
    let _ = dyn_visit::visit(stmt, &mut collector);
    if unique {
        collector
            .tables
            .into_iter()
            .collect::<PlIndexSet<_>>()
            .into_iter()
            .collect()
    } else {
        collector.tables
    }
}

/// Strictly cast column `name` of type `dtype` to `to`, aligning struct fields by name first.
fn cast_matching_struct_fields(name: &PlSmallStr, dtype: &DataType, to: &DataType) -> Expr {
    let shape = match_struct_fields(dtype, to, false);
    let expr = col(name.clone());
    let expr = if shape != *dtype {
        expr.cast(shape)
    } else {
        expr
    };
    expr.strict_cast(to.clone())
}

/// The kind of a parsed statement or clause, from its variant name: `CREATE INDEX` for
/// `CreateIndex`.
pub(crate) fn kind_of(node: &impl std::fmt::Debug) -> String {
    let debug = format!("{node:?}");
    let name = debug
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or_default();
    let mut kind = String::new();
    for (i, c) in name.char_indices() {
        if i > 0 && c.is_ascii_uppercase() {
            kind.push(' ');
        }
        kind.push(c.to_ascii_uppercase());
    }
    kind
}

/// The mode that `SET partition_overwrite` gives; any other `SET` is refused.
/// Whether `set` assigns one value to `partition_overwrite`.
fn sets_partition_overwrite(set: &Set) -> bool {
    matches!(
        set,
        Set::SingleAssignment {
            scope: None,
            hivevar: false,
            variable: ObjectName(variable),
            values,
        } if values.len() == 1
            && matches!(variable.as_slice(), [ObjectNamePart::Identifier(name)]
                if name.value.eq_ignore_ascii_case("partition_overwrite"))
    )
}

fn unsupported_set(set: &Set) -> String {
    format!(
        "`{set}` is not supported; the one setting is `SET partition_overwrite = 'dynamic'` (or 'static', the default)"
    )
}

fn partition_overwrite_of(set: &Set) -> PolarsResult<PartitionOverwrite> {
    if sets_partition_overwrite(set)
        && let Set::SingleAssignment { values, .. } = set
        && let [value] = values.as_slice()
    {
        let mode = match value {
            SQLExpr::Identifier(mode) if mode.quote_style.is_none() => mode.value.as_str(),
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::SingleQuotedString(mode),
                ..
            }) => mode.as_str(),
            _ => "",
        };
        if mode.eq_ignore_ascii_case("static") {
            return Ok(PartitionOverwrite::Static);
        }
        if mode.eq_ignore_ascii_case("dynamic") {
            return Ok(PartitionOverwrite::Dynamic);
        }
    }
    polars_bail!(SQLInterface: "{}", unsupported_set(set))
}

/// The leading keywords of transaction statement `statement`: `BEGIN`, `SET TRANSACTION`.
fn transaction_keywords(statement: &Statement) -> String {
    const WORDS: &[&str] = &[
        "ABORT",
        "BEGIN",
        "COMMIT",
        "END",
        "RELEASE",
        "ROLLBACK",
        "SAVEPOINT",
        "SET",
        "START",
        "TRANSACTION",
        "WORK",
    ];
    let text = statement.to_string();
    let words: Vec<&str> = text
        .split_whitespace()
        .take_while(|w| WORDS.contains(w))
        .collect();
    match words.is_empty() {
        true => kind_of(statement),
        false => words.join(" "),
    }
}

/// Whether `stmt` is a query that only reads.
///
/// Any other statement is not, and neither is a query whose body writes, such as `WITH ... INSERT`.
fn is_read_only_query(stmt: &Statement) -> bool {
    match stmt {
        Statement::Query(query) => !matches!(
            query.body.as_ref(),
            SetExpr::Insert(_) | SetExpr::Update(_) | SetExpr::Delete(_) | SetExpr::Merge(_)
        ),
        _ => false,
    }
}

/// An error unless registered table `key` is still at `revision`: it was dropped, or replaced,
/// after `statement` was resolved against it.
fn check_revision(
    table_map: &Tables,
    key: &str,
    revision: u64,
    statement: &str,
) -> PolarsResult<()> {
    match table_map.revision(key) {
        Some(current) if current == revision => Ok(()),
        Some(_) => polars_bail!(
            SQLInterface: "{} of table '{}' failed: the table was replaced while the statement ran", statement, key
        ),
        None => Err(not_registered(statement, key)),
    }
}

fn not_registered(statement: &str, tbl: &str) -> PolarsError {
    polars_err!(SQLInterface: "{} requires a registered table; '{}' is not one", statement, tbl)
}

/// The keys of the entries of `map` that `names` refer to (ignoring case, as in `FROM`), for a
/// `DROP` to remove. `kind` names the entries in errors, e.g. "table". A missing name is an
/// error, unless `if_exists`, which skips it.
fn names_to_drop<V>(
    map: &PlHashMap<String, V>,
    names: &[ObjectName],
    if_exists: bool,
    kind: &str,
) -> PolarsResult<Vec<String>> {
    let mut keys = Vec::with_capacity(names.len());
    for name in names {
        let name = object_name_to_string(name);
        match key_ignoring_case(map, &name)?.cloned() {
            Some(key) => keys.push(key),
            None if if_exists => {},
            None => polars_bail!(SQLInterface: "{} '{}' does not exist", kind, name),
        }
    }
    Ok(keys)
}

/// The names, `IF EXISTS` and `PURGE` of a `DROP` statement, rejecting unsupported modifiers.
fn drop_table_parts(stmt: &Statement) -> PolarsResult<(&[ObjectName], bool, bool)> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Statement::Drop {
        object_type: _,
        names,
        if_exists,
        purge,

        // Unsupported modifiers
        cascade,
        restrict,
        temporary,
        table,
    } = stmt
    else {
        polars_bail!(SQLInterface: "unexpected statement type; expected DROP")
    };
    polars_ensure!(!cascade, SQLInterface: "`DROP ... CASCADE` is not supported");
    polars_ensure!(!restrict, SQLInterface: "`DROP ... RESTRICT` is not supported");
    polars_ensure!(!temporary, SQLInterface: "`DROP TEMPORARY` is not supported");
    polars_ensure!(table.is_none(), SQLInterface: "`DROP ... ON <table>` is not supported");
    Ok((names, *if_exists, *purge))
}

fn create_schema_parts(stmt: &Statement) -> PolarsResult<(&ObjectName, bool, &[SqlOption])> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Statement::CreateSchema {
        schema_name,
        if_not_exists,
        with,

        // Unsupported modifiers
        or_replace,
        options,
        default_collate_spec,
        clone,
    } = stmt
    else {
        polars_bail!(SQLInterface: "unexpected statement type; expected CREATE SCHEMA")
    };
    let SchemaName::Simple(name) = schema_name else {
        polars_bail!(SQLInterface: "`CREATE SCHEMA ... AUTHORIZATION` is not supported")
    };
    polars_ensure!(!or_replace, SQLInterface: "`CREATE OR REPLACE SCHEMA` is not supported");
    polars_ensure!(options.is_none(), SQLInterface: "schema `OPTIONS` clauses are not supported; use `WITH (...)` instead");
    polars_ensure!(default_collate_spec.is_none(), SQLInterface: "`DEFAULT COLLATE` is not supported");
    polars_ensure!(clone.is_none(), SQLInterface: "`CREATE SCHEMA ... CLONE` is not supported");
    Ok((name, *if_not_exists, with.as_deref().unwrap_or_default()))
}

fn drop_schema_parts(stmt: &Statement) -> PolarsResult<(&ObjectName, bool)> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Statement::Drop {
        object_type: _,
        names,
        if_exists,
        // The default: a schema must be empty.
        restrict: _,

        // Unsupported modifiers
        cascade,
        purge,
        temporary,
        table,
    } = stmt
    else {
        polars_bail!(SQLInterface: "unexpected statement type; expected DROP")
    };
    polars_ensure!(!cascade, SQLInterface: "`DROP SCHEMA ... CASCADE` is not supported; drop its tables first");
    polars_ensure!(!purge, SQLInterface: "`DROP SCHEMA ... PURGE` is not supported");
    polars_ensure!(!temporary, SQLInterface: "`DROP TEMPORARY` is not supported");
    polars_ensure!(table.is_none(), SQLInterface: "`DROP ... ON <table>` is not supported");
    let [name] = names.as_slice() else {
        polars_bail!(SQLInterface: "DROP SCHEMA takes one schema name")
    };
    Ok((name, *if_exists))
}

/// The table and `WHERE` of a `DELETE` statement, rejecting unsupported clauses.
fn delete_parts(delete: &Delete) -> PolarsResult<(&TableWithJoins, Option<&SQLExpr>)> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Delete {
        delete_token: _,
        optimizer_hints: _,
        tables,
        from,
        using,
        selection,
        returning,
        output,
        order_by,
        limit,
    } = delete;
    polars_ensure!(tables.is_empty(), SQLInterface: "DELETE expects exactly one table name");
    polars_ensure!(using.is_none(), SQLInterface: "DELETE does not support the USING clause");
    polars_ensure!(returning.is_none(), SQLInterface: "DELETE does not support the RETURNING clause");
    polars_ensure!(output.is_none(), SQLInterface: "DELETE does not support the OUTPUT clause");
    polars_ensure!(limit.is_none(), SQLInterface: "DELETE does not support the LIMIT clause");
    polars_ensure!(order_by.is_empty(), SQLInterface: "DELETE does not support the ORDER BY clause");
    let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) = from;
    let [from] = from.as_slice() else {
        polars_bail!(SQLInterface: "cannot have multiple tables in DELETE FROM (found {})", from.len())
    };
    polars_ensure!(from.joins.is_empty(), SQLInterface: "DELETE does not support table JOINs");
    check_dml_target(&from.relation, "DELETE")?;
    Ok((from, selection.as_ref()))
}

/// The table, `SET` columns with their values, and `WHERE` of an `UPDATE` statement,
/// rejecting unsupported forms. A tuple assignment `(a, b) = (x, y)` is one per column.
fn update_parts(update: &Update) -> PolarsResult<UpdateParts<'_>> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Update {
        update_token: _,
        optimizer_hints: _,
        table,
        assignments,
        from,
        selection,
        returning,
        output,
        or,
        order_by,
        limit,
    } = update;
    polars_ensure!(from.is_none(), SQLInterface: "UPDATE does not support the FROM clause");
    polars_ensure!(returning.is_none(), SQLInterface: "UPDATE does not support the RETURNING clause");
    polars_ensure!(output.is_none(), SQLInterface: "UPDATE does not support the OUTPUT clause");
    polars_ensure!(or.is_none(), SQLInterface: "UPDATE does not support `UPDATE OR ...`");
    polars_ensure!(order_by.is_empty(), SQLInterface: "UPDATE does not support the ORDER BY clause");
    polars_ensure!(limit.is_none(), SQLInterface: "UPDATE does not support the LIMIT clause");
    polars_ensure!(table.joins.is_empty(), SQLInterface: "UPDATE does not support table JOINs");
    check_dml_target(&table.relation, "UPDATE")?;
    let mut parts: Vec<(String, SQLExpr)> = Vec::with_capacity(assignments.len());
    for Assignment { target, value } in assignments {
        let pairs: Vec<(&ObjectName, SQLExpr)> = match target {
            AssignmentTarget::ColumnName(name) => vec![(name, value.clone())],
            AssignmentTarget::Tuple(names) => {
                let values = tuple_values(value).ok_or_else(|| {
                    polars_err!(
                        SQLInterface: "UPDATE assigns a tuple of columns from a list of values, as `(a, b) = (1, 2)`; got `{}`", value
                    )
                })?;
                polars_ensure!(
                    values.len() == names.len(),
                    SQLInterface: "UPDATE assigns {} columns from {} values (`{} = {}`)",
                    names.len(), values.len(), target, value
                );
                names.iter().zip(values).collect()
            },
        };
        for (name, value) in pairs {
            let [ObjectNamePart::Identifier(ident)] = name.0.as_slice() else {
                polars_bail!(
                    SQLInterface: "UPDATE takes unqualified column names in SET; table qualifiers and nested fields are not supported (`{}`)", name
                )
            };
            let column = &ident.value;
            polars_ensure!(
                !parts.iter().any(|(c, _)| c == column),
                SQLInterface: "multiple assignments to column '{}' in UPDATE", column
            );
            polars_ensure!(
                !contains_default_keyword(&value),
                SQLInterface: "UPDATE does not support DEFAULT (column '{}'); write NULL", column
            );
            polars_ensure!(
                !expr_contains_subquery(&value),
                SQLInterface: "subqueries are not supported in the SET of an UPDATE (column '{}')", column
            );
            polars_ensure!(
                !expr_has_window_functions(&value),
                SQLInterface: "window functions are not allowed in the SET of an UPDATE (column '{}')", column
            );
            polars_ensure!(
                !contains_column_selector(&value),
                SQLInterface: "column selectors are not allowed in the SET of an UPDATE (column '{}')", column
            );
            parts.push((column.clone(), value));
        }
    }
    Ok((table, parts, selection.as_ref()))
}

/// The parts of a `MERGE`, rejecting the forms that it does not support.
fn merge_parts(merge: &Merge) -> PolarsResult<MergeParts<'_>> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Merge {
        merge_token: _,
        optimizer_hints,
        into,
        table,
        source,
        on,
        clauses,
        output,
    } = merge;
    polars_ensure!(*into, SQLInterface: "MERGE requires INTO; write `MERGE INTO {} USING ...`", table);
    polars_ensure!(optimizer_hints.is_empty(), SQLInterface: "optimizer hints are not supported in MERGE");
    match output {
        None => {},
        Some(OutputClause::Returning { .. }) => {
            polars_bail!(SQLInterface: "RETURNING is not yet supported in MERGE; omit RETURNING")
        },
        Some(OutputClause::Output { .. }) => {
            polars_bail!(SQLInterface: "OUTPUT is not supported in MERGE")
        },
    }
    polars_ensure!(!clauses.is_empty(), SQLInterface: "MERGE requires at least one WHEN clause");
    polars_ensure!(
        matches!(table, TableFactor::Table { .. }),
        SQLInterface: "MERGE requires a named catalog table as its target"
    );
    check_dml_target(table, "MERGE")?;
    check_merge_source(source)?;
    check_merge_expr(on, "ON", false)?;

    let mut matched = Vec::new();
    let mut not_matched = Vec::new();
    // per clause kind, the unconditional clause that ends it
    let mut last: [Option<usize>; 2] = [None, None];
    for (i, clause) in clauses.iter().enumerate() {
        let number = i + 1;
        let MergeClause {
            when_token: _,
            clause_kind,
            predicate,
            action,
        } = clause;
        let (kind, name) = match clause_kind {
            MergeClauseKind::Matched => (0, "MATCHED"),
            MergeClauseKind::NotMatched | MergeClauseKind::NotMatchedByTarget => (1, "NOT MATCHED"),
            MergeClauseKind::NotMatchedBySource => polars_bail!(
                SQLInterface: "NOT MATCHED BY SOURCE is not yet supported in MERGE (WHEN clause {}); select the unmatched target keys first, then DELETE or UPDATE them in a separate statement",
                number
            ),
        };
        if let Some(first) = last[kind] {
            polars_bail!(
                SQLInterface: "WHEN clause {} of the MERGE is unreachable after the unconditional WHEN {} clause {}",
                number, name, first
            );
        }
        if predicate.is_none() {
            last[kind] = Some(number);
        }
        if let Some(predicate) = predicate {
            check_merge_expr(
                predicate,
                &format!("the condition of WHEN clause {number}"),
                false,
            )?;
        }
        let action = match action {
            MergeAction::Update(update) => {
                MergeActionParts::Update(merge_update_parts(update, number)?)
            },
            MergeAction::Delete { .. } => MergeActionParts::Delete,
            MergeAction::DoNothing { .. } => MergeActionParts::Nothing,
            MergeAction::Insert(insert) => merge_insert_parts(insert, number)?,
        };
        let parts = MergeClauseParts {
            number,
            predicate: predicate.clone(),
            action,
        };
        if kind == 0 {
            matched.push(parts);
        } else {
            not_matched.push(parts);
        }
    }
    Ok(MergeParts {
        target: table,
        source,
        on,
        matched,
        not_matched,
    })
}

/// The `SET` columns and values of a `MERGE`'s `UPDATE` action.
fn merge_update_parts(
    update: &MergeUpdateExpr,
    number: usize,
) -> PolarsResult<Vec<(String, SQLExpr)>> {
    let MergeUpdateExpr {
        update_token: _,
        kind,
        update_predicate,
        delete_predicate,
    } = update;
    polars_ensure!(
        update_predicate.is_none(),
        SQLInterface: "`UPDATE ... WHERE` predicates are not supported in MERGE (WHEN clause {})", number
    );
    polars_ensure!(
        delete_predicate.is_none(),
        SQLInterface: "`DELETE WHERE` clauses are not supported in MERGE (WHEN clause {})", number
    );
    let assignments = match kind {
        MergeUpdateKind::Set(assignments) => assignments,
        MergeUpdateKind::Wildcard => polars_bail!(
            SQLInterface: "UPDATE SET * is not yet supported in MERGE (WHEN clause {}); write the assignments, as `UPDATE SET id = s.id, v = s.v`",
            number
        ),
    };
    let mut parts: Vec<(String, SQLExpr)> = Vec::with_capacity(assignments.len());
    for Assignment { target, value } in assignments {
        let pairs: Vec<(&ObjectName, SQLExpr)> = match target {
            AssignmentTarget::ColumnName(name) => vec![(name, value.clone())],
            AssignmentTarget::Tuple(names) => {
                let values = tuple_values(value).ok_or_else(|| {
                    polars_err!(
                        SQLInterface: "the UPDATE of WHEN clause {} assigns a tuple of columns from a list of values, as `(a, b) = (1, 2)`; got `{}`", number, value
                    )
                })?;
                polars_ensure!(
                    values.len() == names.len(),
                    SQLInterface: "the UPDATE of WHEN clause {} assigns {} columns from {} values (`{} = {}`)",
                    number, names.len(), values.len(), target, value
                );
                names.iter().zip(values).collect()
            },
        };
        for (name, value) in pairs {
            let [ObjectNamePart::Identifier(ident)] = name.0.as_slice() else {
                polars_bail!(
                    SQLInterface: "UPDATE in MERGE takes unqualified top-level column names; got `{}` in WHEN clause {}", name, number
                )
            };
            let column = &ident.value;
            polars_ensure!(
                !parts.iter().any(|(c, _)| c == column),
                SQLInterface: "multiple assignments to column '{}' in the UPDATE of WHEN clause {}", column, number
            );
            check_merge_expr(
                &value,
                &format!("the SET of column '{column}' in WHEN clause {number}"),
                true,
            )?;
            parts.push((column.clone(), value));
        }
    }
    Ok(parts)
}

/// The columns and values of a `MERGE`'s `INSERT` action.
fn merge_insert_parts(insert: &MergeInsertExpr, number: usize) -> PolarsResult<MergeActionParts> {
    let MergeInsertExpr {
        insert_token: _,
        columns,
        kind_token: _,
        kind,
        insert_predicate,
    } = insert;
    polars_ensure!(
        insert_predicate.is_none(),
        SQLInterface: "`INSERT ... WHERE` predicates are not supported in MERGE (WHEN clause {})", number
    );
    let values = match kind {
        MergeInsertKind::Values(Values { rows, .. }) => {
            let [row] = rows.as_slice() else {
                polars_bail!(SQLInterface: "the INSERT of WHEN clause {} takes exactly one VALUES row", number)
            };
            row.content.clone()
        },
        MergeInsertKind::Row => polars_bail!(
            SQLInterface: "INSERT ROW is not yet supported in MERGE (WHEN clause {}); list the columns and values, as `INSERT (id, v) VALUES (s.id, s.v)`",
            number
        ),
        MergeInsertKind::Wildcard => polars_bail!(
            SQLInterface: "INSERT * is not yet supported in MERGE (WHEN clause {}); list the columns and values, as `INSERT (id, v) VALUES (s.id, s.v)`",
            number
        ),
    };
    let mut names: Vec<String> = Vec::with_capacity(columns.len());
    for name in columns {
        let [ObjectNamePart::Identifier(ident)] = name.0.as_slice() else {
            polars_bail!(
                SQLInterface: "INSERT in MERGE takes unqualified top-level column names; got `{}` in WHEN clause {}", name, number
            )
        };
        polars_ensure!(
            !names.contains(&ident.value),
            SQLInterface: "column '{}' is listed more than once in the INSERT of WHEN clause {}", ident.value, number
        );
        names.push(ident.value.clone());
    }
    polars_ensure!(
        names.is_empty() || names.len() == values.len(),
        SQLInterface: "the INSERT of WHEN clause {} lists {} columns but {} values", number, names.len(), values.len()
    );
    for value in &values {
        check_merge_expr(
            value,
            &format!("the INSERT values of WHEN clause {number}"),
            true,
        )?;
    }
    Ok(MergeActionParts::Insert {
        columns: (!names.is_empty()).then_some(names),
        values,
    })
}

/// Reject the parts of an expression of a `MERGE` that it does not support at `location`.
/// Values may call `RANDOM()`; `ON` and the conditions, which the plan evaluates more than once,
/// may not.
fn check_merge_expr(expr: &SQLExpr, location: &str, allow_random: bool) -> PolarsResult<()> {
    // the plan's own columns are not the tables'
    let internal = visit_expressions(expr, |e| {
        let name = match e {
            SQLExpr::Identifier(ident) => Some(&ident.value),
            // `t.col`, not a struct field `t.col.field`
            SQLExpr::CompoundIdentifier(idents) if idents.len() == 2 => Some(&idents[1].value),
            _ => None,
        };
        match name {
            Some(name)
                if [MERGE_FILE, MERGE_POS, MERGE_SOURCE_ROW, MERGE_ACTION]
                    .contains(&name.as_str()) =>
            {
                ControlFlow::Break(name.clone())
            },
            _ => ControlFlow::Continue(()),
        }
    });
    if let ControlFlow::Break(name) = internal {
        polars_bail!(ColumnNotFound: "column '{}' not found in {} of a MERGE", name, location);
    }
    polars_ensure!(
        !expr_contains_subquery(expr),
        SQLInterface: "subqueries in {} are not yet supported in MERGE; where equivalent, compute the values in the USING subquery and use its columns", location
    );
    polars_ensure!(
        !expr_has_window_functions(expr),
        SQLInterface: "window functions are not allowed in {} of a MERGE", location
    );
    polars_ensure!(
        !contains_default_keyword(expr),
        SQLInterface: "DEFAULT in {} is not yet supported in MERGE; write the value, or NULL for a nullable column", location
    );
    polars_ensure!(
        !contains_column_selector(expr),
        SQLInterface: "column selectors are not supported in {} of a MERGE; write one expression per column", location
    );
    polars_ensure!(
        allow_random || !contains_random(expr, true),
        SQLInterface: "volatile functions in {} are not yet supported in MERGE; to draw one value per source row, compute it in the USING subquery and use that column", location
    );
    Ok(())
}

/// Reject the `USING` forms of a `MERGE` that it does not support.
fn check_merge_source(source: &TableFactor) -> PolarsResult<()> {
    match source {
        TableFactor::Table {
            args: None,
            alias: Some(alias),
            ..
        } if !alias.columns.is_empty() => {
            polars_bail!(SQLInterface: "column alias lists on a plain source table are not yet supported in MERGE; wrap the table in a subquery, as `USING (SELECT * FROM src) AS s(a, b)`")
        },
        TableFactor::Derived {
            lateral,
            subquery,
            alias,
            ..
        } => {
            polars_ensure!(!lateral, SQLInterface: "LATERAL in USING is not yet supported in MERGE");
            polars_ensure!(
                alias.is_some(),
                SQLInterface: "a subquery in USING requires an alias; write `USING (...) AS s`"
            );
            // a plain table's alias column list is not applied inside a query yet
            let mut finder = PlainTableAliasColumns;
            polars_ensure!(
                dyn_visit::visit(subquery.as_ref(), &mut finder).is_continue(),
                SQLInterface: "column alias lists on plain tables are not yet supported in the USING subquery of a MERGE; wrap the table in a subquery, as `(SELECT * FROM src) AS x(a, b)`"
            );
        },
        _ => {},
    }
    Ok(())
}

/// Finds a plain table with a column alias list.
struct PlainTableAliasColumns;

impl Visitor for PlainTableAliasColumns {
    type Break = ();

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
        match factor {
            TableFactor::Table {
                args: None,
                alias: Some(alias),
                ..
            } if !alias.columns.is_empty() => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        }
    }
}

/// The name a `MERGE`'s source is known by in the statement: its alias, else the last part of
/// its table name.
fn merge_source_relation(source: &TableFactor) -> PolarsResult<RelationName> {
    let alias = match source {
        TableFactor::Table { alias, .. }
        | TableFactor::Derived { alias, .. }
        | TableFactor::TableFunction { alias, .. }
        | TableFactor::UNNEST { alias, .. } => alias.as_ref().map(|a| a.name.value.clone()),
        _ => polars_bail!(SQLInterface: "MERGE does not support this USING source: `{}`", source),
    };
    let name = alias.or_else(|| match source {
        TableFactor::Table { name, .. } => name
            .0
            .last()
            .and_then(|p| p.as_ident())
            .map(|i| i.value.clone()),
        _ => None,
    });
    name.map(|name| RelationName::new(vec![name]))
        .ok_or_else(|| polars_err!(SQLInterface: "a subquery in USING requires an alias; write `USING (...) AS s`"))
}

/// The relations whose columns `expr` reads, by the names it writes.
fn merge_side(expr: &SQLExpr, scope: &MergeScope) -> MergeSide {
    let mut side = MergeSide::Neither;
    let _ = visit_expressions(expr, |e| {
        match e {
            SQLExpr::Identifier(ident) => {
                side = side.and(column_side(&ident.value, scope));
            },
            SQLExpr::CompoundIdentifier(idents) => {
                side = side.and(qualified_side(idents, scope));
            },
            _ => {},
        }
        ControlFlow::<()>::Continue(())
    });
    side
}

/// The relation an unqualified column belongs to: `Both` if it is ambiguous or unknown.
fn column_side(name: &str, scope: &MergeScope) -> MergeSide {
    match (
        scope.target_schema.contains(name),
        scope.source_schema.contains(name),
    ) {
        (true, false) => MergeSide::Target,
        (false, true) => MergeSide::Source,
        _ => MergeSide::Both,
    }
}

/// The relation a qualified column belongs to: `Both` if the qualifier names both. A first
/// part naming no relation is a struct column.
fn qualified_side(idents: &[Ident], scope: &MergeScope) -> MergeSide {
    match match_qualifier(idents, [scope.target, scope.source].into_iter()) {
        Some((relations, _)) if relations.len() == 1 => {
            if std::ptr::eq(relations[0], scope.target) {
                MergeSide::Target
            } else {
                MergeSide::Source
            }
        },
        Some(_) => MergeSide::Both,
        None => column_side(&idents[0].value, scope),
    }
}

/// Reject a source named like the target: their columns could not be told apart.
fn check_distinct_relations(target: &RelationName, source: &RelationName) -> PolarsResult<()> {
    let last = |name: &RelationName| name.parts().last().map(|p| p.to_lowercase());
    polars_ensure!(
        last(target) != last(source),
        SQLInterface: "name '{}' is used for both the MERGE target and source; give them distinct aliases",
        source.key()
    );
    Ok(())
}

/// The column of `expr` if it is a bare top-level column of the target.
fn target_column(expr: &SQLExpr, scope: &MergeScope) -> Option<String> {
    match expr {
        SQLExpr::Nested(inner) => target_column(inner, scope),
        SQLExpr::Identifier(ident) => {
            (column_side(&ident.value, scope) == MergeSide::Target).then(|| ident.value.clone())
        },
        SQLExpr::CompoundIdentifier(idents) => {
            let (relations, len) =
                match_qualifier(idents, [scope.target, scope.source].into_iter())?;
            let column = &idents[len..];
            (relations.len() == 1
                && std::ptr::eq(relations[0], scope.target)
                && column.len() == 1
                && scope.target_schema.contains(&column[0].value))
            .then(|| column[0].value.clone())
        },
        _ => None,
    }
}

/// The conjuncts of `expr`, through `AND` and parentheses.
fn conjuncts(expr: &SQLExpr) -> Vec<&SQLExpr> {
    match expr {
        SQLExpr::Nested(inner) => conjuncts(inner),
        SQLExpr::BinaryOp {
            left,
            op: SQLBinaryOperator::And,
            right,
        } => {
            let mut parts = conjuncts(left);
            parts.extend(conjuncts(right));
            parts
        },
        _ => vec![expr],
    }
}

/// The keys of a `MERGE`'s `ON`: the target column and source expression of each conjunct
/// `target_column = source_expression`. At least one is required.
fn merge_keys(on: &SQLExpr, scope: &MergeScope) -> PolarsResult<Vec<(String, SQLExpr)>> {
    let mut on_unwrapped = on;
    while let SQLExpr::Nested(inner) = on_unwrapped {
        on_unwrapped = inner;
    }
    polars_ensure!(
        !matches!(on_unwrapped, SQLExpr::Value(ValueWithSpan { value: SQLValue::Boolean(false), .. })),
        SQLInterface: "ON FALSE is not yet supported in MERGE; to insert the source rows, use `INSERT INTO ... SELECT ...`"
    );
    let mut keys = Vec::new();
    for conjunct in conjuncts(on) {
        let SQLExpr::BinaryOp {
            left,
            op: SQLBinaryOperator::Eq,
            right,
        } = conjunct
        else {
            continue;
        };
        for side in [left, right] {
            if let SQLExpr::Identifier(ident) = side.as_ref() {
                polars_ensure!(
                    !(scope.target_schema.contains(&ident.value)
                        && scope.source_schema.contains(&ident.value)),
                    SQLInterface: "ambiguous reference to column \"{}\" in ON of a MERGE; qualify it with the target or source name",
                    ident.value
                );
            }
        }
        for (target, source) in [(left, right), (right, left)] {
            if let Some(column) = target_column(target, scope)
                && merge_side(source, scope) == MergeSide::Source
            {
                keys.push((column, source.as_ref().clone()));
                break;
            }
        }
    }
    polars_ensure!(
        !keys.is_empty(),
        SQLInterface: "this ON condition is not yet supported in MERGE: ON must contain `target_column = source_expression`, alone or joined with AND, where the target side is a top-level target column and the source side an expression over source columns; if an equivalent condition has a common key equality, write `ON t.id = s.id AND (...)`"
    );
    Ok(keys)
}

/// The source columns that a `MERGE` reads, in the source's order.
fn merge_source_columns(parts: &MergeParts, scope: &MergeScope) -> Vec<String> {
    let mut used: PlHashSet<String> = PlHashSet::new();
    // a name both sides have is kept, so that planning reports it as ambiguous
    let mut note = |expr: &SQLExpr, source_alone: bool| {
        let _ = visit_expressions(expr, |e| {
            match e {
                SQLExpr::Identifier(ident) => {
                    if scope.source_schema.contains(&ident.value) {
                        used.insert(ident.value.clone());
                    }
                },
                // WHEN NOT MATCHED sees the source alone: a first part naming no source is
                // a struct column
                SQLExpr::CompoundIdentifier(idents)
                    if source_alone
                        && match_qualifier(idents, std::iter::once(scope.source)).is_none()
                        && scope.source_schema.contains(&idents[0].value) =>
                {
                    used.insert(idents[0].value.clone());
                },
                SQLExpr::CompoundIdentifier(idents) => {
                    match match_qualifier(idents, [scope.target, scope.source].into_iter()) {
                        Some((relations, len)) => {
                            if relations.iter().any(|r| std::ptr::eq(*r, scope.source))
                                && let Some(column) = idents.get(len)
                            {
                                used.insert(column.value.clone());
                            }
                        },
                        // a struct column and its fields
                        None => {
                            if scope.source_schema.contains(&idents[0].value) {
                                used.insert(idents[0].value.clone());
                            }
                        },
                    }
                },
                _ => {},
            }
            ControlFlow::<()>::Continue(())
        });
    };
    note(parts.on, false);
    for clause in &parts.matched {
        if let Some(predicate) = &clause.predicate {
            note(predicate, false);
        }
        if let MergeActionParts::Update(assignments) = &clause.action {
            for (_, value) in assignments {
                note(value, false);
            }
        }
    }
    for clause in &parts.not_matched {
        if let Some(predicate) = &clause.predicate {
            note(predicate, true);
        }
        if let MergeActionParts::Insert { values, .. } = &clause.action {
            for value in values {
                note(value, true);
            }
        }
    }
    scope
        .source_schema
        .iter_names()
        .filter(|name| used.contains(name.as_str()))
        .map(|name| name.to_string())
        .collect()
}

/// Whether a qualified name of a `WHEN NOT MATCHED` clause reads the source, which is all
/// that clause sees: the source's name or one of its struct columns.
fn reads_source(idents: &[Ident], scope: &MergeScope) -> bool {
    match_qualifier(idents, std::iter::once(scope.source)).is_some()
        || scope.source_schema.contains(&idents[0].value)
}

/// Reject a target column in a `WHEN NOT MATCHED` clause, which sees the source alone.
fn check_no_target_reference(
    expr: &SQLExpr,
    scope: &MergeScope,
    number: usize,
) -> PolarsResult<()> {
    let mut found: Option<String> = None;
    let _ = visit_expressions(expr, |e| {
        let target = match e {
            SQLExpr::Identifier(ident) => (!scope.source_schema.contains(&ident.value)
                && scope.target_schema.contains(&ident.value))
            .then(|| ident.value.clone()),
            SQLExpr::CompoundIdentifier(idents) => (!reads_source(idents, scope)
                && qualified_side(idents, scope) == MergeSide::Target)
                .then(|| {
                    idents
                        .iter()
                        .map(|i| i.value.as_str())
                        .collect::<Vec<_>>()
                        .join(".")
                }),
            _ => None,
        };
        match target {
            Some(name) => {
                found = Some(name);
                ControlFlow::Break(())
            },
            None => ControlFlow::Continue(()),
        }
    });
    match found {
        Some(name) => polars_bail!(
            SQLInterface: "target column '{}' is not available in WHEN NOT MATCHED (WHEN clause {}); only source columns can be used there",
            name, number
        ),
        None => Ok(()),
    }
}

/// The index of the first of `conditions` that holds, as `UInt32`; null if none does.
fn first_clause(conditions: Vec<Expr>) -> Expr {
    let mut expr = lit(LiteralValue::untyped_null()).cast(DataType::UInt32);
    for (k, condition) in conditions.into_iter().enumerate().rev() {
        expr = when(condition).then(lit(k as u32)).otherwise(expr);
    }
    expr
}

/// The values of a tuple assignment: `(x, y)` or `ROW(x, y)`, or `(x)` for one column.
fn tuple_values(value: &SQLExpr) -> Option<Vec<SQLExpr>> {
    match value {
        SQLExpr::Tuple(values) => Some(values.clone()),
        SQLExpr::Nested(value) => Some(vec![value.as_ref().clone()]),
        SQLExpr::Function(func)
            if func.over.is_none()
                && func.filter.is_none()
                && matches!(func.parameters, FunctionArguments::None)
                && matches!(
                    func.name.0.as_slice(),
                    [ObjectNamePart::Identifier(ident)] if ident.value.eq_ignore_ascii_case("row")
                ) =>
        {
            let FunctionArguments::List(list) = &func.args else {
                return None;
            };
            if list.duplicate_treatment.is_some() || !list.clauses.is_empty() {
                return None;
            }
            list.args
                .iter()
                .map(|arg| match arg {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => Some(e.clone()),
                    _ => None,
                })
                .collect()
        },
        _ => None,
    }
}

/// Whether `expr` gives each row a value from that row alone, `RANDOM()` included.
pub(crate) fn is_row_wise(expr: &Expr, schema: &Schema) -> PolarsResult<bool> {
    let probe = expr
        .clone()
        .map_expr(|e| if is_random(&e) { lit(0u64) } else { e });
    let mut arena = Arena::new();
    let mut ctx = ExprToIRContext::new(&mut arena, schema);
    let ir = to_expr_ir(&probe, &mut ctx)?;
    Ok(is_elementwise_rec(ir.node(), &arena))
}

/// Reject the target forms of a `DELETE` or `UPDATE` that sqlparser accepts but that are not
/// a plain table: table-function arguments, alias column lists, and `ONLY` / `LOW_PRIORITY` /
/// `IGNORE`, which the generic dialect reads as a table of that name with an alias.
fn check_dml_target(relation: &TableFactor, statement: &str) -> PolarsResult<()> {
    let TableFactor::Table {
        name, alias, args, ..
    } = relation
    else {
        return Ok(());
    };
    polars_ensure!(args.is_none(), SQLInterface: "{} of a table function is not supported", statement);
    if let Some(alias) = alias {
        polars_ensure!(
            alias.columns.is_empty(),
            SQLInterface: "{} does not support column names in the table alias", statement
        );
        if let [ObjectNamePart::Identifier(ident)] = name.0.as_slice()
            && ident.quote_style.is_none()
            && ["ONLY", "LOW_PRIORITY", "IGNORE"]
                .iter()
                .any(|kw| ident.value.eq_ignore_ascii_case(kw))
        {
            polars_bail!(
                SQLInterface: "`{} {}` is not supported", statement, ident.value.to_uppercase()
            );
        }
    }
    Ok(())
}

/// Whether `expr` uses the keyword `DEFAULT` (sqlparser reads it as an unquoted identifier).
fn contains_default_keyword(expr: &SQLExpr) -> bool {
    visit_expressions(expr, |e| match e {
        SQLExpr::Identifier(ident)
            if ident.quote_style.is_none() && ident.value.eq_ignore_ascii_case("DEFAULT") =>
        {
            ControlFlow::Break(())
        },
        _ => ControlFlow::Continue(()),
    })
    .is_break()
}

/// Whether `expr` holds a wildcard or a `COLUMNS(...)` selector.
fn contains_column_selector(expr: &SQLExpr) -> bool {
    visit_expressions(expr, |e| match e {
        SQLExpr::Wildcard(_) | SQLExpr::QualifiedWildcard(..) => ControlFlow::Break(()),
        SQLExpr::Function(func)
            if matches!(
                func.name.0.as_slice(),
                [ObjectNamePart::Identifier(ident)] if ident.value.eq_ignore_ascii_case("columns")
            ) =>
        {
            ControlFlow::Break(())
        },
        _ => ControlFlow::Continue(()),
    })
    .is_break()
}

/// The table name and `IF EXISTS` of a `TRUNCATE` statement, rejecting unsupported modifiers.
fn truncate_parts(truncate: &Truncate) -> PolarsResult<(&ObjectName, bool)> {
    // Destructure exhaustively so new sqlparser fields surface as compile errors.
    let Truncate {
        table_names,
        partitions,
        table: _, // whether the `TABLE` keyword was present: cosmetic
        if_exists,
        identity,
        cascade,
        on_cluster,
    } = truncate;
    polars_ensure!(identity.is_none(), SQLInterface: "`TRUNCATE ... RESTART/CONTINUE IDENTITY` is not supported");
    polars_ensure!(cascade.is_none(), SQLInterface: "`TRUNCATE ... CASCADE/RESTRICT` is not supported");
    polars_ensure!(on_cluster.is_none(), SQLInterface: "`TRUNCATE ... ON CLUSTER` is not supported");
    polars_ensure!(partitions.is_none(), SQLInterface: "TRUNCATE does not support use of 'partitions'");
    let [
        TruncateTableTarget {
            name,
            // no table inheritance: cosmetic
            only: _,
            has_asterisk: _,
        },
    ] = table_names.as_slice()
    else {
        polars_bail!(SQLInterface: "TRUNCATE expects exactly one table name; found {}", table_names.len())
    };
    Ok((name, *if_exists))
}

/// The change an `ALTER TABLE` operation makes to a catalog table.
fn alter_table_operation(op: &AlterTableOperation) -> PolarsResult<CatalogAlter> {
    Ok(match op {
        AlterTableOperation::AddColumn {
            if_not_exists,
            column_def,
            column_position,
            ..
        } => {
            polars_ensure!(
                column_position.is_none(),
                SQLInterface: "`ADD COLUMN ... FIRST | AFTER` is not supported"
            );
            let (name, dtype) = alter_table_column(column_def)?;
            CatalogAlter::AddColumn {
                name,
                dtype,
                if_not_exists: *if_not_exists,
            }
        },
        AlterTableOperation::DropColumn {
            column_names,
            if_exists,
            drop_behavior,
            ..
        } => {
            polars_ensure!(
                !matches!(drop_behavior, Some(DropBehavior::Cascade)),
                SQLInterface: "`DROP COLUMN ... CASCADE` is not supported"
            );
            let [column] = column_names.as_slice() else {
                polars_bail!(SQLInterface: "`ALTER TABLE` takes one operation per statement")
            };
            CatalogAlter::DropColumn {
                name: column.value.clone(),
                if_exists: *if_exists,
            }
        },
        AlterTableOperation::RenameColumn {
            old_column_name,
            new_column_name,
        } => CatalogAlter::RenameColumn {
            old: old_column_name.value.clone(),
            new: new_column_name.value.clone(),
        },
        AlterTableOperation::AlterColumn { column_name, op } => {
            let name = column_name.value.clone();
            match op {
                AlterColumnOperation::SetDataType {
                    data_type, using, ..
                } => {
                    polars_ensure!(
                        using.is_none(),
                        SQLInterface: "`ALTER COLUMN ... TYPE ... USING` is not supported"
                    );
                    CatalogAlter::SetDataType {
                        name,
                        dtype: map_sql_dtype_to_polars(data_type)?,
                    }
                },
                AlterColumnOperation::DropNotNull => CatalogAlter::DropNotNull { name },
                AlterColumnOperation::SetNotNull => polars_bail!(
                    SQLInterface: "`SET NOT NULL` is not supported: the rows of column '{}' may be null",
                    name
                ),
                _ => polars_bail!(
                    SQLInterface: "`ALTER COLUMN {} {}` is not supported for catalog tables", name, op
                ),
            }
        },
        AlterTableOperation::SetTblProperties { table_properties } => CatalogAlter::SetProperties {
            properties: alter_table_properties(table_properties)?,
        },
        _ => polars_bail!(
            SQLInterface: "`ALTER TABLE ... {}` is not supported for catalog tables", op
        ),
    })
}

/// The query whose rows an `INSERT` writes, with the `WITH` of a query around it; `None` for
/// `DEFAULT VALUES`. Clauses of other databases are refused.
fn insert_source(insert: &Insert, outer: Option<&Query>) -> PolarsResult<Option<Query>> {
    let statement = if insert.overwrite {
        "INSERT OVERWRITE"
    } else {
        "INSERT"
    };
    let refused = [
        (insert.or.is_some(), "`INSERT OR ...`"),
        (insert.ignore, "`INSERT IGNORE`"),
        (insert.replace_into, "`REPLACE INTO`"),
        (insert.on.is_some(), "`ON CONFLICT` / `ON DUPLICATE KEY`"),
        (insert.returning.is_some(), "`RETURNING`"),
        (insert.table_alias.is_some(), "a table alias"),
        (!insert.assignments.is_empty(), "`INSERT ... SET`"),
    ];
    for (found, clause) in refused {
        polars_ensure!(!found, SQLInterface: "{} is not supported", clause);
    }
    polars_ensure!(
        insert.partitioned.is_none() || insert.overwrite,
        SQLInterface: "`INSERT ... PARTITION (...)` is not supported; give the partition columns in the query"
    );
    polars_ensure!(
        insert.after_columns.is_empty()
            && insert.output.is_none()
            && insert.priority.is_none()
            && insert.insert_alias.is_none()
            && insert.settings.is_none()
            && insert.format_clause.is_none()
            && insert.multi_table_insert_type.is_none()
            && insert.multi_table_into_clauses.is_empty()
            && insert.multi_table_when_clauses.is_empty()
            && insert.multi_table_else_clause.is_none(),
        SQLInterface: "unsupported {} statement: `{}`", statement, insert
    );
    let Some(source) = &insert.source else {
        return Ok(None);
    };
    polars_ensure!(
        !matches!(source.body.as_ref(), SetExpr::Table(_)),
        SQLInterface: "`{} ... TABLE <name>` is not supported; write `SELECT * FROM <name>`", statement
    );
    ensure_query_reads_only(source, statement)?;
    let mut source = (**source).clone();
    if let Some(outer) = outer {
        polars_ensure!(
            outer.order_by.is_none()
                && outer.limit_clause.is_none()
                && outer.fetch.is_none()
                && outer.locks.is_empty(),
            SQLInterface: "unsupported {} statement: `{}`", statement, outer
        );
        if let Some(with) = &outer.with {
            polars_ensure!(
                source.with.is_none(),
                SQLInterface: "{} takes one WITH: before the statement or in its query", statement
            );
            source.with = Some(with.clone());
        }
    }
    Ok(Some(source))
}

/// The columns an `INSERT` lists; empty for all columns.
fn insert_columns(insert: &Insert) -> PolarsResult<Vec<String>> {
    insert
        .columns
        .iter()
        .map(|column| match name_parts(column).as_deref() {
            Some([part]) => Ok(part.clone()),
            _ => polars_bail!(SQLInterface: "INSERT column names must be unqualified; found `{}`", column),
        })
        .collect()
}

/// How a statement adds rows to a registered table (see `SQLContext::add_rows`).
/// The registered table that a statement adds rows to.
struct RegisteredTarget {
    /// The name as written.
    tbl: String,
    /// The name as the context holds it.
    key: String,
    /// The revision of the table when it was read (see `SQLContext::registered_revision`).
    revision: u64,
    table: LazyFrame,
}

struct Added<'a> {
    /// The statement, for errors.
    statement: &'static str,
    /// Where its rows come from, for errors: "the query", "the file".
    from: &'a str,
    /// Whether the rows are computed when the change is applied, not when the table is read.
    now: bool,
    /// Whether the rows replace those of the table.
    overwrite: bool,
}

/// The columns of table `tbl` of schema `target` that `statement` writes: `columns`, or every
/// column if empty.
fn listed_columns(
    target: &Schema,
    columns: &[String],
    tbl: &str,
    statement: &str,
) -> PolarsResult<Vec<PlSmallStr>> {
    let columns: Vec<PlSmallStr> = match columns.is_empty() {
        true => target.iter_names().cloned().collect(),
        false => columns.iter().map(|c| c.as_str().into()).collect(),
    };
    for (i, column) in columns.iter().enumerate() {
        polars_ensure!(
            target.contains(column),
            ColumnNotFound: "column '{}' not found in table '{}'; column names are case-sensitive", column, tbl
        );
        polars_ensure!(
            !columns[..i].contains(column),
            Duplicate: "column '{}' is listed more than once in {}", column, statement
        );
    }
    Ok(columns)
}

/// The rows that a statement (`added`) adds to table `tbl` of schema `target`: the columns of
/// `rows`, of schema `source`, go by position into `columns` (every column if empty),
/// converted to the column types. Other columns are NULL.
fn rows_to_insert(
    rows: LazyFrame,
    source: &Schema,
    target: &Schema,
    columns: &[String],
    tbl: &str,
    added: &Added<'_>,
) -> PolarsResult<LazyFrame> {
    let statement = added.statement;
    let columns = listed_columns(target, columns, tbl, statement)?;
    polars_ensure!(
        source.len() == columns.len(),
        SQLInterface: "{} writes {} columns of table '{}', but {} gives {}",
        statement, columns.len(), tbl, added.from, source.len()
    );
    let mut values = Vec::with_capacity(columns.len());
    let mut casts = Vec::with_capacity(target.len());
    for (column, dtype) in target.iter() {
        let Some(i) = columns.iter().position(|c| c == column) else {
            casts.push(lit(NULL).cast(dtype.clone()).alias(column.clone()));
            continue;
        };
        let (name, source_dtype) = source.get_at_index(i).unwrap();
        let Some(value) = assigned_value(Expr::Column(name.clone()), source_dtype, dtype) else {
            polars_bail!(
                SchemaMismatch: "column '{}' of table '{}' has type {}, but {} gives {}; convert it with CAST",
                column, tbl, sql_type_name(dtype), added.from, sql_type_name(source_dtype)
            )
        };
        values.push(value.alias(column.clone()));
        // Cast in a step of its own, so that a value that does not fit is reported by column.
        casts.push(Expr::Column(column.clone()).strict_cast(dtype.clone()));
    }
    Ok(rows.select(values).select(casts))
}

/// `value`, of type `source`, ready to be cast to the column type `target` by `INSERT` or
/// `UPDATE`; `None` if that takes a `CAST`. A fraction going into an integer rounds: a decimal
/// half away from zero, a float half to even. The rules are those of catalog tables
/// (`_rounded` in Python).
fn assigned_value(value: Expr, source: &DataType, target: &DataType) -> Option<Expr> {
    if !assignable(source, target, true) {
        return None;
    }
    if target.is_integer() {
        return Some(round_for_cast(value, target, true));
    }
    Some(value)
}

/// Whether `INSERT` and `UPDATE` convert values of type `source` into a column of type
/// `target`: numbers among themselves (a fraction into an integer only at the top level),
/// categories into strings, dates and timestamps among themselves, nested values by element.
fn assignable(source: &DataType, target: &DataType, top: bool) -> bool {
    use DataType::*;
    if source == target || source.is_null() {
        return true;
    }
    // A value too large for a float would become infinite, unchecked.
    if matches!(target, Float32) && matches!(source, Float64 | UInt128) {
        return false;
    }
    if source.is_numeric() && target.is_numeric() {
        return top || target.is_float() || target.is_decimal() || source.is_integer();
    }
    if source.is_categorical() || source.is_enum() {
        return target.is_string();
    }
    match (source, target) {
        (Date | Datetime(..), Date | Datetime(..)) => true,
        (List(source) | Array(source, _), List(target)) => assignable(source, target, false),
        #[cfg(feature = "dtype-map")]
        (Map(source_key, source), Map(target_key, target)) => {
            source_key.equals_except_time_zones(target_key) && assignable(source, target, false)
        },
        (Struct(source), Struct(target)) => {
            source.len() == target.len()
                && source
                    .iter_field_refs()
                    .zip(target.iter_field_refs())
                    .all(|(s, t)| s.name == t.name && assignable(s.dtype, t.dtype, false))
        },
        _ => false,
    }
}

/// The catalog write `described`, on the branch its clause names, if any.
fn with_write_branch(
    described: Option<CatalogStatement>,
    version: Option<VersionSpec>,
) -> PolarsResult<Option<CatalogStatement>> {
    let Some(version) = version else {
        return Ok(described);
    };
    let mut described = described.ok_or_else(|| {
        polars_err!(SQLInterface: "only INSERT, UPDATE, DELETE, MERGE and TRUNCATE of a catalog table can be written as of a version (`{}`)", version)
    })?;
    let VersionSpec::Ref(branch) = version else {
        polars_bail!(
            SQLInterface: "a write takes a branch, not `{}`: write FOR VERSION AS OF '<branch>'", version
        );
    };
    let table = match &mut described {
        CatalogStatement::Insert { table, .. }
        | CatalogStatement::Delete { table, .. }
        | CatalogStatement::Update { table, .. }
        | CatalogStatement::Merge { table, .. }
        | CatalogStatement::Truncate { table, .. } => table,
        _ => {
            polars_bail!(SQLInterface: "`FOR VERSION AS OF '{}'` must follow the name of a table", branch)
        },
    };
    table.branch = Some(branch);
    Ok(Some(described))
}

/// A parsed statement, by who performs it.
#[allow(clippy::large_enum_variant)]
enum Parsed {
    /// A statement that the caller performs on a catalog, with the query of an `INSERT` or
    /// `CREATE TABLE ... AS`.
    Catalog(CatalogStatement, Option<CatalogSource>),
    /// A `SHOW` of attached catalogs.
    Show(CatalogStatement),
    /// `CREATE MACRO` or `DROP MACRO`.
    Macro(MacroStatement),
    Attach(AttachStatement),
    /// Any other statement, as parsed.
    Context(Statement),
}

/// The query whose rows a catalog write writes, with its macros expanded.
struct CatalogSource {
    query: Query,
    /// Whether a macro was expanded into the statement.
    expanded: bool,
}

/// The query of `stmt`, an `INSERT` or `CREATE TABLE ... AS`, with the `WITH` of a query
/// around an `INSERT`.
fn catalog_source(stmt: &Statement) -> PolarsResult<Option<Query>> {
    match stmt {
        Statement::Insert(insert) => insert_source(insert, None),
        Statement::Query(query) => match query.body.as_ref() {
            SetExpr::Insert(Statement::Insert(insert)) => insert_source(insert, Some(query)),
            _ => Ok(None),
        },
        Statement::CreateTable(create_table) => Ok(create_table.query.as_deref().cloned()),
        _ => Ok(None),
    }
}

/// What a statement does. `SQLContext::execute_statement` plans `Rows` and `WriteFile`, and
/// `SQLContext::describe_change` resolves `Context`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StatementKind {
    /// It returns rows: a query, `DESCRIBE`, `SHOW` or `EXPLAIN`.
    Rows,
    /// `COPY ... TO`: it writes rows to a file.
    WriteFile,
    /// It changes the tables, views or macros of the context.
    Context,
}

/// The client of the catalog that `attach` names. It sends nothing yet.
#[cfg(feature = "iceberg-rest")]
fn attached_owner(
    attach: &Attach,
    default_credential_provider: &Option<DefaultCredentialProvider>,
) -> PolarsResult<Owner> {
    let source = attach.source()?;
    let provider = default_credential_provider.unwrap_or(DefaultCredentialProvider::Disabled);
    Ok(Owner::Attached {
        catalog: Arc::new(polars_catalog::rest::RestCatalog::new(&source, provider)?),
        source,
    })
}

#[cfg(not(feature = "iceberg-rest"))]
fn attached_owner(
    _attach: &Attach,
    _default_credential_provider: &Option<DefaultCredentialProvider>,
) -> PolarsResult<Owner> {
    polars_bail!(SQLInterface: "`ATTACH` is not supported in this build of Polars")
}

/// The error that [`SQLContext::execute`] gives for `statement`, which the caller performs on
/// the catalog (see [`SQLContext::catalog_statement`]).
fn catalog_statement_error(statement: &CatalogStatement) -> PolarsError {
    let (what, name, full_name) = match statement {
        CatalogStatement::ShowSchemas { .. } => {
            return polars_err!(
                SQLInterface: "SHOW SCHEMAS of attached catalogs must be performed on the catalogs (see `SQLContext::catalog_statement`)"
            );
        },
        CatalogStatement::ShowTables {
            name, namespace, ..
        } => ("SHOW TABLES of catalog schema", name, namespace.full_name()),
        CatalogStatement::CreateSchema {
            name, namespace, ..
        } => (
            "CREATE SCHEMA of catalog schema",
            name,
            namespace.full_name(),
        ),
        CatalogStatement::DropSchema {
            name, namespace, ..
        } => ("DROP SCHEMA of catalog schema", name, namespace.full_name()),
        CatalogStatement::DropTable { name, table, .. } => {
            ("DROP TABLE of catalog table", name, table.full_name())
        },
        CatalogStatement::CreateTable { name, table, .. } => {
            ("CREATE TABLE of catalog table", name, table.full_name())
        },
        CatalogStatement::Insert {
            name,
            table,
            overwrite,
            ..
        } => match overwrite {
            Some(_) => ("INSERT OVERWRITE of catalog table", name, table.full_name()),
            None => ("INSERT of catalog table", name, table.full_name()),
        },
        CatalogStatement::Delete { name, table, .. } => {
            ("DELETE of catalog table", name, table.full_name())
        },
        CatalogStatement::Update { name, table, .. } => {
            ("UPDATE of catalog table", name, table.full_name())
        },
        CatalogStatement::Merge { name, table } => {
            ("MERGE into catalog table", name, table.full_name())
        },
        CatalogStatement::Truncate { name, table, .. } => {
            ("TRUNCATE of catalog table", name, table.full_name())
        },
        CatalogStatement::AlterTable { name, table, .. } => {
            ("ALTER TABLE of catalog table", name, table.full_name())
        },
        CatalogStatement::Call { name, table, .. } => {
            ("CALL on catalog table", name, table.full_name())
        },
    };
    polars_err!(
        SQLInterface: "{} '{}' ('{}') must be performed on the catalog (see `SQLContext::catalog_statement`)",
        what, name, display_name(&full_name)
    )
}

/// `COPY <table> [(<columns>)] TO` as `COPY (SELECT <columns> FROM <table>) TO`, so that the
/// table is read as in any query.
fn copy_table_as_query(stmt: &mut Statement) -> PolarsResult<()> {
    if let Statement::Copy { source, to, .. } = stmt
        && let CopySource::Table {
            table_name,
            columns,
        } = source
        && *to
    {
        let select_list = match columns.is_empty() {
            true => "*".to_string(),
            // in double quotes, so that each name is read as a column
            false => columns
                .iter()
                .map(|c| Ident::with_quote('"', c.value.as_str()).to_string())
                .collect::<Vec<_>>()
                .join(", "),
        };
        let select = format!("SELECT {select_list} FROM {table_name}");
        let Statement::Query(mut query) = parse_single_statement(&select)? else {
            unreachable!()
        };
        // Keep the positions of the statement's table and columns.
        if let SetExpr::Select(select) = query.body.as_mut() {
            for (item, column) in select.projection.iter_mut().zip(columns.iter()) {
                if let SelectItem::UnnamedExpr(SQLExpr::Identifier(ident)) = item {
                    ident.span = column.span;
                }
            }
            if let Some(TableFactor::Table { name, .. }) =
                select.from.first_mut().map(|from| &mut from.relation)
            {
                *name = table_name.clone();
            }
        }
        *source = CopySource::Query(query);
    }
    Ok(())
}

/// The error for a schema name that no attached catalog applies to.
fn no_catalog_error(name: &ObjectName) -> PolarsError {
    let written = object_name_to_string(name);
    let hint = name_parts(name).map_or_else(
        || written.clone(),
        |parts| sql_name(parts.iter().map(String::as_str)),
    );
    polars_err!(
        SQLInterface: "schema '{}' has no catalog: no default catalog is set; write '<catalog>.{}'",
        written, hint
    )
}

fn parse_single_statement(query: &str) -> PolarsResult<Statement> {
    let ast = parse_sql(query)?;
    polars_ensure!(ast.len() == 1, SQLInterface: "one (and only one) statement can be parsed at a time");
    Ok(ast.into_iter().next().unwrap())
}

/// An error if the query of `statement` changes a table (`INSERT INTO t1 DELETE FROM t2`).
fn ensure_query_reads_only(query: &Query, statement: &str) -> PolarsResult<()> {
    polars_ensure!(
        !matches!(
            query.body.as_ref(),
            SetExpr::Insert(_) | SetExpr::Update(_) | SetExpr::Delete(_) | SetExpr::Merge(_)
        ),
        SQLInterface: "the query of {} must not change a table", statement
    );
    Ok(())
}

/// `query` as the SQL that a catalog write runs. A positional join would print as a CROSS JOIN.
fn catalog_query_sql(query: &Query) -> PolarsResult<String> {
    polars_ensure!(
        !has_positional_join(query),
        SQLInterface: "POSITIONAL JOIN is not supported in a query that writes a catalog table"
    );
    // The SQL is parsed again, after its macros are expanded.
    let mut query = query.clone();
    mark_key_values(&mut query);
    Ok(query.to_string())
}

/// A condition given as a string, e.g. the `where` argument of a `CALL`.
fn parse_condition(condition: &str) -> PolarsResult<SQLExpr> {
    let (mut parser, taken) = sql_parser(condition)?;
    taken.refuse()?;
    let expr = parser
        .parse_expr()
        .map_err(|_| polars_err!(SQLInterface: "unable to parse condition '{}'", condition))?;
    polars_ensure!(
        parser.peek_token().token == Token::EOF,
        SQLInterface: "unable to parse condition '{}'", condition
    );
    Ok(expr)
}

fn parse_sql(query: &str) -> PolarsResult<Vec<Statement>> {
    let (mut parser, taken) = sql_parser(query)?;
    let mut statements = taken.attach(query, parser.parse_statements())?;
    statements.iter_mut().for_each(unparenthesize_positions);
    Ok(statements)
}

bitflags::bitflags! {
    /// Bitfield indicating whether there exists a projection with the specified height behavior.
    ///
    /// Used to help determine whether to execute projections in `select()` or `with_columns()`
    /// context.
    #[derive(PartialEq)]
    struct ExprSqlProjectionHeightBehavior: u8 {
        /// Maintains the height of input column(s)
        const MaintainsColumn = 1 << 0;
        /// Height is independent of input, e.g.:
        /// * expressions that change length: e.g. slice, explode, filter, gather etc.
        /// * aggregations: count(*), first(), sum() etc.
        const Independent = 1 << 1;
        /// "Inherits" the height of the context, e.g.:
        /// * Scalar literals
        const InheritsContext = 1 << 2;
    }
}

impl ExprSqlProjectionHeightBehavior {
    fn identify_from_expr(expr: &Expr) -> Self {
        let mut has_column = false;
        let mut has_independent = false;

        // The evaluation of a `list.eval` runs on the elements of each list.
        let mut stack = UnitVec::new();
        stack.push(expr);
        while let Some(e) = stack.pop() {
            match e {
                Expr::Eval { expr, .. } => stack.push(expr.as_ref()),
                e => e.nodes(&mut stack),
            }
            use Expr::*;
            has_column |= matches!(e, Column(_) | Selector(_));
            has_independent |= match e {
                // One row, whatever the lowering (e.g. `QUANTILE_CONT` is a function).
                e if is_marked_aggregate(e) => true,
                // @TODO: This is broken now with functions.
                AnonymousFunction { options, .. } => {
                    options.returns_scalar() || !options.is_length_preserving()
                },
                Literal(v) => !v.is_scalar(),
                Explode { .. } | Filter { .. } | Gather { .. } | Slice { .. } => true,
                Agg { .. } | Len => true,
                _ => false,
            }
        }
        if has_independent {
            Self::Independent
        } else if has_column {
            Self::MaintainsColumn
        } else {
            Self::InheritsContext
        }
    }
}

/// Row-index name and join suffix for the ORDER BY join of an ungrouped SELECT: the defaults,
/// or fresh names if those collide with a frame column or an output name.
fn order_by_join_helper_names(
    frame_schema: &Schema,
    output_names: &[PlSmallStr],
) -> (PlSmallStr, PlSmallStr) {
    const INDEX: &str = "__PL_INDEX";
    const SUFFIX: &str = "_right";
    let taken = |name: &str| frame_schema.contains(name) || output_names.iter().any(|n| n == name);
    let collides = |index: &str, suffix: &str| {
        taken(index)
            || output_names
                .iter()
                .any(|n| frame_schema.contains(n) && taken(&format!("{n}{suffix}")))
    };
    if !collides(INDEX, SUFFIX) {
        return (
            PlSmallStr::from_static(INDEX),
            PlSmallStr::from_static(SUFFIX),
        );
    }
    loop {
        let index = unique_column_name();
        let suffix = format_pl_smallstr!("_{}", unique_column_name());
        if !collides(&index, &suffix) {
            return (index, suffix);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_by_join_helper_names_skip_taken_names() {
        // The frame takes the defaults and the next generated names.
        let next: u64 = unique_column_name()
            .rsplit('_')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let mut names: Vec<PlSmallStr> = vec!["v".into(), "v_right".into(), "__PL_INDEX".into()];
        for i in next..next + 200 {
            names.push(format_pl_smallstr!("_POLARS_TMP_SQL_{i}"));
            names.push(format_pl_smallstr!("v__POLARS_TMP_SQL_{i}"));
        }
        let schema = Schema::from_iter(names.into_iter().map(|n| Field::new(n, DataType::Int32)));
        let output_names = [PlSmallStr::from_static("v")];

        let (index, suffix) = order_by_join_helper_names(&schema, &output_names);
        assert!(!schema.contains(&index) && index != "v");
        let suffixed = format!("v{suffix}");
        assert!(!schema.contains(&suffixed) && suffixed != "v");
    }
}
