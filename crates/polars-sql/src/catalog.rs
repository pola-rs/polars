//! Catalogs attached to a [`SQLContext`](crate::SQLContext): resolving table names to tables
//! of a catalog.
use std::ops::ControlFlow;
use std::sync::Arc;

use polars_catalog::{Catalog, CatalogSource};
use polars_core::prelude::*;
use polars_utils::aliases::PlHashMap;
use sqlparser::ast::{
    AccessExpr, BinaryOperator, ColumnDef, ColumnOption, CreateTableOptions,
    DataType as SQLDataType, Expr, Function, FunctionArg, FunctionArgExpr, FunctionArgOperator,
    FunctionArguments, HiveDistributionStyle, Ident, Insert, ObjectName, ObjectNamePart,
    OrderByExpr, OrderBySort, Query, SetExpr, SqlOption, Statement, TableAlias, TableFactor,
    TimezoneInfo, UnaryOperator, Value, ValueWithSpan, Visitor, VisitorMut, With,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Location, Span, Token};

use crate::dyn_visit;
use crate::show::ShowPattern;
use crate::sql_expr::order_by_sort_options;
use crate::sql_visitors::expr_references_any_column;
use crate::subquery::strip_nested;
use crate::table_functions::{is_quoted_location, quoted_file};
use crate::time_travel::{VersionSpec, is_version_part, split_version, with_version};
use crate::types::map_sql_dtype_to_polars;

/// What `INSERT OVERWRITE` replaces, as `SET partition_overwrite` gives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartitionOverwrite {
    /// Every row, or with `PARTITION (...)` the rows with its values.
    #[default]
    Static,
    /// The rows of the partitions that the new rows go to. An unpartitioned table is one
    /// partition.
    Dynamic,
}

/// An entry of `INSERT OVERWRITE <name> PARTITION (...)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionEntry {
    /// The column name, as written.
    pub column: String,
    /// The value, or `None` for an entry without one, which only dynamic mode accepts.
    pub value: Option<PartitionLiteral>,
}

/// The value of a `PARTITION` entry, as written: converting it to the column's type is up to
/// the caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PartitionLiteral {
    /// `NULL`.
    Null,
    /// `TRUE` or `FALSE`.
    Boolean(bool),
    /// A number, with its sign, as written.
    Number(String),
    /// A string.
    String(String),
    /// `DATE '<text>'`.
    Date(String),
    /// `TIME '<text>'`, without a time zone.
    Time(String),
    /// `TIMESTAMP '<text>'`, without a time zone.
    Timestamp(String),
    /// `TIMESTAMPTZ '<text>'`.
    TimestampTz(String),
}

/// The entries of the `PARTITION (...)` of an `INSERT`, in the order written.
pub(crate) fn partition_entries(insert: &Insert) -> PolarsResult<Vec<PartitionEntry>> {
    let Some(partitioned) = &insert.partitioned else {
        return Ok(vec![]);
    };
    let mut entries: Vec<PartitionEntry> = Vec::with_capacity(partitioned.len());
    for expr in partitioned {
        let (name, value) = match expr {
            Expr::BinaryOp {
                left,
                op: BinaryOperator::Eq,
                right,
            } => (left.as_ref(), Some(partition_literal(right)?)),
            other => (other, None),
        };
        let column = match name {
            Expr::Identifier(ident) => ident.value.clone(),
            Expr::CompoundIdentifier(_) => polars_bail!(
                SQLInterface: "`PARTITION` takes top-level columns only; found `{}`", name
            ),
            _ => polars_bail!(
                SQLInterface: "a `PARTITION` entry is `<column>` or `<column> = <literal>`; found `{}`", expr
            ),
        };
        polars_ensure!(
            entries.iter().all(|entry| entry.column != column),
            SQLInterface: "column '{}' is in `PARTITION` more than once", column
        );
        entries.push(PartitionEntry { column, value });
    }
    Ok(entries)
}

/// The literal of a `PARTITION` entry.
fn partition_literal(expr: &Expr) -> PolarsResult<PartitionLiteral> {
    let invalid =
        || polars_err!(SQLInterface: "a `PARTITION` value must be a literal; found `{}`", expr);
    Ok(match expr {
        Expr::Value(value) => match &value.value {
            Value::Null => PartitionLiteral::Null,
            Value::Boolean(value) => PartitionLiteral::Boolean(*value),
            Value::Number(number, false) => PartitionLiteral::Number(number.clone()),
            Value::SingleQuotedString(text) => PartitionLiteral::String(text.clone()),
            _ => return Err(invalid()),
        },
        Expr::UnaryOp {
            op: UnaryOperator::Minus,
            expr: inner,
        } => match inner.as_ref() {
            Expr::Value(ValueWithSpan {
                value: Value::Number(number, false),
                ..
            }) => PartitionLiteral::Number(format!("-{number}")),
            _ => return Err(invalid()),
        },
        Expr::TypedString(typed) => {
            let Value::SingleQuotedString(text) = &typed.value.value else {
                return Err(invalid());
            };
            let text = text.clone();
            let precision = matches!(
                typed.data_type,
                SQLDataType::Timestamp(Some(_), _)
                    | SQLDataType::Datetime(Some(_))
                    | SQLDataType::Time(Some(_), _)
            );
            polars_ensure!(
                !precision,
                SQLInterface: "a `PARTITION` value takes no precision; write `{}` without one", expr
            );
            match &typed.data_type {
                SQLDataType::Date => PartitionLiteral::Date(text),
                SQLDataType::Time(_, TimezoneInfo::None | TimezoneInfo::WithoutTimeZone) => {
                    PartitionLiteral::Time(text)
                },
                SQLDataType::Time(..) => polars_bail!(
                    SQLInterface: "a `PARTITION` time has no time zone; write it as `TIME` without one"
                ),
                SQLDataType::Timestamp(_, TimezoneInfo::WithTimeZone | TimezoneInfo::Tz) => {
                    PartitionLiteral::TimestampTz(text)
                },
                SQLDataType::Timestamp(..) | SQLDataType::Datetime(_) => {
                    PartitionLiteral::Timestamp(text)
                },
                _ => return Err(invalid()),
            }
        },
        _ => return Err(invalid()),
    })
}

/// A table of an attached catalog that a statement reads.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CatalogTable {
    /// The name the catalog was attached under.
    pub catalog: String,
    /// The table's identifier in the catalog: namespace parts, then the table name.
    pub identifier: Vec<String>,
    /// The ref the name means if no table has it (`t.branch_dev`).
    pub ref_suffix: Option<CatalogRefSuffix>,
    /// The branch a write names with `FOR VERSION AS OF`, if any.
    pub branch: Option<String>,
}

/// A ref named by a table suffix: `<table>.branch_<name>` or `<table>.tag_<name>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CatalogRefSuffix {
    /// Whether the suffix names a branch or a tag.
    pub kind: CatalogRefKind,
    /// The ref's name.
    pub name: String,
    /// The table's identifier, in the same catalog.
    pub parent: Vec<String>,
}

/// A catalog table that a query reads, at a version or as it is now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogRead {
    /// The table read.
    pub table: CatalogTable,
    /// The version read; `None` for the current snapshot.
    pub version: Option<VersionSpec>,
    /// The name to pass the scan of this read back under (see
    /// `SQLContext::execute_with_catalog_tables`): the full name, then the version if any.
    pub key: Vec<String>,
    /// Whether only some spellings of the name may name a ref.
    pub ref_spellings_differ: bool,
}

/// A namespace of an attached catalog.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CatalogNamespace {
    /// The name the catalog was attached under.
    pub catalog: String,
    /// The namespace parts.
    pub namespace: Vec<String>,
}

/// A DDL or DML statement on a catalog table or schema, for the caller to perform (see
/// [`SQLContext::catalog_statement`](crate::SQLContext::catalog_statement)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogStatement {
    /// `DROP TABLE [IF EXISTS] <name> [PURGE]`.
    DropTable {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table it resolves to.
        table: CatalogTable,
        /// `IF EXISTS`.
        if_exists: bool,
        /// `PURGE`: also delete the data files.
        purge: bool,
    },
    /// `CREATE [OR REPLACE] TABLE [IF NOT EXISTS] <name> (<column>, ...)`, or
    /// `... <name> AS <query>`.
    CreateTable {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to create.
        table: CatalogTable,
        /// `OR REPLACE`: an existing table is replaced.
        or_replace: bool,
        /// `IF NOT EXISTS`.
        if_not_exists: bool,
        /// The columns; empty with a query.
        schema: Schema,
        /// The query that fills the table, as SQL.
        query: Option<String>,
        /// The columns declared `NOT NULL`.
        required: Vec<String>,
        /// The table location, from `LOCATION` or the `location` option.
        location: Option<String>,
        /// The other `WITH` options, as table properties.
        properties: Vec<(String, String)>,
        /// The partition fields, in the order written; empty for an unpartitioned table.
        partition_by: Vec<CatalogPartitionField>,
    },
    /// `CREATE SCHEMA [IF NOT EXISTS] <name> [WITH (...)]`.
    CreateSchema {
        /// The schema name as the statement wrote it.
        name: String,
        /// The catalog namespace to create.
        namespace: CatalogNamespace,
        /// `IF NOT EXISTS`.
        if_not_exists: bool,
        /// The `WITH` options, as namespace properties.
        properties: Vec<(String, String)>,
    },
    /// `DROP SCHEMA [IF EXISTS] <name> [RESTRICT]`.
    DropSchema {
        /// The schema name as the statement wrote it.
        name: String,
        /// The catalog namespace to drop.
        namespace: CatalogNamespace,
        /// `IF EXISTS`.
        if_exists: bool,
    },
    /// `SHOW TABLES {IN|FROM} <schema> [LIKE|ILIKE '<pattern>']`: the tables of a namespace.
    ShowTables {
        /// The schema name as the statement wrote it.
        name: String,
        /// The catalog namespace to list.
        namespace: CatalogNamespace,
        /// The pattern the table names match.
        pattern: Option<ShowPattern>,
    },
    /// `SHOW SCHEMAS [{IN|FROM} <catalog>[.<schema>]] [LIKE|ILIKE '<pattern>']`.
    ShowSchemas {
        /// The namespaces to list the children of: each catalog's root, or the one written.
        parents: Vec<CatalogNamespace>,
        /// The namespace that one-part table names resolve to, if any.
        current: Option<CatalogNamespace>,
        /// The pattern the namespace names match.
        pattern: Option<ShowPattern>,
    },
    /// `INSERT INTO <name> [(<column>, ...)] <query>`, or `INSERT OVERWRITE ...`.
    Insert {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to write.
        table: CatalogTable,
        /// The columns written, as listed; empty for all, in the table's order.
        columns: Vec<String>,
        /// The query giving the rows, as SQL.
        query: String,
        /// For `INSERT OVERWRITE`, which rows of the table it replaces.
        overwrite: Option<PartitionOverwrite>,
        /// The entries of `INSERT OVERWRITE ... PARTITION (...)`; empty without the clause.
        /// A column with a value is not in the query: the value fills it.
        partition: Vec<PartitionEntry>,
    },
    /// `DELETE FROM <name> [WHERE <condition>]`.
    Delete {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to delete rows from.
        table: CatalogTable,
        /// The `WHERE` condition, as SQL, for messages.
        condition: Option<String>,
        /// Whether the condition has a subquery, which a catalog filter can't express.
        subquery: bool,
        /// The first part of the condition a catalog filter likely can't express, for messages.
        hint_unsupported_part: Option<String>,
    },
    /// `UPDATE <name> SET <column> = <value>, ... [WHERE <condition>]`.
    Update {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to update.
        table: CatalogTable,
        /// The `SET` columns, in the order written.
        columns: Vec<String>,
        /// The `WHERE` condition, as SQL, for messages.
        condition: Option<String>,
        /// Whether the condition has a subquery, which a catalog filter can't express.
        subquery: bool,
        /// The first part of the condition a catalog filter likely can't express, for messages.
        hint_unsupported_part: Option<String>,
    },
    /// `MERGE INTO <name> USING <source> ON <condition> WHEN ...`.
    Merge {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to merge into.
        table: CatalogTable,
    },
    /// `TRUNCATE [TABLE] [IF EXISTS] <name>`.
    Truncate {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to empty.
        table: CatalogTable,
        /// `IF EXISTS`.
        if_exists: bool,
    },
    /// `ALTER TABLE [IF EXISTS] <name> <operation>`.
    AlterTable {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to change.
        table: CatalogTable,
        /// `IF EXISTS`.
        if_exists: bool,
        /// The change, one per statement.
        operation: CatalogAlter,
    },
    /// `CALL [<catalog>.]system.<procedure>(<arg>, ...)`: a table maintenance procedure.
    Call {
        /// The `table` argument as the statement wrote it.
        name: String,
        /// The procedure, e.g. `rewrite_manifests`.
        procedure: String,
        /// The catalog table of the `table` argument.
        table: CatalogTable,
        /// The other arguments given, by name, in signature order; `NULL` ones are left out.
        args: Vec<(String, CallArg)>,
    },
}

impl CatalogStatement {
    /// The catalogs the statement acts on, and its first words, for messages.
    pub(crate) fn targets(&self) -> (Vec<&str>, &'static str) {
        let (catalog, what) = match self {
            Self::DropTable { table, .. } => (&table.catalog, "DROP TABLE"),
            Self::CreateTable { table, .. } => (&table.catalog, "CREATE TABLE"),
            Self::CreateSchema { namespace, .. } => (&namespace.catalog, "CREATE SCHEMA"),
            Self::DropSchema { namespace, .. } => (&namespace.catalog, "DROP SCHEMA"),
            Self::ShowTables { namespace, .. } => (&namespace.catalog, "SHOW TABLES"),
            Self::ShowSchemas { parents, .. } => {
                let catalogs = parents.iter().map(|p| p.catalog.as_str()).collect();
                return (catalogs, "SHOW SCHEMAS");
            },
            Self::Insert { table, .. } => (&table.catalog, "INSERT"),
            Self::Delete { table, .. } => (&table.catalog, "DELETE"),
            Self::Update { table, .. } => (&table.catalog, "UPDATE"),
            Self::Merge { table, .. } => (&table.catalog, "MERGE"),
            Self::Truncate { table, .. } => (&table.catalog, "TRUNCATE"),
            Self::AlterTable { table, .. } => (&table.catalog, "ALTER TABLE"),
            Self::Call { table, .. } => (&table.catalog, "CALL"),
        };
        (vec![catalog.as_str()], what)
    }
}

/// A literal argument of a `CALL`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallArg {
    /// A string literal.
    String(String),
    /// An integer literal.
    Int(i64),
    /// `TRUE` or `FALSE`.
    Bool(bool),
    /// `map('k', 'v', ...)`.
    Map(Vec<(String, String)>),
    /// `array('a', ...)`.
    Array(Vec<String>),
    /// `array(1, ...)`.
    IntArray(Vec<i64>),
    /// A timestamp, as microseconds since the epoch (UTC): an `older_than` argument.
    Timestamp(i64),
}

/// The procedures `CALL` runs, with their arguments in positional order (`table` first).
pub(crate) const CALL_PROCEDURES: &[(&str, &[&str])] = &[
    (
        "add_files",
        &[
            "table",
            "source_table",
            "partition_filter",
            "check_duplicate_files",
            "parallelism",
        ],
    ),
    (
        "expire_snapshots",
        &[
            "table",
            "older_than",
            "retain_last",
            "max_concurrent_deletes",
            "stream_results",
            "snapshot_ids",
            "clean_expired_metadata",
        ],
    ),
    (
        "remove_orphan_files",
        &[
            "table",
            "older_than",
            "location",
            "dry_run",
            "max_concurrent_deletes",
            "file_list_view",
            "equal_schemes",
            "equal_authorities",
            "prefix_mismatch_mode",
            "prefix_listing",
            "stream_results",
        ],
    ),
    (
        "rewrite_data_files",
        &["table", "strategy", "sort_order", "options", "where"],
    ),
    (
        "rewrite_manifests",
        &["table", "use_caching", "spec_id", "sort_by"],
    ),
];

/// A `CALL` as written: its procedure and arguments.
pub(crate) struct CallParts {
    /// The parts of the procedure name, e.g. `lake`, `system`, `rewrite_manifests`.
    pub name: Vec<String>,
    /// The procedure, as listed in [`CALL_PROCEDURES`].
    pub procedure: &'static str,
    /// The arguments by name, in signature order, without `NULL` ones.
    pub args: Vec<(String, CallArg)>,
}

/// The procedure and arguments of a `CALL`. Checks the procedure and argument names, not the
/// values.
pub(crate) fn call_parts(function: &Function) -> PolarsResult<CallParts> {
    let Some(parts) = name_parts(&function.name) else {
        polars_bail!(SQLInterface: "CALL takes a procedure name, found '{}'", function.name);
    };
    let procedure = parts.last().map(String::as_str).unwrap_or_default();
    let Some(&(procedure, signature)) = CALL_PROCEDURES
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(procedure))
    else {
        let supported: Vec<&str> = CALL_PROCEDURES.iter().map(|(name, _)| *name).collect();
        polars_bail!(
            SQLInterface: "unknown procedure '{}' in CALL; supported: {}",
            function.name, supported.join(", ")
        );
    };
    polars_ensure!(
        function.filter.is_none()
            && function.over.is_none()
            && function.null_treatment.is_none()
            && function.within_group.is_empty()
            && matches!(function.parameters, FunctionArguments::None),
        SQLInterface: "CALL takes a procedure and its arguments only: `{}`", function
    );
    let list = match &function.args {
        FunctionArguments::List(list)
            if list.duplicate_treatment.is_none() && list.clauses.is_empty() =>
        {
            list
        },
        FunctionArguments::None => polars_bail!(
            SQLInterface: "CALL {} needs an argument list, e.g. `{}(table => 'ns.t')`",
            function.name, function.name
        ),
        _ => polars_bail!(SQLInterface: "CALL takes literal arguments only: `{}`", function),
    };
    let mut args: Vec<(String, Option<CallArg>)> = Vec::new();
    let mut named = false;
    for (position, arg) in list.args.iter().enumerate() {
        let (name, value) = match arg {
            FunctionArg::Named {
                name,
                arg: FunctionArgExpr::Expr(value),
                operator: FunctionArgOperator::RightArrow,
            } => {
                named = true;
                (name.value.clone(), value)
            },
            FunctionArg::ExprNamed {
                name: Expr::Identifier(name),
                arg: FunctionArgExpr::Expr(value),
                operator: FunctionArgOperator::RightArrow,
            } => {
                named = true;
                (name.value.clone(), value)
            },
            FunctionArg::Unnamed(FunctionArgExpr::Expr(value)) => {
                polars_ensure!(
                    !named,
                    SQLInterface: "CALL {}: a positional argument cannot follow a named one",
                    function.name
                );
                let Some(name) = signature.get(position) else {
                    polars_bail!(
                        SQLInterface: "CALL {} takes at most {} arguments",
                        function.name, signature.len()
                    );
                };
                (name.to_string(), value)
            },
            _ => polars_bail!(
                SQLInterface: "CALL arguments are `value` or `name => value`, found `{}`", arg
            ),
        };
        let Some(name) = signature
            .iter()
            .find(|known| known.eq_ignore_ascii_case(&name))
        else {
            polars_bail!(
                SQLInterface: "unknown argument '{}' of procedure '{}'; supported: {}",
                name, procedure, signature.join(", ")
            );
        };
        polars_ensure!(
            args.iter().all(|(given, _)| given.as_str() != *name),
            SQLInterface: "argument '{}' of procedure '{}' is given twice", name, procedure
        );
        let value = match *name {
            // The forms of `FOR TIMESTAMP AS OF`: no offset is UTC.
            "older_than" if !is_null(value) => Some(CallArg::Timestamp(
                crate::time_travel::timestamp_micros(value).map_err(|_| {
                    polars_err!(
                        SQLInterface: "CALL {}: `older_than` takes an ISO timestamp or date, \
                        such as TIMESTAMP '2026-11-01 00:00:00'; found `{}`",
                        procedure, value
                    )
                })?,
            )),
            _ => call_arg(value)?,
        };
        args.push((name.to_string(), value));
    }
    args.sort_by_key(|(name, _)| signature.iter().position(|known| known == name));
    let args = args
        .into_iter()
        .filter_map(|(name, value)| value.map(|value| (name, value)))
        .collect();
    Ok(CallParts {
        name: parts,
        procedure,
        args,
    })
}

/// The parts of a table name given as a string, e.g. the `table` argument of a `CALL`.
pub(crate) fn table_name_parts(name: &str) -> Option<Vec<String>> {
    let mut parser = Parser::new(&GenericDialect).try_with_sql(name).ok()?;
    let name = parser.parse_object_name(false).ok()?;
    parser.expect_token(&Token::EOF).ok()?;
    name_parts(&name)
}

/// An integer literal, possibly negative; not a string of digits.
fn int_literal(value: &Expr) -> Option<i64> {
    match value {
        Expr::Value(v) => match &v.value {
            Value::Number(n, _) => n.parse().ok(),
            _ => None,
        },
        Expr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => int_literal(expr).and_then(i64::checked_neg),
        _ => None,
    }
}

/// A `CALL` argument value; `None` for `NULL`.
fn call_arg(value: &Expr) -> PolarsResult<Option<CallArg>> {
    let literal = |value: &Expr| match value {
        Expr::Value(v) => match &v.value {
            Value::SingleQuotedString(s) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    };
    let arg = match value {
        Expr::Value(v) => match &v.value {
            Value::SingleQuotedString(s) => Some(CallArg::String(s.clone())),
            Value::Boolean(b) => Some(CallArg::Bool(*b)),
            Value::Null => return Ok(None),
            _ => option_value(value)
                .and_then(|n| n.parse().ok())
                .map(CallArg::Int),
        },
        Expr::UnaryOp { .. } => option_value(value)
            .and_then(|n| n.parse().ok())
            .map(CallArg::Int),
        Expr::Function(function) => {
            let name = function.name.to_string();
            let values = match &function.args {
                FunctionArguments::List(list)
                    if list.duplicate_treatment.is_none() && list.clauses.is_empty() =>
                {
                    list.args
                        .iter()
                        .map(|arg| match arg {
                            FunctionArg::Unnamed(FunctionArgExpr::Expr(value)) => literal(value),
                            _ => None,
                        })
                        .collect::<Option<Vec<String>>>()
                },
                _ => None,
            };
            let ints = || match &function.args {
                FunctionArguments::List(list)
                    if list.duplicate_treatment.is_none() && list.clauses.is_empty() =>
                {
                    list.args
                        .iter()
                        .map(|arg| match arg {
                            FunctionArg::Unnamed(FunctionArgExpr::Expr(value)) => {
                                int_literal(value)
                            },
                            _ => None,
                        })
                        .collect::<Option<Vec<i64>>>()
                },
                _ => None,
            };
            match values {
                None if name.eq_ignore_ascii_case("array") => ints().map(CallArg::IntArray),
                Some(values) if name.eq_ignore_ascii_case("array") => Some(CallArg::Array(values)),
                Some(values) if name.eq_ignore_ascii_case("map") && values.len() % 2 == 0 => {
                    Some(CallArg::Map(
                        values
                            .chunks(2)
                            .map(|kv| (kv[0].clone(), kv[1].clone()))
                            .collect(),
                    ))
                },
                _ => None,
            }
        },
        _ => None,
    };
    match arg {
        Some(arg) => Ok(Some(arg)),
        None => polars_bail!(
            SQLInterface: "CALL arguments must be literals: strings, integers, booleans, NULL, \
            map('k', 'v', ...), array('a', ...) or array(1, ...); found `{}`",
            value
        ),
    }
}

/// The source of a catalog `MERGE`, planned by [`crate::SQLContext::catalog_merge_source`].
pub struct MergeSourcePlan {
    /// The `USING` relation, with the columns the statement reads.
    pub source: polars_lazy::frame::LazyFrame,
    /// Per key of `ON` (`target_column = source_expression`), the target column and the key
    /// over the source's columns.
    pub keys: Vec<(String, polars_plan::dsl::Expr)>,
}

/// A planned `WHEN` clause of a catalog `MERGE`.
pub struct MergeClausePlan {
    /// `update`, `delete`, `nothing` or `insert`.
    pub kind: &'static str,
    /// The clause's number in the statement, from 1.
    pub number: usize,
    /// Per target column written, its value over the columns of the plan's frame.
    pub columns: Vec<(String, polars_plan::dsl::Expr)>,
}

/// A catalog `MERGE`, planned by [`crate::SQLContext::catalog_merge_plan`].
pub struct MergePlan {
    /// The pairs of a target and a source row matching `ON`, with the index of the matched
    /// clause that applies (null if none does).
    pub pairs: polars_lazy::frame::LazyFrame,
    /// The source rows, with the index of the not-matched clause that applies (null if none).
    pub inserts: polars_lazy::frame::LazyFrame,
    /// The `WHEN MATCHED` clauses, in order.
    pub matched: Vec<MergeClausePlan>,
    /// The `WHEN NOT MATCHED` clauses, in order.
    pub not_matched: Vec<MergeClausePlan>,
}

/// A change to a catalog table's top-level columns, properties, layout, tags or branches, by an
/// `ALTER TABLE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogAlter {
    /// `ADD [COLUMN] [IF NOT EXISTS] <name> <type>`: a nullable column.
    AddColumn {
        /// The column name, as written.
        name: String,
        /// The column type.
        dtype: DataType,
        /// `IF NOT EXISTS`.
        if_not_exists: bool,
    },
    /// `DROP [COLUMN] [IF EXISTS] <name>`.
    DropColumn {
        /// The column name, as written.
        name: String,
        /// `IF EXISTS`.
        if_exists: bool,
    },
    /// `RENAME COLUMN <old> TO <new>`.
    RenameColumn {
        /// The current column name.
        old: String,
        /// The new column name.
        new: String,
    },
    /// `ALTER COLUMN <name> [SET DATA] TYPE <type>`.
    SetDataType {
        /// The column name, as written.
        name: String,
        /// The new column type.
        dtype: DataType,
    },
    /// `ALTER COLUMN <name> DROP NOT NULL`.
    DropNotNull {
        /// The column name, as written.
        name: String,
    },
    /// `SET TBLPROPERTIES ('key' = value, ...)`.
    SetProperties {
        /// The properties, in the order written.
        properties: Vec<(String, String)>,
    },
    /// `SET PARTITIONED BY (...)`, or `RESET PARTITIONED BY` (no fields): the table's partition
    /// spec from now on.
    SetPartitioning {
        /// The partition fields, in the order written.
        fields: Vec<CatalogPartitionField>,
    },
    /// `SET SORTED BY (...)`, or `RESET SORTED BY` (no fields): the table's sort order from now on.
    SetSortOrder {
        /// The sort fields, in the order written.
        fields: Vec<CatalogSortField>,
    },
    /// `CREATE [OR REPLACE] TAG | BRANCH`, `CREATE TAG | BRANCH IF NOT EXISTS` or
    /// `REPLACE TAG | BRANCH`: point a tag or branch at a snapshot.
    SetRef {
        /// A tag or a branch.
        kind: CatalogRefKind,
        /// The name, as written (case kept).
        name: String,
        /// What to do when a ref of the name exists, or doesn't.
        mode: CatalogRefMode,
        /// `AS OF VERSION <snapshot id>`; none for the current snapshot.
        snapshot_id: Option<i64>,
        /// `RETAIN <n> <unit>`: how long the ref is kept, in milliseconds.
        max_ref_age_ms: Option<i64>,
        /// `WITH SNAPSHOT RETENTION <n> SNAPSHOTS`: the snapshots a branch keeps, at least.
        min_snapshots_to_keep: Option<i32>,
        /// `WITH SNAPSHOT RETENTION <n> <unit>`: how long a branch keeps its snapshots, in
        /// milliseconds.
        max_snapshot_age_ms: Option<i64>,
    },
    /// `DROP TAG | BRANCH [IF EXISTS] <name>`.
    DropRef {
        /// A tag or a branch.
        kind: CatalogRefKind,
        /// The name, as written (case kept).
        name: String,
        /// `IF EXISTS`.
        if_exists: bool,
    },
}

/// The kind of a named Iceberg snapshot reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CatalogRefKind {
    /// A tag: a name for one snapshot.
    Tag,
    /// A branch: a line of snapshots that writes can extend.
    Branch,
}

/// What a statement that sets a tag or branch does with an existing ref of its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatalogRefMode {
    /// `CREATE`: the name must be free.
    Create,
    /// `CREATE ... IF NOT EXISTS`: nothing happens when the name is taken.
    CreateIfNotExists,
    /// `REPLACE`: the ref must exist.
    Replace,
    /// `CREATE OR REPLACE`: either.
    CreateOrReplace,
}

/// A partition field of a catalog table: an Iceberg transform of a column or a struct field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogPartitionField {
    /// The source as written: a column, then the struct fields down to the source (`s.f`).
    pub path: Vec<String>,
    /// The transform in Iceberg's notation: `identity`, `year`, `month`, `day`, `hour`,
    /// `bucket[N]` or `truncate[W]`.
    pub transform: String,
}

/// A sort field of a catalog table: an Iceberg transform of a column or a struct field, and its
/// direction and null order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogSortField {
    /// The source as written: a column, then the struct fields down to the source (`s.f`).
    pub path: Vec<String>,
    /// The transform, as [`CatalogPartitionField::transform`].
    pub transform: String,
    /// `DESC` rather than `ASC`.
    pub descending: bool,
    /// `NULLS FIRST` rather than `NULLS LAST`.
    pub nulls_first: bool,
}

impl CatalogTable {
    /// The catalog name followed by the identifier, the name the table is known by in SQL.
    pub fn full_name(&self) -> Vec<String> {
        std::iter::once(self.catalog.clone())
            .chain(self.identifier.iter().cloned())
            .collect()
    }
}

impl CatalogNamespace {
    /// The catalog name followed by the namespace parts.
    pub fn full_name(&self) -> Vec<String> {
        std::iter::once(self.catalog.clone())
            .chain(self.namespace.iter().cloned())
            .collect()
    }
}

/// Who reads the tables of a catalog.
#[derive(Clone)]
pub(crate) enum Owner {
    /// `register_catalog`: the caller scans the tables of a statement.
    Registered,
    /// `ATTACH`: the context reads the tables.
    Attached {
        catalog: Arc<dyn Catalog>,
        source: CatalogSource,
    },
}

#[derive(Clone)]
struct AttachedCatalog {
    name: String,
    /// The namespace of one-part table names.
    default_namespace: Option<Vec<String>>,
    owner: Owner,
}

/// The default catalog and the current namespace, which names without them refer to.
#[derive(Clone, Debug)]
pub(crate) struct CurrentCatalog {
    pub(crate) catalog: String,
    /// `None`: a name without a namespace refers to no table.
    pub(crate) namespace: Option<Vec<String>>,
}

/// The catalogs attached to a context.
#[derive(Clone, Default)]
pub(crate) struct CatalogRegistry {
    catalogs: Vec<AttachedCatalog>,
    current: Option<CurrentCatalog>,
}

impl CatalogRegistry {
    pub(crate) fn is_empty(&self) -> bool {
        self.catalogs.is_empty()
    }

    /// Attach a catalog; the same name replaces it, with the new `default_namespace`, and keeps
    /// its default status (`default` only ever sets the default). A name that differs from an
    /// attached one only in case is an error, so matching names ignoring case is never ambiguous.
    pub(crate) fn register(
        &mut self,
        name: &str,
        default_namespace: Option<Vec<String>>,
        default: bool,
    ) -> PolarsResult<()> {
        polars_ensure!(!name.is_empty(), InvalidOperation: "catalog name must not be empty");
        polars_ensure!(
            default_namespace.as_ref().is_none_or(|ns| !ns.is_empty() && ns.iter().all(|p| !p.is_empty())),
            InvalidOperation: "the default namespace of catalog '{}' must have non-empty parts", name
        );
        if let Some(other) = self
            .catalogs
            .iter()
            .find(|c| c.name != name && c.name.eq_ignore_ascii_case(name))
        {
            polars_bail!(
                InvalidOperation: "catalog '{}' differs from attached catalog '{}' only in case; use that name, or unregister it first",
                name, other.name
            );
        }
        self.ensure_registered(name)?;
        let keep_default = self.default_catalog() == Some(name);
        self.remove(name);
        self.catalogs.push(AttachedCatalog {
            name: name.to_string(),
            default_namespace,
            owner: Owner::Registered,
        });
        if default || keep_default {
            self.set_default(name)?;
        }
        Ok(())
    }

    /// Attach a catalog with `ATTACH`. The default catalog and the current namespace stay.
    pub(crate) fn attach(
        &mut self,
        name: &str,
        mut owner: Owner,
        or_replace: bool,
        if_not_exists: bool,
    ) -> PolarsResult<()> {
        let position = self.position(name);
        if let Some(existing) = position.map(|idx| &self.catalogs[idx]) {
            if if_not_exists {
                return Ok(());
            }
            if matches!(existing.owner, Owner::Registered) {
                return Err(registered_error(&existing.name));
            }
            polars_ensure!(
                or_replace,
                SQLInterface: "catalog '{}' is attached already; detach it first, or use `ATTACH OR REPLACE`",
                existing.name
            );
        }
        // The names of one catalog share its client, and so its configuration.
        let new_source = owner.source().cloned();
        for catalog in &mut self.catalogs {
            if catalog.owner.source() == new_source.as_ref() {
                match or_replace {
                    true => catalog.owner = owner.clone(),
                    false => owner = catalog.owner.clone(),
                }
            }
        }
        match position {
            Some(idx) => self.catalogs[idx].owner = owner,
            None => self.catalogs.push(AttachedCatalog {
                name: name.to_string(),
                default_namespace: None,
                owner,
            }),
        }
        Ok(())
    }

    /// Detach a catalog that `ATTACH` attached (exact name, else ignoring case).
    pub(crate) fn detach(&mut self, name: &str, if_exists: bool) -> PolarsResult<()> {
        match self.position(name).map(|idx| &self.catalogs[idx]) {
            None => polars_ensure!(if_exists, SQLInterface: "catalog '{}' is not attached", name),
            Some(catalog) if matches!(catalog.owner, Owner::Registered) => {
                return Err(registered_error(&catalog.name));
            },
            Some(_) => {
                self.remove(name);
            },
        }
        Ok(())
    }

    /// An error if `ATTACH` attached `name`.
    fn ensure_registered(&self, name: &str) -> PolarsResult<()> {
        if let Some(name) = self.catalog_name(name) {
            polars_ensure!(
                self.attached(name).is_none(),
                InvalidOperation: "catalog '{}' was attached with ATTACH; use DETACH", name
            );
        }
        Ok(())
    }

    /// The catalogs that `ATTACH` attached, in the order they were attached.
    pub(crate) fn attached_sources(&self) -> impl Iterator<Item = (&str, &CatalogSource)> {
        self.catalogs
            .iter()
            .filter_map(|c| Some((c.name.as_str(), c.owner.source()?)))
    }

    /// The client and source of `name`, if `ATTACH` attached it.
    pub(crate) fn attached(&self, name: &str) -> Option<(&Arc<dyn Catalog>, &CatalogSource)> {
        match &self.catalogs[self.position(name)?].owner {
            Owner::Attached { catalog, source } => Some((catalog, source)),
            Owner::Registered => None,
        }
    }

    /// The name of the default catalog.
    pub(crate) fn default_catalog(&self) -> Option<&str> {
        self.current.as_ref().map(|c| c.catalog.as_str())
    }

    /// The default catalog and the current namespace.
    pub(crate) fn current(&self) -> Option<&CurrentCatalog> {
        self.current.as_ref()
    }

    /// Set the default catalog and the current namespace; `None` for none. The catalog must be
    /// attached.
    pub(crate) fn set_current(&mut self, current: Option<CurrentCatalog>) -> PolarsResult<()> {
        if let Some(current) = &current {
            polars_ensure!(
                self.catalogs.iter().any(|c| c.name == current.catalog),
                SQLInterface: "catalog '{}' is not attached", current.catalog
            );
        }
        self.current = current;
        Ok(())
    }

    /// The attached catalogs' names, in the order they were attached.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.catalogs.iter().map(|c| c.name.as_str())
    }

    /// The namespace that one-part table names resolve to.
    pub(crate) fn current_namespace(&self) -> Option<CatalogNamespace> {
        let current = self.current.as_ref()?;
        Some(CatalogNamespace {
            catalog: current.catalog.clone(),
            namespace: current.namespace.clone()?,
        })
    }

    /// Make an attached catalog (exact name, else ignoring case) the default, with its default
    /// namespace as the current one.
    pub(crate) fn set_default(&mut self, name: &str) -> PolarsResult<()> {
        let Some(idx) = self.position(name) else {
            polars_bail!(SQLInterface: "catalog '{}' is not attached", name);
        };
        let catalog = &self.catalogs[idx];
        self.current = Some(CurrentCatalog {
            catalog: catalog.name.clone(),
            namespace: catalog.default_namespace.clone(),
        });
        Ok(())
    }

    /// `USE <parts>`: a catalog, a catalog and a namespace, or a namespace of the default
    /// catalog. A catalog name wins over a namespace.
    pub(crate) fn use_name(&mut self, parts: &[String]) -> PolarsResult<()> {
        if let [name] = parts
            && self.position(name).is_some()
        {
            return self.set_default(name);
        }
        let Some((catalog, namespace)) = self.select(parts) else {
            polars_bail!(
                SQLInterface: "'{}' is not an attached catalog, and no default catalog is set; write `USE <catalog>.<namespace>`",
                parts[0]
            );
        };
        self.current = Some(CurrentCatalog {
            catalog: catalog.name.clone(),
            namespace: Some(namespace.to_vec()),
        });
        Ok(())
    }

    /// Detach a catalog that `register_catalog` attached, returning the name it had.
    pub(crate) fn unregister(&mut self, name: &str) -> PolarsResult<Option<String>> {
        self.ensure_registered(name)?;
        Ok(self.remove(name))
    }

    fn remove(&mut self, name: &str) -> Option<String> {
        let idx = self.position(name)?;
        let removed = self.catalogs.remove(idx).name;
        if self.default_catalog() == Some(removed.as_str()) {
            self.current = None;
        }
        Some(removed)
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.catalogs
            .iter()
            .position(|c| c.name == name)
            .or_else(|| {
                self.catalogs
                    .iter()
                    .position(|c| c.name.eq_ignore_ascii_case(name))
            })
    }

    /// The attached catalog called `name` (exact, else ignoring case).
    pub(crate) fn catalog_name(&self, name: &str) -> Option<&str> {
        self.position(name).map(|i| self.catalogs[i].name.as_str())
    }

    /// The attached catalog a table name explicitly starts with.
    pub(crate) fn named_catalog(&self, parts: &[String]) -> Option<&str> {
        match parts {
            [first, _, ..] => self.catalog_name(first),
            _ => None,
        }
    }

    /// The catalog table a table name refers to: a leading part naming an attached catalog
    /// selects it, else the default catalog. A name without namespace parts gets the current
    /// namespace in the default catalog, else the catalog's default namespace. `None` if no
    /// catalog applies.
    pub(crate) fn resolve(&self, parts: &[String]) -> Option<CatalogTable> {
        let (catalog, rest) = self.select(parts)?;
        let identifier = match rest {
            [table] => {
                let mut identifier = self.namespace_of(catalog)?;
                identifier.push(table.clone());
                identifier
            },
            _ => rest.to_vec(),
        };
        let ref_suffix = match catalog.owner {
            Owner::Registered => self.ref_suffix(parts, rest),
            Owner::Attached { .. } => None,
        };
        Some(CatalogTable {
            catalog: catalog.name.clone(),
            identifier,
            ref_suffix,
            branch: None,
        })
    }

    /// The namespace of one-part table names of `catalog`.
    fn namespace_of(&self, catalog: &AttachedCatalog) -> Option<Vec<String>> {
        match &self.current {
            Some(current) if current.catalog == catalog.name => current.namespace.clone(),
            _ => catalog.default_namespace.clone(),
        }
    }

    /// The ref `parts` name if no table has that name (`<table>.branch_<name>`).
    fn ref_suffix(&self, parts: &[String], rest: &[String]) -> Option<CatalogRefSuffix> {
        let [_, .., last] = rest else {
            return None;
        };
        let (kind, name) = if let Some(name) = last.strip_prefix("branch_") {
            (CatalogRefKind::Branch, name)
        } else {
            (CatalogRefKind::Tag, last.strip_prefix("tag_")?)
        };
        if name.is_empty() {
            return None;
        }
        let parent = self.resolve(&parts[..parts.len() - 1])?;
        Some(CatalogRefSuffix {
            kind,
            name: name.to_string(),
            parent: parent.identifier,
        })
    }

    /// The catalog namespace a schema name refers to: a leading part naming an attached catalog
    /// selects it, else the default catalog; the other parts are the namespace (never relative
    /// to a default namespace). `None` if no catalog applies.
    pub(crate) fn resolve_namespace(&self, parts: &[String]) -> Option<CatalogNamespace> {
        let (catalog, rest) = self.select(parts)?;
        Some(CatalogNamespace {
            catalog: catalog.name.clone(),
            namespace: rest.to_vec(),
        })
    }

    /// The catalog a name selects, and the name's other parts.
    fn select<'a>(&self, parts: &'a [String]) -> Option<(&AttachedCatalog, &'a [String])> {
        let named = match parts {
            [first, rest @ ..] if !rest.is_empty() => self.position(first).map(|idx| (idx, rest)),
            _ => None,
        };
        let (idx, rest) = match named {
            Some(named) => named,
            None => (self.position(self.default_catalog()?)?, parts),
        };
        Some((&self.catalogs[idx], rest))
    }

    /// Why a table name that nothing resolved is not a catalog table, if a catalog could have
    /// applied.
    pub(crate) fn unresolved_hint(&self, parts: &[String]) -> Option<String> {
        if self.is_empty() || self.resolve(parts).is_some() {
            return None;
        }
        let catalog = match self.named_catalog(parts) {
            Some(named) => named,
            None => match self.default_catalog() {
                Some(default) => default,
                None => return Some("; no default catalog is set".to_string()),
            },
        };
        Some(format!("; catalog '{catalog}' has no default namespace"))
    }
}

impl Owner {
    fn source(&self) -> Option<&CatalogSource> {
        match self {
            Self::Registered => None,
            Self::Attached { source, .. } => Some(source),
        }
    }
}

fn registered_error(name: &str) -> PolarsError {
    polars_err!(
        SQLInterface: "catalog '{}' was attached with `register_catalog`; use `unregister_catalog`",
        name
    )
}

/// The identifier parts of a table name, or `None` if a part is not an identifier.
pub(crate) fn name_parts(name: &ObjectName) -> Option<Vec<String>> {
    name.0
        .iter()
        .map(|part| part.as_ident().map(|ident| ident.value.clone()))
        .collect()
}

/// A table name as a statement wrote it, and the full name of the catalog table it refers to.
pub(crate) type RewrittenName = (Vec<String>, Vec<String>);

/// The names a statement wrote for its catalog tables, by the position of each rewritten name
/// (its first part's span start), so a table is also known by the name written there.
pub(crate) type CatalogSpellings = PlHashMap<(u64, u64), Vec<String>>;

/// As `METADATA_TABLES` in Python.
const METADATA_TABLES: [&str; 14] = [
    "all_data_files",
    "all_delete_files",
    "all_files",
    "all_manifests",
    "data_files",
    "delete_files",
    "entries",
    "files",
    "history",
    "manifests",
    "metadata_log_entries",
    "partitions",
    "refs",
    "snapshots",
];

/// Whether `name` is a metadata table such as `t$snapshots`. Other names can have a `$` too.
pub(crate) fn is_metadata_table(name: &str) -> bool {
    name.rsplit_once('$').is_some_and(|(table, kind)| {
        !table.is_empty() && METADATA_TABLES.contains(&kind.to_lowercase().as_str())
    })
}

/// Whether `parts` name `information_schema.columns`, which lists the tables of the context.
pub(crate) fn is_built_in(parts: &[String]) -> bool {
    matches!(parts, [schema, table] if schema.eq_ignore_ascii_case("information_schema")
        && table.eq_ignore_ascii_case("columns"))
}

/// The position a rewritten name is known by in `CatalogSpellings`.
pub(crate) fn name_position(name: &ObjectName) -> Option<(u64, u64)> {
    let start = name.0.first()?.as_ident()?.span.start;
    Some((start.line, start.column))
}

/// Rewrite the names of catalog tables in `stmt` to their full names, `lineitem` to
/// `onelake.tpch.lineitem`, so the rest of the translation knows them by that name. Names of
/// CTEs in scope and of local tables (`is_local`) are left alone. Returns each rewritten name
/// as written with its full name, and where each name was written.
pub(crate) fn rewrite_catalog_names(
    stmt: &mut Statement,
    resolve: impl Fn(&[String]) -> Option<Vec<String>>,
    is_local: impl Fn(&str) -> bool,
) -> PolarsResult<(Vec<RewrittenName>, CatalogSpellings)> {
    let mut registered = RegisteredAliases(Vec::new());
    let _ = dyn_visit::visit(&*stmt, &mut registered);
    let mut rewriter = Rewriter {
        resolve,
        is_local,
        registered_aliases: registered.0,
        cte_scopes: Vec::new(),
        with_stack: Vec::new(),
        rewritten: Vec::new(),
        unresolved: Vec::new(),
        spellings: CatalogSpellings::default(),
        made_up_positions: 0,
    };
    if let ControlFlow::Break(err) = dyn_visit::visit_mut(stmt, &mut rewriter) {
        return Err(err);
    }
    rewriter.check_unresolved()?;
    Ok((rewriter.rewritten, rewriter.spellings))
}

/// The error for a name `written` whose catalog table `full` has the dotted name of a local table.
pub(crate) fn ambiguous_name_error(written: &str, full: &[String]) -> PolarsError {
    polars_err!(
        SQLInterface: "table '{}' refers to catalog table '{}', which is also the name of a registered table, CTE or alias; rename one of them",
        written, display_name(full)
    )
}

fn same_dotted_name_error(a: &[String], b: &[String]) -> PolarsError {
    polars_err!(
        SQLInterface: "tables {} and {} have the same dotted name, which SQL cannot tell apart",
        display_name(a), display_name(b)
    )
}

/// The aliases of the statement's derived tables, table functions and `UNNEST`s, which are
/// registered as tables while the statement runs (#30070), wherever they are written.
struct RegisteredAliases(Vec<String>);

impl Visitor for RegisteredAliases {
    type Break = ();

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
        let alias = match factor {
            TableFactor::Table {
                args: Some(_),
                alias,
                ..
            }
            | TableFactor::Derived { alias, .. }
            | TableFactor::UNNEST { alias, .. }
            | TableFactor::Pivot { alias, .. }
            | TableFactor::Unpivot { alias, .. } => alias.as_ref(),
            _ => None,
        };
        self.0.extend(alias.map(|alias| alias.name.value.clone()));
        ControlFlow::Continue(())
    }
}

struct Rewriter<R, L> {
    resolve: R,
    is_local: L,
    /// Aliases that tables of the same name would be looked up as (see [`RegisteredAliases`]).
    registered_aliases: Vec<String>,
    /// The CTE names visible in each enclosing query.
    cte_scopes: Vec<Vec<String>>,
    /// The `WITH` clauses of the queries being visited, taken out while their bodies are visited.
    with_stack: Vec<Option<With>>,
    rewritten: Vec<RewrittenName>,
    /// The names of tables that no catalog gives.
    unresolved: Vec<Vec<String>>,
    spellings: CatalogSpellings,
    /// The number of names with a made-up position: of `TABLE x`, and names in single quotes.
    made_up_positions: u64,
}

impl<R, L> Rewriter<R, L>
where
    R: Fn(&[String]) -> Option<Vec<String>>,
    L: Fn(&str) -> bool,
{
    fn is_cte(&self, name: &str) -> bool {
        self.cte_scopes
            .iter()
            .flatten()
            .any(|cte| cte.eq_ignore_ascii_case(name))
    }

    /// Whether `parts` names no built-in table, CTE or local table.
    fn may_be_catalog_table(&self, parts: &[String]) -> bool {
        let written = parts.join(".");
        !(is_built_in(parts) || self.is_cte(&written) || (self.is_local)(&written))
    }

    /// Record `parts` as referring to the catalog table `full`. Tables are looked up by their
    /// dotted name, so it must be the catalog table's alone.
    fn record(&mut self, parts: &[String], full: &[String]) -> PolarsResult<()> {
        let key = full.join(".");
        let is_alias = self
            .registered_aliases
            .iter()
            .any(|alias| alias.eq_ignore_ascii_case(&key));
        if is_alias || self.is_cte(&key) || (self.is_local)(&key) {
            return Err(ambiguous_name_error(&display_name(parts), full));
        }
        if let Some((_, other)) = self
            .rewritten
            .iter()
            .find(|(_, other)| other.join(".") == key && other != full)
        {
            return Err(same_dotted_name_error(other, full));
        }
        if !self.rewritten.iter().any(|(written, _)| written == parts) {
            self.rewritten.push((parts.to_vec(), full.to_vec()));
        }
        Ok(())
    }

    /// An error if a name that no catalog gives has the dotted name of a catalog table.
    fn check_unresolved(&self) -> PolarsResult<()> {
        for parts in &self.unresolved {
            let key = parts.join(".");
            let is_same = |full: &[String]| {
                full.len() == parts.len()
                    && (full.iter().zip(parts)).all(|(a, b)| a.eq_ignore_ascii_case(b))
            };
            if let Some((_, full)) = (self.rewritten.iter())
                .find(|(_, full)| full.join(".").eq_ignore_ascii_case(&key) && !is_same(full))
            {
                return Err(same_dotted_name_error(parts, full));
            }
        }
        Ok(())
    }

    /// A span that no other name has. Line 0 is never a position in the query text.
    fn made_up_span(&mut self) -> Span {
        self.made_up_positions += 1;
        let at = Location::new(0, self.made_up_positions);
        Span::new(at, at)
    }

    /// Replace `TABLE x` of a catalog table by `SELECT * FROM x`, whose table name the visit
    /// then rewrites (sqlparser's `TABLE` holds at most two name parts).
    fn desugar_table(&mut self, body: &mut SetExpr) {
        match body {
            SetExpr::SetOperation { left, right, .. } => {
                self.desugar_table(left);
                self.desugar_table(right);
            },
            SetExpr::Table(table) => {
                let parts: Vec<String> = table
                    .schema_name
                    .iter()
                    .chain(&table.table_name)
                    .cloned()
                    .collect();
                if parts.is_empty() || !self.may_be_catalog_table(&parts) {
                    return;
                }
                match (self.resolve)(&parts) {
                    Some(_) => *body = select_star_from(&parts, self.made_up_span()),
                    None => self.unresolved.push(parts),
                }
            },
            _ => {},
        }
    }
}

impl<R, L> VisitorMut for Rewriter<R, L>
where
    R: Fn(&[String]) -> Option<Vec<String>>,
    L: Fn(&str) -> bool,
{
    type Break = PolarsError;

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<PolarsError> {
        // A non-recursive CTE is visible after its definition, as `register_ctes` registers them.
        let mut with = query.with.take();
        let mut names = Vec::new();
        if let Some(with) = with.as_mut() {
            let all: Vec<String> = with
                .cte_tables
                .iter()
                .map(|cte| cte.alias.name.value.clone())
                .collect();
            let recursive = with.recursive;
            for cte in &mut with.cte_tables {
                self.cte_scopes.push(if recursive {
                    all.clone()
                } else {
                    names.clone()
                });
                let flow = dyn_visit::visit_mut(&mut *cte.query, self);
                self.cte_scopes.pop();
                flow?;
                names.push(cte.alias.name.value.clone());
            }
        }
        self.cte_scopes.push(names);
        self.with_stack.push(with);
        self.desugar_table(&mut query.body);
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, query: &mut Query) -> ControlFlow<PolarsError> {
        self.cte_scopes.pop();
        query.with = self.with_stack.pop().flatten();
        ControlFlow::Continue(())
    }

    fn pre_visit_statement(&mut self, stmt: &mut Statement) -> ControlFlow<PolarsError> {
        // `DESCRIBE <table>` names its table as `FROM` does.
        if let Statement::ExplainTable { table_name, .. } = stmt
            && let SetExpr::Select(mut select) = select_star_from(&[], Span::empty())
            && let TableFactor::Table { name, .. } = &mut select.from[0].relation
        {
            *name = table_name.clone();
            self.pre_visit_table_factor(&mut select.from[0].relation)?;
            if let TableFactor::Table { name, .. } = &select.from[0].relation {
                *table_name = name.clone();
            }
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, factor: &mut TableFactor) -> ControlFlow<PolarsError> {
        // A name with arguments is a table function.
        let TableFactor::Table {
            name,
            args: None,
            version,
            alias,
            ..
        } = factor
        else {
            return ControlFlow::Continue(());
        };
        let Some(parts) = name_parts(name) else {
            return ControlFlow::Continue(());
        };
        if parts.iter().any(|part| is_version_part(part)) {
            return ControlFlow::Break(polars_err!(
                SQLInterface: "invalid table name {}", name
            ));
        }
        // A path in single quotes is a file, also with a default catalog.
        if quoted_file(name).is_some() || !self.may_be_catalog_table(&parts) {
            // a time travel clause is refused where the table is read
            return ControlFlow::Continue(());
        }
        if is_quoted_location(name) {
            self.unresolved.push(parts);
            return ControlFlow::Continue(());
        }
        let spec = match version
            .as_ref()
            .map(VersionSpec::from_table_version)
            .transpose()
        {
            Ok(spec) => spec,
            Err(err) => return ControlFlow::Break(err),
        };
        // A versioned read is its own relation, known by the name and the version.
        let key = with_version(parts.clone(), spec.as_ref());
        if let Some(full) = (self.resolve)(&key) {
            if let Err(err) =
                refuse_at_name(name).and_then(|_| refuse_at_alias(name, alias.as_ref()))
            {
                return ControlFlow::Break(err);
            }
            if let Err(err) = self.record(&key, &full) {
                return ControlFlow::Break(err);
            }
            let mut span = name.0[0]
                .as_ident()
                .map_or_else(Span::empty, |ident| ident.span);
            // The parser gives no position to a name in single quotes.
            if span == Span::empty() {
                span = self.made_up_span();
            }
            *name = object_name(&full, span);
            if let Some(position) = name_position(name) {
                self.spellings.insert(position, parts);
            }
            *version = None;
        } else {
            self.unresolved.push(parts);
        }
        ControlFlow::Continue(())
    }
}

/// An error for an unquoted `@` in a catalog table name (`t@dev`).
pub(crate) fn refuse_at_name(name: &ObjectName) -> PolarsResult<()> {
    let at = name
        .0
        .iter()
        .filter_map(|part| part.as_ident())
        .find(|ident| ident.quote_style.is_none() && ident.value.contains('@'));
    if let Some(ident) = at {
        polars_bail!(
            SQLInterface: "unquoted `@` in table name {}: for a branch, write <table> FOR VERSION AS OF '<branch>'; for a table of that name, quote it (\"{}\")",
            name, ident.value
        );
    }
    Ok(())
}

/// An error for an alias such as `@dev` without `AS` on a catalog table.
pub(crate) fn refuse_at_alias(name: &ObjectName, alias: Option<&TableAlias>) -> PolarsResult<()> {
    let Some(alias) = alias.filter(|alias| !alias.explicit && alias.name.quote_style.is_none())
    else {
        return Ok(());
    };
    if let Some(branch) = alias.name.value.strip_prefix('@') {
        polars_bail!(
            SQLInterface: "`{} {}` would name table '{}' with alias '{}': for branch '{}', write FOR VERSION AS OF '{}' (for the alias, AS \"{}\")",
            name, alias.name, name, alias.name, branch, branch, alias.name
        );
    }
    Ok(())
}

/// A table name whose parts all have `span`, so the name keeps the position it was written at.
fn object_name(parts: &[String], span: Span) -> ObjectName {
    let ident = |part: &String| Ident {
        value: part.clone(),
        quote_style: None,
        span,
    };
    ObjectName(
        parts
            .iter()
            .map(|part| ObjectNamePart::Identifier(ident(part)))
            .collect(),
    )
}

/// `SELECT * FROM <parts>`, with the name at `span`.
fn select_star_from(parts: &[String], span: Span) -> SetExpr {
    let mut stmts = Parser::parse_sql(&GenericDialect, "SELECT * FROM t").unwrap();
    let Statement::Query(query) = stmts.remove(0) else {
        unreachable!()
    };
    let mut body = *query.body;
    if let SetExpr::Select(select) = &mut body
        && let TableFactor::Table { name, .. } = &mut select.from[0].relation
    {
        *name = object_name(parts, span);
    }
    body
}

/// The schema of a catalog table from its column definitions, and its `NOT NULL` columns.
pub(crate) fn create_table_columns(columns: &[ColumnDef]) -> PolarsResult<(Schema, Vec<String>)> {
    let mut schema = Schema::with_capacity(columns.len());
    let mut required = Vec::new();
    for col in columns {
        let name = col.name.value.as_str();
        let mut not_null = None;
        for option in &col.options {
            let is_not_null = match &option.option {
                ColumnOption::NotNull => true,
                ColumnOption::Null => false,
                // the default of a nullable column anyway
                ColumnOption::Default(expr) if is_null(expr) => continue,
                _ => polars_bail!(
                    SQLInterface: "only NOT NULL constraints are supported for catalog tables; found `{}` on column '{}'",
                    option, name
                ),
            };
            polars_ensure!(
                not_null.is_none_or(|n| n == is_not_null),
                SQLInterface: "conflicting NULL/NOT NULL declarations for column '{}'", name
            );
            not_null = Some(is_not_null);
        }
        let dtype = map_sql_dtype_to_polars(&col.data_type)?;
        schema
            .try_insert(name.into(), dtype)
            .map_err(|_| polars_err!(Duplicate: "column '{}' is defined more than once", name))?;
        if not_null == Some(true) {
            required.push(name.to_string());
        }
    }
    Ok((schema, required))
}

/// The name and type of a column added by `ALTER TABLE ... ADD COLUMN`, which is nullable.
pub(crate) fn alter_table_column(col: &ColumnDef) -> PolarsResult<(String, DataType)> {
    let name = col.name.value.as_str();
    for option in &col.options {
        match &option.option {
            ColumnOption::Null => {},
            ColumnOption::Default(expr) if is_null(expr) => {},
            ColumnOption::NotNull => polars_bail!(
                SQLInterface: "`ADD COLUMN ... NOT NULL` is not supported: the table's rows have no value for column '{}'",
                name
            ),
            _ => polars_bail!(
                SQLInterface: "`ADD COLUMN` takes only NULL or DEFAULT NULL; found `{}` on column '{}'",
                option, name
            ),
        }
    }
    Ok((name.to_string(), map_sql_dtype_to_polars(&col.data_type)?))
}

/// Whether `expr` is the literal `NULL`.
fn is_null(expr: &Expr) -> bool {
    matches!(
        strip_nested(expr),
        Expr::Value(ValueWithSpan {
            value: Value::Null,
            ..
        })
    )
}

/// The properties of an `ALTER TABLE ... SET TBLPROPERTIES (...)`.
pub(crate) fn alter_table_properties(options: &[SqlOption]) -> PolarsResult<Vec<(String, String)>> {
    let mut properties: Vec<(String, String)> = Vec::new();
    for option in options {
        let (key, value) = option_key_value(option, "table", &["location", "format-version"])?;
        polars_ensure!(
            !RESERVED_TABLE_PROPERTIES.contains(&key) && key != "format-version",
            SQLInterface: "table property '{}' is reserved by Iceberg", key
        );
        polars_ensure!(
            key != "location",
            SQLInterface: "a table's location is not a property and cannot be set"
        );
        polars_ensure!(
            properties.iter().all(|(k, _)| k != key),
            SQLInterface: "duplicate table property '{}'", key
        );
        properties.push((key.to_string(), value));
    }
    Ok(properties)
}

/// Iceberg's reserved table properties, other than `format-version`, which a create may set.
const RESERVED_TABLE_PROPERTIES: [&str; 8] = [
    "uuid",
    "snapshot-count",
    "current-snapshot-id",
    "current-snapshot-summary",
    "current-snapshot-timestamp-ms",
    "current-schema",
    "default-partition-spec",
    "default-sort-order",
];

/// Table properties, in the order written.
type TableProperties = Vec<(String, String)>;

/// The location and properties of a catalog table, from `LOCATION` and `WITH (...)`.
pub(crate) fn create_table_options(
    options: &CreateTableOptions,
    location_clause: Option<&str>,
) -> PolarsResult<(Option<String>, TableProperties)> {
    let options = match options {
        CreateTableOptions::None => &[][..],
        CreateTableOptions::With(options) => options.as_slice(),
        CreateTableOptions::TableProperties(_) => {
            polars_bail!(SQLInterface: "`TBLPROPERTIES` is not supported; use `WITH (...)` instead")
        },
        _ => {
            polars_bail!(SQLInterface: "table `OPTIONS` clauses are not supported; use `WITH (...)` instead")
        },
    };
    let mut location = location_clause.map(str::to_string);
    let mut properties = TableProperties::new();
    for option in options {
        let (key, value) = option_key_value(option, "table", &["location", "format-version"])?;
        polars_ensure!(
            !RESERVED_TABLE_PROPERTIES.contains(&key),
            SQLInterface: "table option '{}' is reserved by Iceberg", key
        );
        if key == "location" {
            polars_ensure!(
                location_clause.is_none(),
                SQLInterface: "`LOCATION` and table option 'location' cannot be combined"
            );
            polars_ensure!(location.is_none(), SQLInterface: "duplicate table option 'location'");
            location = Some(value);
        } else {
            polars_ensure!(
                properties.iter().all(|(k, _)| k != key),
                SQLInterface: "duplicate table option '{}'", key
            );
            properties.push((key.to_string(), value));
        }
    }
    if let Some(location) = &location {
        polars_ensure!(
            is_absolute_location(location),
            SQLInterface: "location must be an absolute path or a URI; found '{}'", location
        );
    }
    Ok((location, properties))
}

/// The partition fields of a catalog table, from `PARTITION BY (...)` or `PARTITIONED BY (...)`.
pub(crate) fn create_table_partitioning(
    partition_by: Option<&Expr>,
    hive_distribution: &HiveDistributionStyle,
) -> PolarsResult<Vec<CatalogPartitionField>> {
    // Each field with its SQL, for messages.
    let fields: Vec<(CatalogPartitionField, String)> = match (partition_by, hive_distribution) {
        (Some(_), HiveDistributionStyle::PARTITIONED { .. }) => {
            polars_bail!(SQLInterface: "`PARTITION BY` and `PARTITIONED BY` cannot be combined")
        },
        (Some(expr), _) => {
            let exprs = match strip_nested(expr) {
                Expr::Tuple(exprs) => exprs.as_slice(),
                expr => std::slice::from_ref(expr),
            };
            partition_fields(exprs)?
        },
        (None, HiveDistributionStyle::PARTITIONED { columns }) => columns
            .iter()
            .map(|col| {
                // Hive's `PARTITIONED BY (p INT)` adds a column.
                polars_ensure!(
                    col.data_type == SQLDataType::Unspecified && col.options.is_empty(),
                    SQLInterface: "`PARTITIONED BY` takes column names only; found `{}`; types and constraints belong in the column list",
                    col
                );
                let field = CatalogPartitionField {
                    path: vec![col.name.value.clone()],
                    transform: "identity".to_string(),
                };
                Ok((field, col.name.value.clone()))
            })
            .collect::<PolarsResult<_>>()?,
        (None, _) => Vec::new(),
    };
    ensure_unique_fields(&fields)?;
    // A new spec takes one time transform per column, as Iceberg's spec builders do.
    let is_time = |f: &CatalogPartitionField| {
        matches!(f.transform.as_str(), "year" | "month" | "day" | "hour")
    };
    for (i, (field, sql)) in fields.iter().enumerate() {
        for (earlier, earlier_sql) in &fields[..i] {
            polars_ensure!(
                earlier.path != field.path || !is_time(earlier) || !is_time(field),
                SQLInterface: "partition fields `{}` and `{}` both partition column '{}' by time; use one of them",
                earlier_sql, sql, field.path.join(".")
            );
        }
    }
    Ok(fields.into_iter().map(|(field, _)| field).collect())
}

/// The partition fields of `SET PARTITIONED BY (...)`. Which time transforms may share a column
/// depends on the table's current spec, so that is checked with the table.
pub(crate) fn set_partitioning(exprs: &[Expr]) -> PolarsResult<Vec<CatalogPartitionField>> {
    let fields = partition_fields(exprs)?;
    ensure_unique_fields(&fields)?;
    Ok(fields.into_iter().map(|(field, _)| field).collect())
}

/// The partition fields of `exprs`, each with its SQL, for messages.
fn partition_fields(exprs: &[Expr]) -> PolarsResult<Vec<(CatalogPartitionField, String)>> {
    exprs
        .iter()
        .map(|expr| {
            let (path, transform) = layout_field(expr, "partition")?;
            Ok((CatalogPartitionField { path, transform }, expr.to_string()))
        })
        .collect()
}

fn ensure_unique_fields(fields: &[(CatalogPartitionField, String)]) -> PolarsResult<()> {
    for (i, (field, sql)) in fields.iter().enumerate() {
        polars_ensure!(
            fields[..i].iter().all(|(earlier, _)| earlier != field),
            SQLInterface: "duplicate partition field `{}`", sql
        );
    }
    Ok(())
}

/// The sort fields of `SET SORTED BY (...)`. A field without `NULLS FIRST | LAST` takes the null
/// order of `ORDER BY`. A repeated field is kept, as `ORDER BY` keeps it.
pub(crate) fn set_sort_order(items: &[OrderByExpr]) -> PolarsResult<Vec<CatalogSortField>> {
    items
        .iter()
        .map(|item| {
            polars_ensure!(
                item.with_fill.is_none()
                    && !matches!(item.options.sort, Some(OrderBySort::Using(_))),
                SQLInterface: "unsupported sort field `{}`; expected a source with ASC or DESC and NULLS FIRST or LAST",
                item
            );
            let (path, transform) = layout_field(&item.expr, "sort")?;
            let options = order_by_sort_options(&item.options);
            Ok(CatalogSortField {
                path,
                transform,
                descending: options.descending,
                nulls_first: !options.nulls_last,
            })
        })
        .collect()
}

/// The path of a layout source: a column or a struct field (`s.f` or `(s).f`). Checked against
/// the schema later: a struct field, never a table-qualified column.
fn layout_source(expr: &Expr) -> Option<Vec<String>> {
    match strip_nested(expr) {
        Expr::Identifier(ident) => Some(vec![ident.value.clone()]),
        Expr::CompoundIdentifier(idents) => Some(idents.iter().map(|i| i.value.clone()).collect()),
        Expr::CompoundFieldAccess { root, access_chain } => {
            let mut path = layout_source(root)?;
            for access in access_chain {
                let AccessExpr::Dot(Expr::Identifier(field)) = access else {
                    return None;
                };
                path.push(field.value.clone());
            }
            Some(path)
        },
        _ => None,
    }
}

/// The source path and transform of a partition or sort field (`kind`): a source,
/// `year|month|day|hour(source)` (with Iceberg's aliases), or `bucket|truncate(N, source)`. A
/// source is a column or a struct field (`s.f`).
fn layout_field(expr: &Expr, kind: &str) -> PolarsResult<(Vec<String>, String)> {
    let unsupported = || {
        polars_err!(
            SQLInterface: "unsupported {} field `{}`; expected a column or struct field (`s.f`), or year, month, day, hour, bucket(N, ...) or truncate(W, ...) of one",
            kind, expr
        )
    };
    if let Some(path) = layout_source(expr) {
        return Ok((path, "identity".to_string()));
    }
    let Expr::Function(Function {
        name,
        uses_odbc_syntax: false,
        parameters: FunctionArguments::None,
        args: FunctionArguments::List(list),
        filter: None,
        null_treatment: None,
        over: None,
        within_group,
    }) = strip_nested(expr)
    else {
        return Err(unsupported());
    };
    let fname = match name_parts(name).as_deref() {
        Some([fname])
            if within_group.is_empty()
                && list.duplicate_treatment.is_none()
                && list.clauses.is_empty() =>
        {
            fname.to_ascii_lowercase()
        },
        _ => return Err(unsupported()),
    };
    let args = list
        .args
        .iter()
        .map(|arg| match arg {
            FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => Some(expr),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(unsupported)?;
    let positive_int = |expr: &Expr| match strip_nested(expr) {
        Expr::Value(ValueWithSpan {
            value: Value::Number(n, false),
            ..
        }) => n.parse::<i32>().ok().filter(|n| *n > 0),
        _ => None,
    };
    let (transform, source) = match (fname.as_str(), args.as_slice()) {
        ("year" | "years", [source]) => ("year".to_string(), source),
        ("month" | "months", [source]) => ("month".to_string(), source),
        ("day" | "days", [source]) => ("day".to_string(), source),
        ("hour" | "hours", [source]) => ("hour".to_string(), source),
        ("bucket" | "truncate", [n, source]) => {
            let Some(n) = positive_int(n) else {
                if layout_source(n).is_some() && positive_int(source).is_some() {
                    polars_bail!(SQLInterface: "`{}` takes the number first, as in `{}({}, {})`", expr, fname, source, n)
                }
                polars_bail!(SQLInterface: "the first argument of `{}` must be an integer from 1 to {}", expr, i32::MAX)
            };
            (format!("{fname}[{n}]"), source)
        },
        _ => return Err(unsupported()),
    };
    let path = layout_source(source).ok_or_else(unsupported)?;
    Ok((path, transform))
}

/// The properties of a catalog namespace, from `WITH (...)`.
pub(crate) fn create_schema_options(options: &[SqlOption]) -> PolarsResult<Vec<(String, String)>> {
    let mut properties: Vec<(String, String)> = Vec::new();
    for option in options {
        let (key, value) = option_key_value(option, "schema", &["location"])?;
        polars_ensure!(
            key != "location" || is_absolute_location(&value),
            SQLInterface: "location must be an absolute path or a URI; found '{}'", value
        );
        polars_ensure!(
            properties.iter().all(|(k, _)| k != key),
            SQLInterface: "duplicate schema option '{}'", key
        );
        properties.push((key.to_string(), value));
    }
    Ok(properties)
}

/// The key and value of a `'key' = value` option of a `kind` ("table", "schema"), with keys that
/// differ from a `known` one only in case rejected.
fn option_key_value<'a>(
    option: &'a SqlOption,
    kind: &str,
    known: &[&str],
) -> PolarsResult<(&'a str, String)> {
    let SqlOption::KeyValue { key, value } = option else {
        polars_bail!(SQLInterface: "{} options must be `'key' = value` pairs; found `{}`", kind, option)
    };
    let key = key.value.as_str();
    polars_ensure!(!key.is_empty(), SQLInterface: "{} option names must not be empty", kind);
    for known in known {
        polars_ensure!(
            key == *known || !key.eq_ignore_ascii_case(known),
            SQLInterface: "'{}' is not a {} option; did you mean '{}'?", key, kind, known
        );
    }
    let Some(value) = option_value(value) else {
        polars_bail!(
            SQLInterface: "{} option values must be string, number or boolean literals; found `{}` for '{}'",
            kind, value, key
        )
    };
    Ok((key, value))
}

/// A table option value as a property string, if it is a string, number or boolean literal.
fn option_value(value: &Expr) -> Option<String> {
    match strip_nested(value) {
        Expr::Value(v) => match &v.value {
            Value::SingleQuotedString(s) => Some(s.clone()),
            Value::Number(n, _) => Some(n.clone()),
            Value::Boolean(b) => Some(b.to_string()),
            _ => None,
        },
        Expr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => match strip_nested(expr) {
            Expr::Value(ValueWithSpan {
                value: Value::Number(n, _),
                ..
            }) => Some(format!("-{n}")),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a location is an absolute path (POSIX or Windows) or has a URI scheme.
fn is_absolute_location(location: &str) -> bool {
    let bytes = location.as_bytes();
    let windows_path = bytes.len() > 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\');
    let has_scheme = location.split_once("://").is_some_and(|(scheme, _)| {
        scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    });
    location.starts_with('/') || windows_path || has_scheme
}

/// A table name for messages, with parts containing dots quoted.
pub(crate) fn display_name(parts: &[String]) -> String {
    let (parts, version) = split_version(parts);
    let parts: Vec<String> = parts
        .iter()
        .map(|part| match part.contains('.') {
            true => format!("\"{part}\""),
            false => part.clone(),
        })
        .collect();
    match version {
        Some(version) => format!("{} {}", parts.join("."), version),
        None => parts.join("."),
    }
}

/// The first part of a `DELETE` condition that a catalog filter can't express, described for a
/// message. Only a hint: converting the planned predicate decides.
pub(crate) fn hint_unsupported_part(expr: &Expr) -> Option<String> {
    use BinaryOperator as Op;
    if !expr_references_any_column(expr) {
        return None;
    }
    match expr {
        Expr::Nested(e)
        | Expr::UnaryOp {
            op: UnaryOperator::Not,
            expr: e,
        } => hint_unsupported_part(e),
        Expr::BinaryOp {
            left,
            op: Op::And | Op::Or,
            right,
        } => hint_unsupported_part(left).or_else(|| hint_unsupported_part(right)),
        Expr::BinaryOp {
            left,
            op: Op::Eq | Op::NotEq | Op::Lt | Op::LtEq | Op::Gt | Op::GtEq,
            right,
        } => match expr_references_any_column(left) && expr_references_any_column(right) {
            true => Some(format!("comparison of two columns `{expr}`")),
            false => unsupported_operand(left)
                .or_else(|| unsupported_operand(right))
                .or_else(|| {
                    unsupported_string(left, false).or_else(|| unsupported_string(right, false))
                }),
        },
        Expr::IsDistinctFrom(left, right) | Expr::IsNotDistinctFrom(left, right) => {
            match expr_references_any_column(left) && expr_references_any_column(right) {
                true => Some(format!("comparison of two columns `{expr}`")),
                false => unsupported_operand(left)
                    .or_else(|| unsupported_operand(right))
                    .or_else(|| {
                        unsupported_string(left, false).or_else(|| unsupported_string(right, false))
                    }),
            }
        },
        Expr::IsNull(e)
        | Expr::IsNotNull(e)
        | Expr::IsTrue(e)
        | Expr::IsNotTrue(e)
        | Expr::IsFalse(e)
        | Expr::IsNotFalse(e) => unsupported_operand(e),
        Expr::InList { expr: e, list, .. } => unsupported_operand(e).or_else(|| {
            match list.iter().any(|item| {
                matches!(
                    item,
                    Expr::Value(ValueWithSpan {
                        value: Value::Null,
                        ..
                    })
                )
            }) {
                true => Some("NULL in the IN list".to_string()),
                false => list
                    .iter()
                    .find_map(|item| column_in_bound(item, expr))
                    .or_else(|| list.iter().find_map(|item| unsupported_string(item, false))),
            }
        }),
        Expr::Between {
            expr: e, low, high, ..
        } => unsupported_operand(e)
            .or_else(|| column_in_bound(low, expr))
            .or_else(|| column_in_bound(high, expr))
            .or_else(|| unsupported_string(low, false))
            .or_else(|| unsupported_string(high, false)),
        Expr::Like {
            any,
            expr: e,
            pattern,
            escape_char,
            ..
        } => unsupported_operand(e).or_else(|| {
            let prefix = !any
                && escape_char.is_none()
                && matches!(pattern.as_ref(), Expr::Value(ValueWithSpan {
                    value: Value::SingleQuotedString(p), ..
                }) if is_prefix_pattern(p));
            match prefix {
                true => unsupported_string(pattern, true),
                false => Some(format!("LIKE pattern {pattern} (only 'prefix%')")),
            }
        }),
        Expr::ILike { .. } => Some("ILIKE".to_string()),
        Expr::Identifier(_) | Expr::CompoundIdentifier(_) => None,
        _ => Some(describe_operand(expr)),
    }
}

fn unsupported_operand(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Identifier(_) | Expr::CompoundIdentifier(_) => None,
        Expr::Nested(e) => unsupported_operand(e),
        _ if !expr_references_any_column(expr) => None,
        _ => Some(describe_operand(expr)),
    }
}

/// With `like`, a trailing '%' is the pattern's wildcard, not part of the constant.
fn unsupported_string(expr: &Expr, like: bool) -> Option<String> {
    let Expr::Value(ValueWithSpan {
        value: Value::SingleQuotedString(s),
        ..
    }) = expr
    else {
        return None;
    };
    let text = match like {
        true => s.strip_suffix('%').unwrap_or(s),
        false => s,
    };
    // as `sanitize` in polars-plan's pyarrow predicates
    let supported = |c: char| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_');
    (!text.chars().all(supported)).then(|| {
        format!("string constant {expr} (only letters, digits, space, '-' and '_' for now)")
    })
}

fn column_in_bound(bound: &Expr, expr: &Expr) -> Option<String> {
    expr_references_any_column(bound).then(|| format!("comparison of two columns `{expr}`"))
}

fn describe_operand(expr: &Expr) -> String {
    use BinaryOperator as Op;
    match expr {
        Expr::Function(_) => format!("function `{expr}`"),
        Expr::Cast { .. } => format!("cast `{expr}`"),
        Expr::BinaryOp {
            op: Op::Plus | Op::Minus | Op::Multiply | Op::Divide | Op::Modulo,
            ..
        }
        | Expr::UnaryOp {
            op: UnaryOperator::Minus | UnaryOperator::Plus,
            ..
        } => format!("arithmetic `{expr}`"),
        _ => format!("expression `{expr}`"),
    }
}

fn is_prefix_pattern(pattern: &str) -> bool {
    match pattern.strip_suffix('%') {
        Some(prefix) => !prefix.is_empty() && !prefix.contains(['%', '_']),
        None => !pattern.contains(['%', '_']),
    }
}
