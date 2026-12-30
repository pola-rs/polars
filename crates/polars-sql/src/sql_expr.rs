//! Expressions that are supported by the Polars SQL interface.
//!
//! This is useful for syntax highlighting
//!
//! This module defines:
//! - all Polars SQL keywords [`all_keywords`]
//! - all Polars SQL functions [`all_functions`]

use std::borrow::Cow;
use std::fmt::Display;
use std::ops::{ControlFlow, Div};
use std::slice;

use polars_compute::cast::temporal::{
    MICROSECONDS_IN_DAY, MILLISECONDS_IN_DAY, NANOSECONDS_IN_DAY,
};
use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::*;
use polars_core::utils::{try_get_supertype, values_dtypes_to_supertype};
use polars_defs::time::duration::Duration;
use polars_error::SqlLocationKind;
use polars_io::cloud::DefaultCredentialProvider;
use polars_lazy::prelude::*;
use polars_plan::constants::get_literal_name;
use polars_plan::dsl::functions::{DurationArgs, duration};
use polars_plan::dsl::string::StringNameSpace;
use polars_plan::plans::{
    DynLiteralValue, YEAR_FIRST_DATE, YEAR_FIRST_DATETIME, align_operand_time_zones,
    align_time_zones, cast_reads, cast_time_zone, common_temporal_dtype, holds_timestamp,
    is_iso_date, is_iso_datetime, is_iso_time, iso_temporal_string, parse_temporal_strings,
    with_time_zones_of,
};
use polars_plan::prelude::{has_expr, typed_lit};
use polars_plan::utils::expr_output_name;
use polars_utils::time::NS_DAY;
use recursive::recursive;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use sqlparser::ast::{
    AccessExpr, BinaryOperator as SQLBinaryOperator, CastFormat, CastKind, DataType as SQLDataType,
    DateTimeField, DictionaryField, Expr as SQLExpr, Function as SQLFunction, FunctionArg,
    FunctionArgExpr, FunctionArgumentList, FunctionArguments, Ident, Interval, MapEntry,
    OrderByOptions, OrderBySort, Query as Subquery, SelectItem, Spanned, Statement, Subscript,
    TimezoneInfo, TrimWhereField, TypedString, UnaryOperator as SQLUnaryOperator,
    Value as SQLValue, ValueWithSpan,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::keywords::{self, Keyword};
use sqlparser::parser::{Parser, ParserError, ParserOptions};
use sqlparser::tokenizer::{Token, TokenWithSpan, Tokenizer, Whitespace};

use crate::binder::{is_bound_relation, read_outer_name};
use crate::context::join_idents;
use crate::copy::with_copy_options;
use crate::dyn_visit::visit_expressions;
use crate::functions::{PolarsSQLFunctions, SQLFunctionVisitor, split_aggregate_order_by};
use crate::group_context::{has_marked_aggregate, mark_aggregate};
use crate::lambda::{
    check_lambda_body_expr, element_depth, lambda_element, resolve_lambda_params,
    rewrite_lambda_tokens,
};
use crate::literal_folding::{
    decimal_lit, fold_scalar, parse_exact_literal, try_fold_decimal_arithmetic,
};
use crate::location::{at_statement, complete_location, locate};
use crate::positional_join::{attach_positional_aliases, extract_positional_joins};
use crate::sql_visitors::expr_references_any_column;
use crate::subquery::{is_correlated_subquery, strip_nested};
use crate::time_travel::{TableVersions, extract_table_versions};
use crate::time_zones::{align_operands, align_values, deferred_case};
use crate::types::{bitstring_to_bytes_literal, map_sql_dtype_to_polars, sql_type_name};
use crate::{SQLContext, col, struct_field, unique_column_name};

#[inline]
#[cold]
#[must_use]
/// Convert a Display-able error to PolarsError::SQLInterface
pub fn to_sql_interface_err(err: impl Display) -> PolarsError {
    PolarsError::SQLInterface(err.to_string().into())
}

/// The time travel clauses taken out of a query before it is parsed, which sqlparser does not
/// parse.
#[must_use]
pub(crate) struct TakenClauses {
    versions: TableVersions,
    /// Whether the query has lambdas (see [`rewrite_lambda_tokens`]).
    pub(crate) has_lambdas: bool,
}

impl TakenClauses {
    /// The statements `parsed` from `sql`, with the taken clauses attached. A `POSITIONAL JOIN`
    /// parses as a `JOIN` after an alias `positional` (see [`attach_positional_aliases`]). Where
    /// it doesn't, as after another alias, the statements are parsed again with the word
    /// `POSITIONAL` taken out (see [`extract_positional_joins`]), and so are CTE hints (see
    /// [`drop_materialized_hints`]).
    pub(crate) fn attach(
        self,
        sql: &str,
        parsed: Result<Vec<Statement>, ParserError>,
    ) -> PolarsResult<Vec<Statement>> {
        let parser_err =
            |err: ParserError| to_sql_interface_err(with_copy_options(err.to_string()));
        let parsed = parsed.map_err(|err| {
            let too_deep = tokenize(sql).is_ok_and(|(tokens, _)| {
                hit_recursion_limit(&err, tokens, |parser| {
                    parser.parse_statements()?;
                    parser.expect_token(&Token::EOF)
                })
            });
            if too_deep {
                ParserError::RecursionLimitExceeded
            } else {
                err
            }
        });
        self.attach_to(sql, parsed.map_err(parser_err), |parser| {
            parser.parse_statements().map_err(parser_err)
        })
    }

    /// As `attach`, for the nodes that `parse` parses.
    pub(crate) fn attach_to<T: sqlparser::ast::VisitMut>(
        self,
        sql: &str,
        parsed: PolarsResult<Vec<T>>,
        parse: impl Fn(&mut Parser<'static>) -> PolarsResult<Vec<T>>,
    ) -> PolarsResult<Vec<T>> {
        let has_lambdas = self.has_lambdas;
        let (mut nodes, versions) = match parsed {
            Ok(mut nodes) => {
                attach_positional_aliases(&mut nodes)?;
                (nodes, self.versions)
            },
            Err(err) => {
                let (mut tokens, taken) = tokenize(sql)?;
                let versions = taken.versions;
                let positional_joins = extract_positional_joins(&mut tokens);
                let mut nodes = None;
                if !positional_joins.is_empty() {
                    nodes = parse(&mut parser_of(tokens.clone())).ok();
                }
                if nodes.is_none() && drop_materialized_hints(&mut tokens) {
                    nodes = parse(&mut parser_of(tokens)).ok();
                }
                let Some(mut nodes) = nodes else {
                    return Err(err);
                };
                positional_joins.attach(&mut nodes)?;
                (nodes, versions)
            },
        };
        versions.attach(&mut nodes)?;
        if has_lambdas {
            resolve_lambda_params(&mut nodes);
        }
        Ok(nodes)
    }

    pub(crate) fn refuse(self) -> PolarsResult<()> {
        self.versions.refuse()
    }
}

fn is_keyword(token: &Token, keywords: &[Keyword]) -> bool {
    matches!(token, Token::Word(word) if keywords.contains(&word.keyword))
}

/// Takes out the `[NOT] MATERIALIZED` of `WITH x AS [NOT] MATERIALIZED (...)`, a hint that the
/// parser only reads as Postgres. Returns whether there was one. As `materialized` can also be a
/// name, this is only done for a query that does not parse otherwise, in a CTE definition.
fn drop_materialized_hints(tokens: &mut [TokenWithSpan]) -> bool {
    let words: Vec<usize> = (0..tokens.len())
        .filter(|&i| !matches!(tokens[i].token, Token::Whitespace(_)))
        .collect();
    let token = |w: usize| &tokens[words[w]].token;
    // Whether the `AS` at word `w` follows `<name> [(<columns>)]` after `WITH`, `RECURSIVE` or the
    // comma after another CTE.
    let in_cte_definition = |w: usize| {
        let mut name = w.checked_sub(1)?;
        if *token(name) == Token::RParen {
            let mut depth = 0;
            loop {
                match token(name) {
                    Token::RParen => depth += 1,
                    Token::LParen => depth -= 1,
                    _ => {},
                }
                if depth == 0 {
                    break;
                }
                name = name.checked_sub(1)?;
            }
            name = name.checked_sub(1)?;
        }
        let before = name.checked_sub(1)?;
        let after_cte = || before > 0 && *token(before - 1) == Token::RParen;
        Some(
            matches!(token(name), Token::Word(_))
                && ((*token(before) == Token::Comma && after_cte())
                    || is_keyword(token(before), &[Keyword::WITH, Keyword::RECURSIVE])),
        )
    };
    // Whether a query starts at word `w`.
    let starts_query = |w: usize| {
        words.get(w).is_some_and(|_| {
            *token(w) == Token::LParen
                || is_keyword(
                    token(w),
                    &[
                        Keyword::SELECT,
                        Keyword::WITH,
                        Keyword::VALUES,
                        Keyword::FROM,
                    ],
                )
        })
    };
    let mut hints = vec![];
    for w in 0..words.len() {
        if !is_keyword(token(w), &[Keyword::MATERIALIZED])
            || words
                .get(w + 1)
                .is_none_or(|_| *token(w + 1) != Token::LParen)
            || !starts_query(w + 2)
        {
            continue;
        }
        let not = w > 0 && is_keyword(token(w - 1), &[Keyword::NOT]);
        let Some(as_at) = w.checked_sub(1 + not as usize) else {
            continue;
        };
        if is_keyword(token(as_at), &[Keyword::AS]) && in_cte_definition(as_at) == Some(true) {
            hints.extend(not.then(|| words[w - 1]));
            hints.push(words[w]);
        }
    }
    for &i in &hints {
        tokens[i].token = Token::Whitespace(Whitespace::Space);
    }
    !hints.is_empty()
}

/// How deeply the parser may recurse: a nested expression takes about one level, a nested query
/// two.
pub(crate) const RECURSION_LIMIT: usize = 128;

/// Whether `err` from parsing `tokens` with `parse` comes from the recursion limit. sqlparser can
/// report hitting the limit inside a `CASE` or `NOT` as a syntax error at the outermost one, so a
/// syntax error counts too when a higher limit parses `tokens`. `parse` must fail unless it reads
/// all of `tokens`.
pub(crate) fn hit_recursion_limit<T>(
    err: &ParserError,
    tokens: Vec<TokenWithSpan>,
    parse: impl FnOnce(&mut Parser<'static>) -> Result<T, ParserError>,
) -> bool {
    match err {
        ParserError::RecursionLimitExceeded => true,
        ParserError::TokenizerError(_) => false,
        ParserError::ParserError(_) => matches!(
            parse(&mut parser_of(tokens).with_recursion_limit(4 * RECURSION_LIMIT)),
            Ok(_) | Err(ParserError::RecursionLimitExceeded)
        ),
    }
}

/// A parser of `sql`. `TOP` is only a keyword in `SELECT TOP n`, so that it can also name a
/// relation or a column. Time travel clauses (see [`TableVersions`]) are taken out first: the
/// caller attaches them to its statements or refuses them.
pub(crate) fn sql_parser(sql: &str) -> PolarsResult<(Parser<'static>, TakenClauses)> {
    let (tokens, taken) = tokenize(sql)?;
    Ok((parser_of(tokens), taken))
}

pub(crate) fn tokenize(sql: &str) -> PolarsResult<(Vec<TokenWithSpan>, TakenClauses)> {
    let mut tokens = Tokenizer::new(&GenericDialect, sql)
        .with_unescape(ParserOptions::default().unescape)
        .tokenize_with_location()
        .map_err(to_sql_interface_err)?;
    normalize_tokens(&mut tokens);
    let has_lambdas = rewrite_lambda_tokens(&mut tokens);
    let versions = extract_table_versions(&mut tokens)?;
    Ok((
        tokens,
        TakenClauses {
            versions,
            has_lambdas,
        },
    ))
}

pub(crate) fn parser_of(tokens: Vec<TokenWithSpan>) -> Parser<'static> {
    let options = ParserOptions {
        trailing_commas: true,
        ..Default::default()
    };
    Parser::new(&GenericDialect)
        .with_options(options)
        .with_recursion_limit(RECURSION_LIMIT)
        .with_tokens_with_locations(tokens)
}

/// Reads an escape string (`E'..'`) as a plain string, as the tokenizer resolved its escapes,
/// and `TOP` as a keyword only where it starts `SELECT TOP n`.
fn normalize_tokens(tokens: &mut [TokenWithSpan]) {
    let mut previous: Option<usize> = None;
    for i in 0..tokens.len() {
        match &mut tokens[i].token {
            Token::Whitespace(_) => continue,
            Token::EscapedStringLiteral(s) => {
                tokens[i].token = Token::SingleQuotedString(std::mem::take(s));
            },
            _ => {},
        }
        if is_keyword(&tokens[i].token, &[Keyword::TOP]) {
            let next = tokens[i + 1..]
                .iter()
                .find(|t| !matches!(t.token, Token::Whitespace(_)))
                .map(|t| &t.token);
            let starts_top = previous.is_some_and(|p| {
                is_keyword(
                    &tokens[p].token,
                    &[Keyword::SELECT, Keyword::DISTINCT, Keyword::ALL],
                )
            }) && matches!(next, Some(Token::Number(..) | Token::LParen));
            if !starts_top && let Token::Word(word) = &mut tokens[i].token {
                word.keyword = Keyword::NoKeyword;
            }
        }
        previous = Some(i);
    }
}

/// Sort options for a single `ORDER BY` key.
///
/// If not given, 'NULLS FIRST' is the default for DESC and 'NULLS LAST' otherwise;
/// see <https://www.postgresql.org/docs/current/queries-order.html>.
pub(crate) fn order_by_sort_options(options: &OrderByOptions) -> SortOptions {
    let descending = matches!(options.sort, Some(OrderBySort::Desc));
    SortOptions::default()
        .with_order_descending(descending)
        .with_nulls_last(!options.nulls_first.unwrap_or(descending))
}

/// Represents a boolean-typed NULL literal (aka: SQL "UNKNOWN" truth value).
pub(crate) fn sql_unknown() -> Expr {
    lit(NULL).cast(DataType::Boolean)
}

// A correlated subquery here would be evaluated against its own scope, where an
// outer column resolves to a like-named table.
fn quantified_subquery_unsupported(
    ctx: &SQLContext,
    compare_op: &SQLBinaryOperator,
    right: &SQLExpr,
) -> PolarsResult<()> {
    if let SQLExpr::Subquery(query) = right {
        polars_ensure!(
            !is_correlated_subquery(query, ctx.catalog_spellings()),
            SQLInterface: "ANY/ALL with `{}` and a correlated subquery is not currently supported",
            compare_op
        );
    }
    Ok(())
}

// SQL `IN` under three-valued logic: false against an empty candidate set,
// otherwise membership, which is already unknown for a null needle, widened to
// unknown when a miss could be hiding behind a null in the set. `value_set` is
// the set before the casts of `SqlFunction::IsIn`, which never add nulls.
pub(crate) fn sql_in_membership(membership: Expr, value_set: Expr, set_is_empty: Expr) -> Expr {
    let set_has_null = value_set.list().contains(lit(NULL), true);
    when(set_is_empty)
        .then(lit(false))
        .otherwise(membership.or(set_has_null.and(sql_unknown())))
}

/// `needle` in the list `set`, compared as SQL compares them (see [`SqlFunction::IsIn`]).
pub(crate) fn sql_is_in(needle: Expr, set: Expr) -> Expr {
    needle.map_binary(
        FunctionExpr::Sql(SqlFunction::IsIn { nulls_equal: false }),
        set,
    )
}

/// `reduce_expr`, which must give one row, over the column of the subquery `lf`.
pub(crate) fn reduced_subquery(lf: LazyFrame, reduce_expr: Expr) -> Expr {
    let new_name = unique_column_name();
    Expr::SubPlan(
        SpecialEq::new(Arc::new(lf.logical_plan)),
        vec![(new_name.clone(), reduce_expr.alias(new_name))],
    )
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Clone, Copy, PartialEq, Debug, Eq, Hash)]
/// Categorises the type of (allowed) subquery constraint
pub enum SubqueryRestriction {
    /// Subquery must return a single column, used as a list of candidate
    /// values (eg: the RHS of `[NOT] IN`).
    SingleColumn,
    /// Subquery must return a single column, reduced to a scalar value
    /// (eg: a comparison/arithmetic operand, or a SELECT-list/HAVING expr).
    SingleValue,
    // SingleRow,
    // Any
}

/// Recursively walks a SQL Expr to create a polars Expr
pub(crate) struct SQLExprVisitor<'a> {
    ctx: &'a mut SQLContext,
    active_schema: Option<&'a Schema>,
}

fn is_number(dtype: &DataType) -> bool {
    dtype.is_primitive_numeric() || dtype.is_decimal()
}

/// Cast a literal series to the target dtype; uses dedicated ops for
/// `string → date/time/datetime` and a `strict` cast or not for everything else.
fn cast_literal_series(s: &Series, dtype: &DataType, strict: bool) -> PolarsResult<Series> {
    match dtype {
        DataType::Date | DataType::Time | DataType::Datetime(_, _)
            if s.dtype() == &DataType::String =>
        {
            parse_temporal_strings(s.str()?, dtype)
        },
        _ => {
            let s = polars_ops::series::round_for_cast(s, dtype, strict)?;
            if strict {
                s.strict_cast(dtype)
            } else {
                s.cast(dtype)
            }
        },
    }
}

/// The literal `value` cast to `dtype`, as a series of one row.
fn cast_literal(value: AnyValue, dtype: &DataType, strict: bool) -> PolarsResult<Series> {
    let s = series_from_literals(PlSmallStr::EMPTY, &[value])?;
    ensure_nested_cast_source("CAST", dtype, s.dtype())?;
    match cast_literal_series(&s, dtype, strict) {
        // Strings that don't parse as a date or time raise.
        Err(_) if !strict && s.dtype().is_string() && dtype.is_temporal() => {
            Ok(Series::full_null(PlSmallStr::EMPTY, 1, dtype))
        },
        out => out,
    }
}

fn is_try_cast(kind: &CastKind) -> bool {
    matches!(kind, CastKind::TryCast | CastKind::SafeCast)
}

/// `expr`, rounded as the input of a SQL cast to `dtype`, see [`SqlFunction::RoundForCast`].
pub(crate) fn round_for_cast(expr: Expr, dtype: &DataType, strict: bool) -> Expr {
    if let Some(lv) = folded_literal(&expr) {
        // A value that doesn't fit is left for the cast, which raises.
        return Expr::Literal(round_literal_for_cast(&lv, dtype, strict).unwrap_or(lv));
    }
    if dtype.satisfies_recursive(|dt| dt.is_integer() || dt.is_decimal()) {
        expr.map_unary(FunctionExpr::Sql(SqlFunction::RoundForCast {
            dtype: dtype.clone(),
            strict,
        }))
    } else {
        expr
    }
}

/// The value of a literal, or of casts of one to number types that succeed.
fn folded_literal(expr: &Expr) -> Option<LiteralValue> {
    match expr {
        Expr::Literal(lv) => Some(lv.clone()),
        Expr::Cast {
            expr,
            dtype: DataTypeExpr::Literal(dtype),
            options,
        } if is_number(dtype) => {
            let lv = folded_literal(expr)?;
            let from = lv.get_datatype().materialize_unknown(true).ok()?;
            let scalar = Scalar::new(from, lv.to_any_value()?.into_static());
            Some(scalar.cast_with_options(dtype, *options).ok()?.into())
        },
        _ => None,
    }
}

/// `lv` rounded for a cast to `dtype`, so that planning still folds the cast.
fn round_literal_for_cast(
    lv: &LiteralValue,
    dtype: &DataType,
    strict: bool,
) -> Option<LiteralValue> {
    let from = lv.get_datatype().materialize_unknown(true).ok()?;
    if from.round_for_cast_dtype(dtype).is_none() {
        return Some(lv.clone());
    }
    if let LiteralValue::Series(s) = lv {
        let rounded = polars_ops::series::round_for_cast(s, dtype, strict).ok()?;
        return Some(LiteralValue::Series(SpecialEq::new(rounded)));
    }
    let s = Scalar::new(from, lv.to_any_value()?.into_static()).into_series(PlSmallStr::EMPTY);
    let rounded = polars_ops::series::round_for_cast(&s, dtype, strict).ok()?;
    let value = rounded.get(0).ok()?.into_static();
    Some(LiteralValue::Scalar(Scalar::new(
        rounded.dtype().clone(),
        value,
    )))
}

/// `expr` without the [`round_for_cast`] around it.
pub(crate) fn strip_round_for_cast(expr: &Expr) -> &Expr {
    match expr {
        Expr::Function {
            input,
            function: FunctionExpr::Sql(SqlFunction::RoundForCast { .. }),
        } => &input[0],
        _ => expr,
    }
}

/// Parse a string expression into `Date`/`Time`/`Datetime`; `None` for other dtypes.
fn parse_string_as_temporal(expr: Expr, dtype: &DataType, strict: bool) -> Option<Expr> {
    let options = StrptimeOptions {
        strict,
        ..Default::default()
    };
    Some(match dtype {
        DataType::Date => {
            read_year_first(expr, true, strict, |e, options| e.str().to_date(options))
        },
        DataType::Time => expr.str().to_time(options),
        DataType::Datetime(tu, tz) => read_year_first(expr, false, strict, |e, options| {
            let Some(tz) = tz else {
                return parse_naive_timestamp(e, Some(*tu), options);
            };
            let parse = |e: Expr| {
                e.str()
                    .to_datetime(Some(*tu), Some(tz.clone()), options.clone(), lit("latest"))
            };
            if options.format.is_some() {
                return parse(e);
            }
            // The format is inferred once per column, but only some values may have an offset.
            let has_offset = e.clone().str().ends_with(lit(UTC_OFFSET));
            let only = |cond: Expr| when(cond).then(e.clone()).otherwise(lit(NULL));
            when(has_offset.clone())
                .then(parse(only(has_offset.clone())))
                .otherwise(parse(only(has_offset.not())))
        }),
        _ => return None,
    })
}

/// The offset at the end of the text of a UTC timestamp.
const UTC_OFFSET: &str = "+00:00";

/// Parses text as a timestamp without a time zone, which ignores the offset of UTC.
pub(crate) fn parse_naive_timestamp(
    expr: Expr,
    time_unit: Option<TimeUnit>,
    options: StrptimeOptions,
) -> Expr {
    expr.str().strip_suffix(lit(UTC_OFFSET)).str().to_datetime(
        time_unit,
        None,
        options,
        lit("latest"),
    )
}

/// Parse `expr` where it is a year-first date (plus a time unless `date_only`).
/// Other values become null, or raise when `strict`.
pub(crate) fn read_year_first(
    expr: Expr,
    date_only: bool,
    strict: bool,
    parse: impl Fn(Expr, StrptimeOptions) -> Expr,
) -> Expr {
    let pattern = if date_only {
        YEAR_FIRST_DATE
    } else {
        YEAR_FIRST_DATETIME
    };
    let read = expr.clone().str().contains(lit(pattern), true);
    let only = |cond: Expr| {
        when(cond)
            .then(expr.clone())
            .otherwise(lit(NULL).cast(DataType::String))
    };
    let options = StrptimeOptions {
        strict,
        ..Default::default()
    };
    let parsed = parse(only(read.clone()), options);
    if !strict {
        return parsed;
    }
    // format `%%` never matches, so the strict parse raises
    let fail = StrptimeOptions {
        format: Some("%%".into()),
        strict: true,
        ..Default::default()
    };
    // not `coalesce`: it would merge the columns of a wildcard
    when(read.clone())
        .then(parsed)
        .otherwise(parse(only(read.not()), fail))
}

/// `value` parsed as a literal of `dtype`, or `None` if it does not parse.
fn parse_string_literal(value: &str, dtype: &DataType) -> Option<Expr> {
    let s = cast_literal_series(&Series::new(PlSmallStr::EMPTY, [value]), dtype, true).ok()?;
    let value = s.get(0).ok()?.into_static();
    (!value.is_null()).then(|| lit(Scalar::new(dtype.clone(), value)))
}

/// A typed literal such as `DATE '2024-01-01'` or `SMALLINT '5'` as a value of `dtype`.
fn typed_literal(value: &str, dtype: &DataType, sql_type: &SQLDataType) -> PolarsResult<Expr> {
    parse_string_literal(value, dtype)
        .ok_or_else(|| polars_err!(SQLSyntax: "invalid {} literal '{}'", sql_type, value))
}

/// `date <op> timestamp` as `date <op'> day`, with `day` the timestamp's date:
/// a Date is midnight, so a time after midnight moves `>=` and `<` past its day.
/// `None` for other operators, and for (in)equality with a time after midnight.
fn date_bound(
    op: &SQLBinaryOperator,
    timestamp: i64,
    tu: TimeUnit,
) -> Option<(SQLBinaryOperator, i32)> {
    let per_day = match tu {
        TimeUnit::Nanoseconds => NANOSECONDS_IN_DAY,
        TimeUnit::Microseconds => MICROSECONDS_IN_DAY,
        TimeUnit::Milliseconds => MILLISECONDS_IN_DAY,
    };
    let day = i32::try_from(timestamp.div_euclid(per_day)).ok()?;
    let midnight = timestamp.rem_euclid(per_day) == 0;
    let op = match op {
        SQLBinaryOperator::GtEq if !midnight => SQLBinaryOperator::Gt,
        SQLBinaryOperator::Lt if !midnight => SQLBinaryOperator::LtEq,
        SQLBinaryOperator::Eq | SQLBinaryOperator::NotEq if !midnight => return None,
        SQLBinaryOperator::Gt
        | SQLBinaryOperator::GtEq
        | SQLBinaryOperator::Lt
        | SQLBinaryOperator::LtEq
        | SQLBinaryOperator::Eq
        | SQLBinaryOperator::NotEq => op.clone(),
        _ => return None,
    };
    Some((op, day))
}

/// `lhs <op> rhs` for a comparison operator, `None` for any other.
fn compare(lhs: Expr, op: &SQLBinaryOperator, rhs: Expr) -> Option<Expr> {
    Some(match op {
        SQLBinaryOperator::Gt => lhs.gt(rhs),
        SQLBinaryOperator::GtEq => lhs.gt_eq(rhs),
        SQLBinaryOperator::Lt => lhs.lt(rhs),
        SQLBinaryOperator::LtEq => lhs.lt_eq(rhs),
        SQLBinaryOperator::Eq => lhs.eq(rhs),
        SQLBinaryOperator::NotEq => lhs.eq(rhs).not(),
        _ => return None,
    })
}

/// [`compare`], resolved once the operand dtypes are known (see [`SqlFunction`]).
pub(crate) fn sql_compare(lhs: Expr, op: &SQLBinaryOperator, rhs: Expr) -> Option<Expr> {
    let op = match op {
        SQLBinaryOperator::Gt => SqlBinaryOp::Gt,
        SQLBinaryOperator::GtEq => SqlBinaryOp::GtEq,
        SQLBinaryOperator::Lt => SqlBinaryOp::Lt,
        SQLBinaryOperator::LtEq => SqlBinaryOp::LtEq,
        SQLBinaryOperator::Eq => SqlBinaryOp::Eq,
        SQLBinaryOperator::NotEq => return Some(sql_binary(lhs, SqlBinaryOp::Eq, rhs).not()),
        _ => return None,
    };
    Some(sql_binary(lhs, op, rhs))
}

type StringMatch = fn(StringNameSpace, Expr) -> Expr;

/// The string method matching a case-sensitive LIKE pattern whose only wildcards
/// are a '%' at its start and/or end, with the literal text between them.
fn literal_like_match(pattern: &str) -> Option<(StringMatch, &str)> {
    let plain = |s: &str| !s.is_empty() && !s.contains(['%', '_']);
    let (matches, needle): (StringMatch, &str) =
        match (pattern.strip_prefix('%'), pattern.strip_suffix('%')) {
            (Some(rest), Some(_)) => (StringNameSpace::contains_literal, rest.strip_suffix('%')?),
            (None, Some(prefix)) => (StringNameSpace::starts_with, prefix),
            (Some(suffix), None) => (StringNameSpace::ends_with, suffix),
            (None, None) => return None,
        };
    plain(needle).then_some((matches, needle))
}

fn is_percent_literal(e: &SQLExpr) -> bool {
    matches!(e, SQLExpr::Value(ValueWithSpan {
        value: SQLValue::SingleQuotedString(s), ..
    }) if s == "%")
}

/// A regex for the LIKE pattern in the string expression `pattern`. It must match the
/// whole string, or any part of it when `unanchored`, as `'%' || pattern || '%'` does.
fn like_pattern_regex(pattern: Expr, case_insensitive: bool, unanchored: bool) -> Expr {
    let flags = if case_insensitive { "(?is)" } else { "(?s)" };
    let rx = pattern
        .str()
        .escape_regex()
        .str()
        .replace_all(lit("%"), lit(".*"), true)
        .str()
        .replace_all(lit("_"), lit("."), true);
    if unanchored {
        lit(flags) + rx
    } else {
        lit(format!("{flags}^")) + rx + lit("$")
    }
}

/// `expr`, a string, as a value of temporal `dtype`: folded when it is a literal
/// that parses, else parsed when the query runs. `None` if `dtype` is not temporal.
fn string_to_temporal(expr: Expr, dtype: &DataType, strict: bool) -> Option<Expr> {
    if let Expr::Literal(lv) = &expr
        && let Some(value) = lv
            .extract_str()
            .and_then(|s| parse_string_literal(s, dtype))
    {
        return Some(value);
    }
    parse_string_as_temporal(expr, dtype, strict)
}

/// `expr`, if it is an ISO string literal, as a value of the temporal `dtype` it is
/// compared with or read as; else `expr` itself.
pub(crate) fn temporal_string_as(expr: &Expr, dtype: Option<&DataType>) -> Expr {
    dtype
        .and_then(|dtype| read_temporal_string(expr, dtype))
        .unwrap_or_else(|| expr.clone())
}

/// Reads the untyped string literals among `branches`, the values a CASE, IF or COALESCE
/// can take, as the common Date, Datetime or Time type of the other branches: only if every
/// other branch has such a type or is Null, at least one does, and each literal reads as ISO.
/// Else `branches` are left as they are. Returns whether that is left to the lowering, as some
/// of the types are unknown.
pub(crate) fn read_temporal_strings(
    branches: &mut [Expr],
    mut dtype_of: impl FnMut(&Expr) -> PolarsResult<Option<DataType>>,
) -> PolarsResult<bool> {
    let is_string_literal = |e: &Expr| matches!(e, Expr::Literal(lv) if lv.extract_str().is_some());
    let is_untyped_null = |e: &Expr| matches!(e, Expr::Literal(lv) if lv.is_null() && lv.get_datatype() == DataType::Null);
    if !branches.iter().any(is_string_literal) {
        return Ok(false);
    }
    let mut dtypes = Vec::with_capacity(branches.len());
    let mut has_unknown = false;
    for branch in branches
        .iter()
        .filter(|e| !is_string_literal(e) && !is_untyped_null(e))
    {
        let dtype = match branch {
            Expr::Cast { dtype, .. } => dtype.as_literal().cloned(),
            _ => None,
        };
        match dtype.map_or_else(|| dtype_of(branch), |dtype| Ok(Some(dtype)))? {
            Some(dtype) => dtypes.push(dtype),
            None => has_unknown = true,
        }
    }
    let dtype = common_temporal_dtype(&dtypes);
    if dtype.is_none() && !dtypes.iter().all(DataType::is_null) {
        return Ok(false);
    }
    if has_unknown {
        return Ok(branches
            .iter()
            .all(|e| !is_string_literal(e) || is_iso_string(e)));
    }
    let Some(dtype) = dtype else {
        return Ok(false);
    };
    let is_unreadable = |e: &Expr| matches!(e, Expr::Literal(lv) if lv.extract_str().is_some_and(|s| iso_temporal_string(s, &dtype).is_none()));
    if !branches.iter().any(is_unreadable) {
        for branch in branches.iter_mut().filter(|e| is_string_literal(e)) {
            *branch = temporal_string_as(branch, Some(&dtype));
        }
    }
    Ok(false)
}

/// Whether `expr` is a string literal that reads as an ISO date, time or timestamp.
pub(crate) fn is_iso_string(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(lv) if lv.extract_str().is_some_and(|s| {
        is_iso_date(s) || is_iso_datetime(s) || is_iso_time(s)
    }))
}

/// `expr`, if it is an ISO string literal, as a value of the temporal `dtype`.
fn read_temporal_string(expr: &Expr, dtype: &DataType) -> Option<Expr> {
    let Expr::Literal(lv) = expr else {
        return None;
    };
    // A string that does not parse keeps its strict parse, which fails
    // when the query runs.
    string_to_temporal(
        lit(iso_temporal_string(lv.extract_str()?, dtype)?),
        dtype,
        true,
    )
}

/// The operator of `b <op> a` given that of `a <op> b`.
fn flip_comparison(op: &SQLBinaryOperator) -> Option<SQLBinaryOperator> {
    Some(match op {
        SQLBinaryOperator::Gt => SQLBinaryOperator::Lt,
        SQLBinaryOperator::GtEq => SQLBinaryOperator::LtEq,
        SQLBinaryOperator::Lt => SQLBinaryOperator::Gt,
        SQLBinaryOperator::LtEq => SQLBinaryOperator::GtEq,
        SQLBinaryOperator::Eq | SQLBinaryOperator::NotEq => op.clone(),
        _ => return None,
    })
}

/// `base + offset` with `offset` as for `dt.offset_by`, computed here when `base` is a
/// literal.
fn offset_by(base: Expr, offset: String) -> PolarsResult<Expr> {
    let is_literal = matches!(&base, Expr::Literal(LiteralValue::Scalar(_)));
    let expr = base.dt().offset_by(lit(offset));
    if is_literal {
        fold_scalar(expr)
    } else {
        Ok(expr)
    }
}

/// Extract the literal value; returns `(sql_value, optional_op)`. Nested signs combine into
/// one.
fn extract_literal_with_op<'a>(
    expr: &'a SQLExpr,
    outer_op: Option<&'a SQLUnaryOperator>,
) -> Option<(&'a SQLValue, Option<&'a SQLUnaryOperator>)> {
    let mut expr = strip_nested(expr);
    let mut op = outer_op;
    loop {
        match expr {
            SQLExpr::Value(ValueWithSpan { value: v, .. }) => return Some((v, op)),
            SQLExpr::UnaryOp {
                op: inner_op,
                expr: inner,
            } => {
                op = match (op, inner_op) {
                    (None, _) => Some(inner_op),
                    (
                        Some(SQLUnaryOperator::Minus | SQLUnaryOperator::Plus),
                        SQLUnaryOperator::Plus,
                    ) => op,
                    (Some(SQLUnaryOperator::Plus), SQLUnaryOperator::Minus) => Some(inner_op),
                    (Some(SQLUnaryOperator::Minus), SQLUnaryOperator::Minus) => None,
                    _ => return None,
                };
                expr = strip_nested(inner);
            },
            _ => return None,
        }
    }
}

/// The operand of the signs (and parentheses) around `expr`, and whether they negate it.
fn signed_operand(mut expr: &SQLExpr) -> (bool, &SQLExpr) {
    let mut negate = false;
    loop {
        match strip_nested(expr) {
            SQLExpr::UnaryOp {
                op: op @ (SQLUnaryOperator::Minus | SQLUnaryOperator::Plus),
                expr: inner,
            } => {
                negate ^= *op == SQLUnaryOperator::Minus;
                expr = inner;
            },
            operand => return (negate, operand),
        }
    }
}

/// Ensure we have a common dtype from an input set of dtypes (must match).
fn resolve_common_dtype(dtypes: &[DataType], desc: Option<&str>) -> PolarsResult<Option<DataType>> {
    let Some(first) = dtypes.first() else {
        return Ok(None);
    };
    let desc = desc.unwrap_or("");
    for dtype in &dtypes[1..] {
        polars_ensure!(
            dtype == first,
            SQLInterface: "{desc}expected consistent dtypes (found {first:?} and {dtype:?})",
        );
    }
    Ok(Some(first.clone()))
}

impl SQLExprVisitor<'_> {
    /// The literals `elements` as a series. Without `align`, timestamps of different time zones
    /// raise.
    fn array_expr_to_series(&mut self, elements: &[SQLExpr], align: bool) -> PolarsResult<Series> {
        let mut array_elements = Vec::with_capacity(elements.len());
        // The type of each cast, and whether it is strict.
        let mut element_casts = Vec::with_capacity(elements.len());
        let mut value_dtypes = Vec::with_capacity(elements.len());
        for e in elements {
            let mut cast = None;
            let mut value_dtype = None;
            let val = match strip_nested(e) {
                SQLExpr::Value(ValueWithSpan { value: v, .. }) => self.visit_any_value(v, None),
                SQLExpr::UnaryOp { op, expr } => match extract_literal_with_op(expr, Some(op)) {
                    Some((v, op)) => self.visit_any_value(v, op),
                    None => match signed_operand(e) {
                        (
                            negate,
                            SQLExpr::Cast {
                                kind,
                                data_type,
                                expr: inner,
                                format: None,
                                ..
                            },
                        ) => match extract_literal_with_op(inner, None) {
                            // The sign applies to the cast value.
                            Some((v, inner_op)) => {
                                let dtype = map_sql_dtype_to_polars(data_type)?;
                                let strict = !is_try_cast(kind);
                                let v = self.visit_any_value(v, inner_op)?;
                                value_dtype = (!v.is_null()).then(|| dtype.clone());
                                let mut s = cast_literal(v, &dtype, strict)?;
                                // `negate` doesn't support all number types.
                                if negate && !(s.has_nulls() && is_number(s.dtype())) {
                                    s = polars_ops::series::negate(&s)?;
                                }
                                cast = Some((dtype, strict));
                                Ok(s.get(0)?.into_static())
                            },
                            _ => Err(
                                polars_err!(SQLInterface: "array element `{}` is not supported", e),
                            ),
                        },
                        _ => {
                            Err(polars_err!(SQLInterface: "array element `{}` is not supported", e))
                        },
                    },
                },
                SQLExpr::Array(values) => {
                    let srs = self.array_expr_to_series(&values.elem, align)?;
                    Ok(AnyValue::List(srs))
                },
                SQLExpr::TypedString(TypedString {
                    data_type,
                    value:
                        ValueWithSpan {
                            value: SQLValue::SingleQuotedString(v),
                            ..
                        },
                    ..
                }) => {
                    cast = Some((self.resolve_typed_literal_dtype(data_type, v)?, true));
                    Ok(AnyValue::StringOwned(v.as_str().into()))
                },
                SQLExpr::Cast {
                    kind,
                    data_type,
                    expr,
                    format: None,
                    ..
                } => {
                    let dtype = map_sql_dtype_to_polars(data_type)?;
                    cast = Some((dtype, !is_try_cast(kind)));
                    match extract_literal_with_op(expr, None) {
                        Some((v, op)) => self.visit_any_value(v, op),
                        None => {
                            Err(polars_err!(SQLInterface: "array element `{}` is not supported", e))
                        },
                    }
                },
                _ => Err(polars_err!(SQLInterface: "array element `{}` is not supported", e)),
            }?
            .into_static();
            value_dtypes.push(value_dtype.unwrap_or_else(|| val.dtype()));
            array_elements.push(val);
            element_casts.push(cast);
        }
        let casts = || element_casts.iter().flatten();
        let cast_dtypes: Vec<DataType> = casts().map(|(dtype, _)| dtype.clone()).collect();
        let has_try_cast = casts().any(|(_, strict)| !strict);
        // Casting the whole list keeps each value only when the values share one type, and
        // the values without a cast are strings (or nulls) that take the type of the others.
        let mut value_dtypes = value_dtypes.iter().filter(|dtype| !dtype.is_null());
        let one_value_dtype = value_dtypes
            .next()
            .is_none_or(|first| value_dtypes.all(|dtype| dtype == first));
        let aligned_dtypes = align_time_zones(&cast_dtypes);
        polars_ensure!(
            align || aligned_dtypes.is_none(),
            SQLInterface: "array literal expected one time zone"
        );
        let casts_own_value = !cast_dtypes.is_empty()
            && (!one_value_dtype
                || array_elements.iter().zip(&element_casts).any(|(v, cast)| {
                    cast.is_none() && !matches!(v, AnyValue::Null | AnyValue::StringOwned(_))
                }));
        if casts_own_value || aligned_dtypes.is_some() {
            // Strings without a cast still take the type of the casts.
            let aligned_dtypes = aligned_dtypes.unwrap_or(cast_dtypes);
            let strings_dtype = match resolve_common_dtype(&aligned_dtypes, Some("array literal "))
            {
                Err(e) if !casts_own_value => return Err(e),
                dtype => dtype.unwrap_or(None),
            };
            let mut aligned_dtypes = aligned_dtypes.into_iter();
            let mut dtypes = Vec::with_capacity(array_elements.len());
            for (v, cast) in array_elements.iter_mut().zip(&element_casts) {
                let aligned = cast.is_some().then(|| aligned_dtypes.next().unwrap());
                let target = match (cast, &strings_dtype) {
                    (Some((dtype, strict)), _) => Some((dtype, *strict)),
                    (None, Some(dtype)) if matches!(v, AnyValue::StringOwned(_)) => {
                        Some((dtype, true))
                    },
                    _ => None,
                };
                if let Some((dtype, strict)) = target {
                    let mut s = cast_literal(v.clone(), dtype, strict)?;
                    if let Some(aligned) = &aligned {
                        s = s.cast(aligned)?;
                    }
                    *v = s.get(0)?.into_static();
                }
                // A null keeps the type of its cast.
                dtypes.push(match aligned {
                    Some(dtype) if v.is_null() => dtype,
                    _ => v.dtype(),
                });
            }
            return series_from_typed_literals(PlSmallStr::EMPTY, &array_elements, dtypes);
        }
        let dtype = resolve_common_dtype(&cast_dtypes, Some("array literal "))?;
        if has_try_cast && let Some(dtype) = &dtype {
            for (v, cast) in array_elements.iter_mut().zip(&element_casts) {
                let strict = cast.as_ref().is_none_or(|(_, strict)| *strict);
                *v = cast_literal(v.clone(), dtype, strict)?
                    .get(0)?
                    .into_static();
            }
            return Series::from_any_values_and_dtype(
                PlSmallStr::EMPTY,
                &array_elements,
                dtype,
                true,
            );
        }
        let mut s = series_from_literals(PlSmallStr::EMPTY, &array_elements)?;
        if let Some(dtype) = dtype {
            // Checked on the assembled series, whose elements share one type.
            ensure_nested_cast_source("CAST", &dtype, s.dtype())?;
            s = cast_literal_series(&s, &dtype, true)?;
        }
        Ok(s)
    }

    #[recursive]
    fn visit_expr(&mut self, expr: &SQLExpr) -> PolarsResult<Expr> {
        self.visit_unlocated_expr(expr).map_err(|e| match expr {
            // Their span is the operand's, without the keyword, type or field the error is about.
            SQLExpr::Cast { .. }
            | SQLExpr::Convert { .. }
            | SQLExpr::Extract { .. }
            | SQLExpr::Ceil { .. }
            | SQLExpr::Floor { .. }
            | SQLExpr::Position { .. }
            | SQLExpr::Substring { .. }
            | SQLExpr::Trim { .. }
            | SQLExpr::Overlay { .. } => at_statement(e),
            _ => locate(e, SqlLocationKind::Exact, expr.span()),
        })
    }

    fn visit_unlocated_expr(&mut self, expr: &SQLExpr) -> PolarsResult<Expr> {
        if self.ctx.lambda_depth > 0 {
            check_lambda_body_expr(expr)?;
        }
        match expr {
            SQLExpr::AllOp {
                left,
                compare_op,
                right,
            } => self.visit_all(left, compare_op, right),
            SQLExpr::AnyOp {
                left,
                compare_op,
                right,
                is_some: _,
            } => self.visit_any(left, compare_op, right),
            SQLExpr::Array(arr) => self.visit_array_expr(&arr.elem, true, None),
            SQLExpr::Between {
                expr,
                negated,
                low,
                high,
            } => self.visit_between(expr, *negated, low, high),
            SQLExpr::BinaryOp { left, op, right } => self.visit_binary_op(left, op, right),
            SQLExpr::Cast {
                kind,
                expr,
                data_type,
                format,
            } => self.visit_cast(expr, data_type, format, kind),
            SQLExpr::AtTimeZone {
                timestamp,
                time_zone,
            } => self.visit_at_time_zone(timestamp, time_zone),
            SQLExpr::Ceil { expr, .. } => Ok(self.visit_expr(expr)?.ceil()),
            SQLExpr::CompoundFieldAccess { root, access_chain } => {
                // struct fields of an expression (eg: "(expr).a.b")
                let fields: Option<Vec<&Ident>> = access_chain
                    .iter()
                    .map(|access| match access {
                        AccessExpr::Dot(SQLExpr::Identifier(ident)) => Some(ident),
                        _ => None,
                    })
                    .collect();
                if let Some(fields) = fields {
                    let root = self.visit_expr(root)?;
                    return Ok(fields
                        .into_iter()
                        .fold(root, |expr, field| struct_field(expr, field.value.as_str())));
                }
                // simple subscript access (eg: "array_col[1]")
                if let [AccessExpr::Subscript(subscript)] = access_chain.as_slice() {
                    return self.visit_subscript(root, subscript);
                }
                if let SQLExpr::Value(ValueWithSpan {
                    value: SQLValue::Placeholder(p),
                    ..
                }) = root.as_ref()
                    && element_depth(p).is_some()
                {
                    let mut expr = self.visit_expr(root)?;
                    for access in access_chain {
                        match access {
                            AccessExpr::Dot(SQLExpr::Identifier(field)) => {
                                expr = struct_field(expr, field.value.as_str());
                            },
                            AccessExpr::Subscript(subscript) => {
                                expr = self.visit_subscript_of(expr, subscript)?;
                            },
                            _ => polars_bail!(SQLSyntax: "unsupported field access: {}", access),
                        }
                    }
                    return Ok(expr);
                }
                if let [AccessExpr::Dot(_)] = access_chain.as_slice() {
                    polars_bail!(SQLSyntax: "dot-notation field access is currently unsupported: `{}`", access_chain[0])
                }
                // chained dot/bracket notation (eg: "struct_col.field[2].foo[0].bar")
                polars_bail!(SQLSyntax: "complex field access chains are currently unsupported: `{}`", expr)
            },
            SQLExpr::CompoundIdentifier(idents) => self.visit_compound_identifier(idents),
            SQLExpr::Dictionary(fields) => self.visit_struct_literal(fields),
            SQLExpr::Exists { subquery, negated } => self.visit_exists(subquery, *negated),
            SQLExpr::Extract {
                field,
                syntax: _,
                expr,
            } => {
                let expr = self.visit_expr(expr)?;
                let dtype = self.typed_expr_dtype(&expr)?;
                parse_extract_date_part(expr, field, dtype)
            },
            SQLExpr::Floor { expr, .. } => Ok(self.visit_expr(expr)?.floor()),
            SQLExpr::Function(function) => self.visit_function(function),
            SQLExpr::Identifier(ident) => self.visit_identifier(ident),
            SQLExpr::InList {
                expr,
                list,
                negated,
            } => {
                let sql_expr = expr;
                let expr = self.visit_expr(sql_expr)?;
                // Prefer the all-literal `is_in` fast path, which predicate pushdown can
                // use. A non-literal element, or an aggregate or constant on the left, falls
                // back to an OR-chain of equality comparisons (which the planner can fold).
                let is_constant = !expr_references_any_column(sql_expr)
                    && expr
                        .clone()
                        .meta()
                        .is_input_independent_scalar()
                        .unwrap_or(false);
                let use_or_chain =
                    is_constant || has_expr(&expr, |e| matches!(e, Expr::Agg(_) | Expr::Len));
                let elements = if use_or_chain {
                    None
                } else {
                    self.array_expr_to_series(list, false).ok()
                };
                let elements = match elements {
                    Some(elems) => self.cast_array_elements_for(elems, Some(&expr))?,
                    None => None,
                };
                match elements {
                    Some(elems) => {
                        let set_has_null = elems.null_count() > 0;
                        // a list scalar, as from the Python API: type coercion gives it
                        // the column's type, so the filter can be pushed down
                        let dtype = DataType::List(Box::new(elems.dtype().clone()));
                        let list = lit(Scalar::new(dtype, AnyValue::List(elems)));
                        let membership = sql_is_in(expr, list);
                        let is_in = if set_has_null {
                            // Non-match against sets containing NULL is unknown, not FALSE
                            membership.or(sql_unknown())
                        } else {
                            membership
                        };
                        Ok(if *negated { is_in.not() } else { is_in })
                    },
                    None => self.visit_in_list_fallback(expr, list, *negated),
                }
            },
            SQLExpr::InSubquery {
                expr,
                subquery,
                negated,
            } => self.visit_in_subquery(expr, subquery, *negated),
            SQLExpr::Interval(interval) => Ok(lit(interval_to_duration(interval, true)?)),
            SQLExpr::IsDistinctFrom(e1, e2) => Ok(self
                .visit_binary_op(e1, &SQLBinaryOperator::Spaceship, e2)?
                .not()),
            SQLExpr::IsFalse(expr) => Ok(self.visit_truth_value(expr)?.eq_missing(lit(false))),
            SQLExpr::IsNotDistinctFrom(e1, e2) => {
                self.visit_binary_op(e1, &SQLBinaryOperator::Spaceship, e2)
            },
            SQLExpr::IsNotFalse(expr) => Ok(self.visit_truth_value(expr)?.neq_missing(lit(false))),
            SQLExpr::IsNotNull(expr) => Ok(self.visit_expr(expr)?.is_not_null()),
            SQLExpr::IsNotTrue(expr) => Ok(self.visit_truth_value(expr)?.neq_missing(lit(true))),
            SQLExpr::IsNull(expr) => Ok(self.visit_expr(expr)?.is_null()),
            SQLExpr::IsTrue(expr) => Ok(self.visit_truth_value(expr)?.eq_missing(lit(true))),
            SQLExpr::Map(map) => self.visit_map_literal(&map.entries, None),
            SQLExpr::Like {
                negated,
                any,
                expr,
                pattern,
                escape_char,
            } => {
                if *any {
                    polars_bail!(SQLSyntax: "LIKE ANY is not a supported syntax")
                }
                let escape_str = escape_char.as_ref().map(|v| match &**v {
                    SQLExpr::Value(ValueWithSpan {
                        value: SQLValue::SingleQuotedString(s),
                        ..
                    }) => s.clone(),
                    e => e.to_string(),
                });
                self.visit_like(*negated, expr, pattern, &escape_str, false)
            },
            SQLExpr::ILike {
                negated,
                any,
                expr,
                pattern,
                escape_char,
            } => {
                if *any {
                    polars_bail!(SQLSyntax: "ILIKE ANY is not a supported syntax")
                }
                let escape_str = escape_char.as_ref().map(|v| match &**v {
                    SQLExpr::Value(ValueWithSpan {
                        value: SQLValue::SingleQuotedString(s),
                        ..
                    }) => s.clone(),
                    e => e.to_string(),
                });
                self.visit_like(*negated, expr, pattern, &escape_str, true)
            },
            SQLExpr::Nested(expr) => self.visit_expr(expr),
            SQLExpr::Position { expr, r#in } => {
                Ok(sql_position(self.visit_expr(r#in)?, self.visit_expr(expr)?))
            },
            SQLExpr::RLike {
                // note: parses both RLIKE and REGEXP
                negated,
                expr,
                pattern,
                regexp: _,
            } => {
                let matches = self
                    .visit_expr(expr)?
                    .str()
                    .contains(self.visit_expr(pattern)?, true);
                Ok(if *negated { matches.not() } else { matches })
            },
            SQLExpr::Subquery(subquery) => {
                self.visit_subquery(subquery, SubqueryRestriction::SingleValue)
            },
            SQLExpr::Substring {
                expr,
                substring_from,
                substring_for,
                ..
            } => self.visit_substring(expr, substring_from.as_deref(), substring_for.as_deref()),
            SQLExpr::Trim {
                expr,
                trim_where,
                trim_what,
                trim_characters,
            } => self.visit_trim(expr, trim_where, trim_what, trim_characters),
            SQLExpr::TypedString(TypedString {
                data_type,
                value:
                    ValueWithSpan {
                        value: SQLValue::SingleQuotedString(v),
                        ..
                    },
                uses_odbc_syntax: _,
            }) => {
                let dtype = self.resolve_typed_literal_dtype(data_type, v)?;
                typed_literal(v, &dtype, data_type)
            },
            SQLExpr::UnaryOp { op, expr } => self.visit_unary_op(op, expr),
            SQLExpr::Value(ValueWithSpan { value, .. }) => self.visit_literal(value),
            SQLExpr::Wildcard(_) => Ok(all().as_expr()),
            e @ SQLExpr::Case { .. } => self.visit_case_when_then(e),
            other => {
                polars_bail!(SQLInterface: "expression `{}` is not currently supported", other)
            },
        }
    }

    fn visit_subquery(
        &mut self,
        subquery: &Subquery,
        restriction: SubqueryRestriction,
    ) -> PolarsResult<Expr> {
        let lf = self.execute_subquery(subquery)?;
        let reduce_expr = match restriction {
            SubqueryRestriction::SingleColumn => first().as_expr().implode(true),
            SubqueryRestriction::SingleValue => first().as_expr().item(true),
        };
        Ok(reduced_subquery(lf, reduce_expr))
    }

    fn execute_subquery(&mut self, subquery: &Subquery) -> PolarsResult<LazyFrame> {
        // note: we have to execute subqueries in an isolated scope to prevent
        // propagating any context/arena mutation into the rest of the query
        self.ctx
            .execute_isolated(|ctx| {
                ctx.nesting += 1;
                ctx.execute_query(subquery)
            })
            .map_err(|e| {
                self.ctx
                    .unknown_qualifier_err(subquery, self.active_schema)
                    .unwrap_or(e)
            })
    }

    /// Visit a `[NOT] EXISTS (subquery)` expression that no earlier rewrite claimed. An
    /// uncorrelated subquery becomes one value, a correlated one is not supported here.
    fn visit_exists(&mut self, subquery: &Subquery, negated: bool) -> PolarsResult<Expr> {
        let exists = match self
            .ctx
            .exists_values
            .iter()
            .position(|(query, _)| query == subquery)
        {
            Some(i) => self.ctx.exists_values.swap_remove(i).1,
            None => self.evaluate_exists(subquery)?,
        };
        Ok(if negated { exists.not() } else { exists })
    }

    /// The value of an uncorrelated `EXISTS (subquery)` that lowering did not plan.
    fn evaluate_exists(&mut self, subquery: &Subquery) -> PolarsResult<Expr> {
        let unsupported = || {
            polars_err!(
                SQLInterface:
                "EXISTS subquery is not currently supported in this position: `{}`", subquery
            )
        };
        if is_correlated_subquery(subquery, self.ctx.catalog_spellings())
            || self.has_unnest(subquery)
        {
            // A name of neither scope is an error of the query, not of this position.
            return Err(self
                .ctx
                .unknown_qualifier_err(subquery, self.active_schema)
                .unwrap_or_else(unsupported));
        }
        if self.ctx.exists_over_aggregate(subquery)? {
            return Ok(lit(true));
        }
        let lf = self.execute_subquery(subquery)?;
        let lf = lf.select([len().gt(lit(0))]);
        Ok(reduced_subquery(lf, first().as_expr().item(true)))
    }

    /// Whether `subquery` calls `UNNEST`, which can return no rows for an aggregate.
    fn has_unnest(&self, subquery: &Subquery) -> bool {
        visit_expressions(subquery, |e: &SQLExpr| match e {
            SQLExpr::Function(function)
                if matches!(
                    PolarsSQLFunctions::try_from_sql(function, self.ctx),
                    Ok(PolarsSQLFunctions::Explode)
                ) =>
            {
                ControlFlow::Break(())
            },
            _ => ControlFlow::Continue(()),
        })
        .is_break()
    }

    /// Visit a single SQL identifier.
    ///
    /// e.g. column
    fn visit_identifier(&self, ident: &Ident) -> PolarsResult<Expr> {
        let name = ident.value.as_str();
        if let Some(expr) = self.ctx.select_aliases.get(name)
            && !self
                .active_schema
                .is_some_and(|schema| schema.contains(name))
        {
            return Ok(expr.clone());
        }
        Ok(col(name))
    }

    /// Visit a compound SQL identifier
    ///
    /// e.g. tbl.column, struct.field, tbl.struct.field (inc. nested struct fields)
    fn visit_compound_identifier(&mut self, idents: &[Ident]) -> PolarsResult<Expr> {
        if let Some(ident) = read_outer_name(idents) {
            return self.visit_identifier(ident);
        }
        Ok(resolve_compound_identifier(self.ctx, idents, self.active_schema)?[0].clone())
    }

    fn visit_like(
        &mut self,
        negated: bool,
        expr: &SQLExpr,
        pattern: &SQLExpr,
        escape_char: &Option<String>,
        case_insensitive: bool,
    ) -> PolarsResult<Expr> {
        if escape_char.is_some() {
            polars_bail!(SQLInterface: "ESCAPE char for LIKE/ILIKE is not currently supported; found '{}'", escape_char.clone().unwrap());
        }
        if let Some((needle, null_as_empty)) = self.substring_like_needle(pattern) {
            let expr = self.visit_string_input(expr)?;
            let mut needle = self.visit_expr(needle)?.cast(DataType::String);
            if null_as_empty {
                needle = needle.fill_null(lit(""));
            }
            // A '%' at either end of the value adds nothing to the surrounding ones.
            let needle = needle.str().strip_chars(lit("%"));
            let matches = if case_insensitive {
                expr.str()
                    .contains(like_pattern_regex(needle, true, true), true)
            } else {
                // Only values holding a wildcard need a regex.
                let has_wildcard = needle.clone().str().contains(lit("[%_]"), true);
                let rx = when(has_wildcard.clone())
                    .then(like_pattern_regex(needle.clone(), false, true))
                    .otherwise(lit(NULL));
                when(has_wildcard)
                    .then(expr.clone().str().contains(rx, true))
                    .otherwise(expr.str().contains_literal(needle))
            };
            return Ok(if negated { matches.not() } else { matches });
        }
        let pat = match self.visit_expr(pattern)? {
            Expr::Literal(lv) if lv.extract_str().is_some() => {
                PlSmallStr::from_str(lv.extract_str().unwrap())
            },
            pattern => {
                let expr = self.visit_string_input(expr)?;
                let pattern = pattern.cast(DataType::String);
                let matches = if case_insensitive {
                    expr.str()
                        .contains(like_pattern_regex(pattern, true, false), true)
                } else {
                    // Only values holding a wildcard need a regex.
                    let has_wildcard = pattern.clone().str().contains(lit("[%_]"), true);
                    let rx = when(has_wildcard.clone())
                        .then(like_pattern_regex(pattern.clone(), false, false))
                        .otherwise(lit(NULL));
                    when(has_wildcard)
                        .then(expr.clone().str().contains(rx, true))
                        .otherwise(expr.eq(pattern))
                };
                return Ok(if negated { matches.not() } else { matches });
            },
        };
        if pat.is_empty() || (!case_insensitive && pat.chars().all(|c| !matches!(c, '%' | '_'))) {
            // empty string or other exact literal match (eg: no wildcard chars)
            let op = if negated {
                SQLBinaryOperator::NotEq
            } else {
                SQLBinaryOperator::Eq
            };
            self.visit_binary_op(expr, &op, pattern)
        } else if !case_insensitive && let Some((matches, needle)) = literal_like_match(&pat) {
            let expr = self.visit_string_input(expr)?;
            let matches = matches(expr.str(), lit(needle.to_string()));
            Ok(if negated { matches.not() } else { matches })
        } else {
            // create regex from pattern containing SQL wildcard chars ('%' => '.*', '_' => '.');
            // a leading/trailing '%' means that side is not anchored
            let start_anchor = if pat.starts_with('%') { "" } else { "^" };
            let end_anchor = if pat.ends_with('%') { "" } else { "$" };
            let trimmed = pat.trim_matches('%');
            let rx = format!(
                "{}{}{}{}",
                if case_insensitive { "(?is)" } else { "(?s)" },
                start_anchor,
                regex::escape(trimmed).replace('%', ".*").replace('_', "."),
                end_anchor,
            );

            let expr = self.visit_string_input(expr)?;
            let matches = expr.str().contains(lit(rx), true);
            Ok(if negated { matches.not() } else { matches })
        }
    }

    /// The `x` of a LIKE pattern `'%' || x || '%'` or `CONCAT('%', x, '%')`, and whether
    /// a null `x` counts as an empty string, as it does in `CONCAT`.
    fn substring_like_needle<'p>(&self, pattern: &'p SQLExpr) -> Option<(&'p SQLExpr, bool)> {
        match pattern {
            SQLExpr::Nested(inner) => self.substring_like_needle(inner),
            SQLExpr::BinaryOp {
                left,
                op: SQLBinaryOperator::StringConcat,
                right: end,
            } => {
                let SQLExpr::BinaryOp {
                    left: start,
                    op: SQLBinaryOperator::StringConcat,
                    right: needle,
                } = &**left
                else {
                    return None;
                };
                (is_percent_literal(start) && is_percent_literal(end)).then_some((&**needle, false))
            },
            SQLExpr::Function(function)
                if function.over.is_none()
                    && function.filter.is_none()
                    && function.null_treatment.is_none()
                    && function.within_group.is_empty()
                    && matches!(function.parameters, FunctionArguments::None)
                    && matches!(
                        PolarsSQLFunctions::try_from_sql(function, self.ctx),
                        Ok(PolarsSQLFunctions::Concat)
                    ) =>
            {
                let FunctionArguments::List(FunctionArgumentList {
                    args,
                    duplicate_treatment: None,
                    clauses,
                }) = &function.args
                else {
                    return None;
                };
                let [start, needle, end] = args.as_slice() else {
                    return None;
                };
                let arg = |a: &'p FunctionArg| match a {
                    FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => Some(e),
                    _ => None,
                };
                let (start, needle, end) = (arg(start)?, arg(needle)?, arg(end)?);
                (clauses.is_empty() && is_percent_literal(start) && is_percent_literal(end))
                    .then_some((needle, true))
            },
            _ => None,
        }
    }

    fn visit_subscript(&mut self, expr: &SQLExpr, subscript: &Subscript) -> PolarsResult<Expr> {
        let expr = self.visit_expr(expr)?;
        self.visit_subscript_of(expr, subscript)
    }

    fn visit_subscript_of(&mut self, expr: Expr, subscript: &Subscript) -> PolarsResult<Expr> {
        Ok(match subscript {
            Subscript::Index { index } => {
                // a map is looked up by key, not by position
                #[cfg(feature = "dtype-map")]
                {
                    let typed = self.ctx.with_typed_subqueries(&expr)?;
                    if let Some(DataType::Map(key_dtype, _)) = self.expr_dtype(&typed) {
                        let key = self.visit_expr(index)?;
                        return Ok(match self.typed_cast_or_expr_dtype(&key)? {
                            Some(dtype) if dtype.is_known() => {
                                let to = with_time_zones_of(&dtype, &key_dtype);
                                expr.map_().get(cast_time_zone(key, &dtype, &to))
                            },
                            _ if holds_timestamp(&key_dtype) => {
                                expr.map_binary(FunctionExpr::Sql(SqlFunction::MapGet), key)
                            },
                            _ => expr.map_().get(key),
                        });
                    }
                }
                let idx = adjust_one_indexed_param(self.visit_expr(index)?, true);
                expr.list().get(idx, true)
            },
            Subscript::Slice {
                lower_bound,
                upper_bound,
                stride: None,
            } => {
                let lower = lower_bound
                    .as_ref()
                    .map(|e| self.visit_expr(e))
                    .transpose()?;
                let upper = upper_bound
                    .as_ref()
                    .map(|e| self.visit_expr(e))
                    .transpose()?;
                list_slice_one_indexed(expr, lower, upper)
            },
            Subscript::Slice { .. } => {
                polars_bail!(SQLSyntax: "an array slice with a step is not supported")
            },
        })
    }

    /// Handle implicit temporal string comparisons.
    ///
    /// eg: clauses such as -
    ///   "dt >= '2024-04-30'"
    ///   "dt = '2077-10-10'::date"
    ///   "dtm::date = '2077-10-10'
    fn convert_temporal_strings(&self, left: &Expr, right: &Expr) -> Expr {
        temporal_string_as(right, self.cast_or_expr_dtype(left).as_ref())
    }

    /// [`Self::convert_temporal_strings`], with each subquery of `left` typed by its result.
    fn convert_temporal_strings_typed(&mut self, left: &Expr, right: &Expr) -> PolarsResult<Expr> {
        if !matches!(right, Expr::Literal(lv) if lv.extract_str().is_some()) {
            return Ok(right.clone());
        }
        let dtype = self.typed_cast_or_expr_dtype(left)?;
        Ok(temporal_string_as(right, dtype.as_ref()))
    }

    /// [`Self::cast_or_expr_dtype`], with each subquery typed by its result.
    fn typed_cast_or_expr_dtype(&mut self, expr: &Expr) -> PolarsResult<Option<DataType>> {
        if let Expr::Cast { dtype, .. } = expr
            && let Some(dtype) = dtype.as_literal()
        {
            return Ok(Some(dtype.clone()));
        }
        self.typed_expr_dtype(expr)
    }

    fn struct_field_access_expr(
        &mut self,
        expr: &Expr,
        path: &str,
        infer_index: bool,
    ) -> PolarsResult<Expr> {
        let path_elems = if path.starts_with('{') && path.ends_with('}') {
            path.trim_matches(|c| c == '{' || c == '}')
        } else {
            path
        }
        .split(',');

        let mut expr = expr.clone();
        for p in path_elems {
            let p = p.trim();
            expr = if infer_index {
                match p.parse::<i64>() {
                    Ok(idx) => expr.list().get(lit(idx), true),
                    Err(_) => struct_field(expr, p),
                }
            } else {
                struct_field(expr, p)
            }
        }
        Ok(expr)
    }

    /// What a JSON operator reads with `rhs` from `lhs`, if `lhs` is JSON text.
    #[cfg(feature = "json")]
    fn json_text_access(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        path_array: bool,
    ) -> PolarsResult<Option<Expr>> {
        let typed = self.ctx.with_typed_subqueries(lhs)?;
        if self.cast_or_expr_dtype(&typed) != Some(DataType::String) {
            return Ok(None);
        }
        crate::json_text::json_text_access(lhs.clone(), rhs, path_array)
    }

    /// Best-effort dtype for an expression; `None` if it cannot be resolved.
    /// `expr` as a truth value, where a number is true when it isn't zero.
    fn visit_truth_value(&mut self, expr: &SQLExpr) -> PolarsResult<Expr> {
        let expr = self.visit_expr(expr)?;
        Ok(match self.expr_dtype(&expr) {
            Some(dtype) if dtype.is_primitive_numeric() || dtype.is_decimal() => {
                expr.cast(DataType::Boolean)
            },
            _ => expr,
        })
    }

    fn expr_dtype(&self, expr: &Expr) -> Option<DataType> {
        self.ctx.expr_dtype(expr, self.active_schema)
    }

    /// Like [`Self::expr_dtype`], but without a schema a cast still gives its type.
    fn cast_or_expr_dtype(&self, expr: &Expr) -> Option<DataType> {
        match expr {
            Expr::Cast { dtype, .. } => dtype.as_literal().cloned(),
            _ => None,
        }
        .or_else(|| self.expr_dtype(expr))
    }

    /// `d + INTERVAL '1 day'` or `d - INTERVAL '1 day'` moves `d` by the interval. An interval
    /// with months scaled by a value per row, as `d + n * INTERVAL '1 month'`, moves `d` by an
    /// offset per row.
    fn visit_interval_offset(
        &mut self,
        left: &SQLExpr,
        op: &SQLBinaryOperator,
        right: &SQLExpr,
    ) -> PolarsResult<Option<Expr>> {
        /// `n * INTERVAL '...'`: the factor, the interval, whether its signs negate it, and
        /// whether the factor is the left operand.
        fn scaled_interval(e: &SQLExpr) -> Option<(&SQLExpr, &Interval, bool, bool)> {
            let SQLExpr::BinaryOp {
                left,
                op: SQLBinaryOperator::Multiply,
                right,
            } = strip_nested(e)
            else {
                return None;
            };
            match (signed_interval(left), signed_interval(right)) {
                (_, Some((interval, negated))) => Some((left, interval, negated, true)),
                (Some((interval, negated)), _) => Some((right, interval, negated, false)),
                _ => None,
            }
        }
        let subtract = match op {
            SQLBinaryOperator::Plus => false,
            SQLBinaryOperator::Minus => true,
            _ => return Ok(None),
        };
        let is_interval_operand =
            |e: &SQLExpr| signed_interval(e).is_some() || scaled_interval(e).is_some();
        let (base, interval_expr, interval_on_left) = if is_interval_operand(right) {
            (left, right, false)
        } else if !subtract && is_interval_operand(left) {
            (right, left, true)
        } else {
            return Ok(None);
        };
        let signed = |duration: Duration, negated: bool| {
            if negated != subtract {
                -duration
            } else {
                duration
            }
        };
        let to_duration = |interval: &Interval| {
            interval_to_duration(interval, false)
                .map_err(|e| locate(e, SqlLocationKind::Exact, interval_expr.span()))
        };
        // Arithmetic on the operands in their SQL order, which names the result.
        let arithmetic =
            |this: &Self, base: Expr, interval: Expr| match (subtract, interval_on_left) {
                (true, _) => this.convert_temporal_strings(&interval, &base) - interval,
                (false, false) => base + interval,
                (false, true) => interval + base,
            };

        if let Some((interval, negated)) = signed_interval(interval_expr) {
            let duration = signed(to_duration(interval)?, negated);
            let base = self.visit_expr(base)?;
            let base_dtype = self.typed_expr_dtype(&base)?;
            // A duration operand, or an operand of unknown type next to a parenthesized or
            // signed interval, takes plain arithmetic.
            let offset = match &base_dtype {
                Some(DataType::Duration(_)) => false,
                None => !interval_on_left && matches!(interval_expr, SQLExpr::Interval(_)),
                Some(_) => true,
            };
            if !offset {
                let interval = self.visit_expr(interval_expr)?;
                return Ok(Some(arithmetic(self, base, interval)));
            }
            let base = promote_date(base, base_dtype, &duration);
            let offset = offset_by(base, duration.to_string())?;
            return Ok(Some(if interval_on_left {
                offset.alias(get_literal_name())
            } else {
                offset
            }));
        }

        let Some((factor, interval, negated, factor_first)) = scaled_interval(interval_expr) else {
            unreachable!()
        };
        let duration = signed(to_duration(interval)?, negated);
        if duration.months() == 0 && duration.nanoseconds() == 0 {
            return Ok(None);
        }
        let base = self.visit_expr(base)?;
        let base_dtype = self.typed_expr_dtype(&base)?;
        let base = promote_date(base, base_dtype, &duration);
        if duration.months() == 0 {
            let product = self.visit_expr(interval_expr)?;
            return Ok(Some(arithmetic(self, base, product)));
        }
        let factor_expr = self.visit_expr(factor)?;
        let name = match (interval_on_left, factor_first) {
            (false, _) => None,
            (true, true) => {
                Some(expr_output_name(&factor_expr).unwrap_or_else(|_| get_literal_name()))
            },
            (true, false) => Some(get_literal_name()),
        };
        let n = match self.typed_expr_dtype(&factor_expr)? {
            Some(dtype)
                if dtype.is_integer()
                    || matches!(
                        dtype,
                        DataType::Null | DataType::Unknown(UnknownKind::Int(_))
                    ) =>
            {
                factor_expr.strict_cast(DataType::Int64)
            },
            _ => polars_bail!(
                SQLInterface: "an INTERVAL with years, quarters or months can only be multiplied by an integer; found {}",
                factor
            ),
        };
        // An offset string has one leading sign, so the parts are scaled by |n|.
        let (sign_if_n_negative, sign_otherwise) = if duration.negative() {
            ("", "-")
        } else {
            ("-", "")
        };
        let mut offset = vec![
            when(n.clone().lt(lit(0i64)))
                .then(lit(sign_if_n_negative))
                .otherwise(lit(sign_otherwise)),
        ];
        let n_abs = n.abs();
        for (count, unit) in [
            (duration.months(), "mo"),
            (duration.weeks(), "w"),
            (duration.days(), "d"),
            (duration.nanoseconds(), "ns"),
        ] {
            if count != 0 {
                offset.push((n_abs.clone() * lit(count)).cast(DataType::String));
                offset.push(lit(unit));
            }
        }
        let offset = base.dt().offset_by(concat_str(offset, "", false));
        Ok(Some(match name {
            Some(name) => offset.alias(name),
            None => offset,
        }))
    }

    /// The dtype of `expr`, with each subquery typed by its result.
    fn typed_expr_dtype(&mut self, expr: &Expr) -> PolarsResult<Option<DataType>> {
        let typed = self.ctx.with_typed_subqueries(expr)?;
        Ok(self.expr_dtype(&typed))
    }

    /// `date + n` / `date - n` shift the date by a whole number of days.
    fn date_day_offset(&self, lhs: &Expr, op: &SQLBinaryOperator, rhs: &Expr) -> Option<Expr> {
        let subtract = matches!(op, SQLBinaryOperator::Minus);
        let left_dtype = self.expr_dtype(lhs);
        let right_dtype = self.expr_dtype(rhs);
        let is_date = |dtype: &Option<DataType>| matches!(dtype, Some(DataType::Date));
        let is_int =
            |dtype: &Option<DataType>| dtype.as_ref().is_some_and(|dtype| dtype.is_integer());

        let (date, days) = if is_date(&left_dtype) && is_int(&right_dtype) {
            (lhs, rhs)
        } else if !subtract && is_date(&right_dtype) && is_int(&left_dtype) {
            (rhs, lhs)
        } else {
            return None;
        };
        let offset = duration(DurationArgs {
            days: days.clone(),
            ..Default::default()
        });
        Some(if subtract {
            date.clone() - offset
        } else {
            date.clone() + offset
        })
    }

    /// A Date compared with a timestamp literal, as a comparison of Dates with the
    /// output name of the original comparison. `None` for anything else.
    fn compare_date_with_timestamp(
        &self,
        lhs: &Expr,
        op: &SQLBinaryOperator,
        rhs: &Expr,
    ) -> Option<Expr> {
        let (date, op, timestamp, flipped) = if matches!(self.expr_dtype(lhs), Some(DataType::Date))
        {
            (lhs, op.clone(), rhs, false)
        } else if matches!(self.expr_dtype(rhs), Some(DataType::Date)) {
            (rhs, flip_comparison(op)?, lhs, true)
        } else {
            return None;
        };
        let Expr::Literal(LiteralValue::Scalar(scalar)) = timestamp else {
            return None;
        };
        let (timestamp, tu, zone) = match scalar.value() {
            AnyValue::Datetime(timestamp, tu, zone) => (*timestamp, *tu, *zone),
            AnyValue::DatetimeOwned(timestamp, tu, zone) => (*timestamp, *tu, zone.as_deref()),
            _ => return None,
        };
        if zone.is_some_and(|zone| *zone != TimeZone::UTC) {
            return None;
        }
        let (op, day) = date_bound(&op, timestamp, tu)?;
        let date = date.clone();
        let day = lit(Scalar::new(DataType::Date, AnyValue::Date(day)));
        let cmp = compare(date.clone(), &op, day)?;
        Some(if flipped {
            cmp.alias(get_literal_name())
        } else {
            cmp
        })
    }

    /// `lhs <op> rhs` for a comparison operator, with timestamps in one time zone.
    fn compare_values(
        &mut self,
        mut lhs: Expr,
        op: &SQLBinaryOperator,
        mut rhs: Expr,
    ) -> PolarsResult<Expr> {
        let compared = if align_operands(&mut lhs, &mut rhs, |e| self.typed_expr_dtype(e))? {
            sql_compare(lhs, op, rhs)
        } else {
            compare(lhs, op, rhs)
        };
        compared.ok_or_else(|| polars_err!(SQLInterface: "invalid comparison operator"))
    }

    /// Visit a SQL binary operator.
    ///
    /// e.g. "column + 1", "column1 <= column2"
    fn visit_binary_op(
        &mut self,
        left: &SQLExpr,
        op: &SQLBinaryOperator,
        right: &SQLExpr,
    ) -> PolarsResult<Expr> {
        if let Some(folded) = try_fold_decimal_arithmetic(left, op, right)? {
            return Ok(folded);
        }
        // "x ~~ y", "x !~~ y", "x ~~* y" and "x !~~* y" are LIKE and ILIKE.
        let like = match op {
            SQLBinaryOperator::PGLikeMatch => Some((false, false)),
            SQLBinaryOperator::PGNotLikeMatch => Some((true, false)),
            SQLBinaryOperator::PGILikeMatch => Some((false, true)),
            SQLBinaryOperator::PGNotILikeMatch => Some((true, true)),
            _ => None,
        };
        if let Some((negated, case_insensitive)) = like {
            let (expr, pattern) = (Box::new(left.clone()), Box::new(right.clone()));
            return self.visit_expr(&if case_insensitive {
                SQLExpr::ILike {
                    negated,
                    any: false,
                    expr,
                    pattern,
                    escape_char: None,
                }
            } else {
                SQLExpr::Like {
                    negated,
                    any: false,
                    expr,
                    pattern,
                    escape_char: None,
                }
            });
        }
        if let (Some((v1, negated1)), Some((v2, negated2))) =
            (signed_interval(left), signed_interval(right))
            && matches!(
                op,
                SQLBinaryOperator::Gt
                    | SQLBinaryOperator::Lt
                    | SQLBinaryOperator::GtEq
                    | SQLBinaryOperator::LtEq
                    | SQLBinaryOperator::NotEq
                    | SQLBinaryOperator::Eq
                    | SQLBinaryOperator::Spaceship
            )
        {
            // shortcut interval comparison evaluation (-> bool)
            let signed = |d: Duration, negated: bool| if negated { -d } else { d };
            let d1 = interval_to_duration(v1, false)
                .map_err(|e| locate(e, SqlLocationKind::Exact, left.span()))?;
            let d2 = interval_to_duration(v2, false)
                .map_err(|e| locate(e, SqlLocationKind::Exact, right.span()))?;
            let (d1, d2) = (signed(d1, negated1), signed(d2, negated2));
            // Months have no fixed length: they are ordered as 28 days, but equal intervals
            // have equal months.
            let sign = |d: &Duration| if d.negative() { -1 } else { 1 };
            let length = |d: &Duration| {
                ((d.months() as i128 * 28 + d.weeks() as i128 * 7 + d.days() as i128)
                    * NS_DAY as i128
                    + d.nanoseconds() as i128)
                    * sign(d)
            };
            let order = length(&d1).cmp(&length(&d2));
            let equal =
                d1.months() * sign(&d1) as i64 == d2.months() * sign(&d2) as i64 && order.is_eq();
            return match op {
                SQLBinaryOperator::Gt => Ok(lit(order.is_gt())),
                SQLBinaryOperator::Lt => Ok(lit(order.is_lt())),
                SQLBinaryOperator::GtEq => Ok(lit(order.is_ge())),
                SQLBinaryOperator::LtEq => Ok(lit(order.is_le())),
                SQLBinaryOperator::NotEq => Ok(lit(!equal)),
                _ => Ok(lit(equal)),
            };
        }
        if let Some(expr) = self.visit_interval_offset(left, op, right)? {
            return Ok(expr);
        }
        let (lhs, rhs) = (self.visit_expr(left)?, self.visit_expr(right)?);
        self.visit_binary_exprs(lhs, op, rhs)
    }

    /// [`Self::visit_binary_op`] once its operands are visited.
    fn visit_binary_exprs(
        &mut self,
        mut lhs: Expr,
        op: &SQLBinaryOperator,
        mut rhs: Expr,
    ) -> PolarsResult<Expr> {
        rhs = self.convert_temporal_strings_typed(&lhs, &rhs)?;
        if matches!(
            op,
            SQLBinaryOperator::Eq
                | SQLBinaryOperator::NotEq
                | SQLBinaryOperator::Spaceship
                | SQLBinaryOperator::Lt
                | SQLBinaryOperator::LtEq
                | SQLBinaryOperator::Gt
                | SQLBinaryOperator::GtEq
                | SQLBinaryOperator::Minus
        ) {
            lhs = self.convert_temporal_strings_typed(&rhs, &lhs)?;
        }
        // An operator with a decimal literal operand is resolved once the operand types are
        // known, so that the literal can take a float operand's type.
        let decimal_literal_operand =
            is_decimal_literal_valued(&lhs) || is_decimal_literal_valued(&rhs);
        if matches!(
            op,
            SQLBinaryOperator::Eq | SQLBinaryOperator::NotEq | SQLBinaryOperator::Spaceship
        ) {
            (lhs, rhs) = self.convert_int_literal_for_string(lhs, rhs);
        }

        if matches!(op, SQLBinaryOperator::Plus | SQLBinaryOperator::Minus)
            && let Some(expr) = self.date_day_offset(&lhs, op, &rhs)
        {
            return Ok(expr);
        }
        if matches!(
            op,
            SQLBinaryOperator::Gt
                | SQLBinaryOperator::GtEq
                | SQLBinaryOperator::Lt
                | SQLBinaryOperator::LtEq
                | SQLBinaryOperator::Eq
                | SQLBinaryOperator::NotEq
        ) && let Some(expr) = self.compare_date_with_timestamp(&lhs, op, &rhs)
        {
            return Ok(expr);
        }
        // So is one of operands that may be timestamps of different time zones.
        let resolved_later = decimal_literal_operand
            || (matches!(
                op,
                SQLBinaryOperator::Gt
                    | SQLBinaryOperator::GtEq
                    | SQLBinaryOperator::Lt
                    | SQLBinaryOperator::LtEq
                    | SQLBinaryOperator::Eq
                    | SQLBinaryOperator::NotEq
                    | SQLBinaryOperator::Spaceship
                    | SQLBinaryOperator::Minus
            ) && align_operands(&mut lhs, &mut rhs, |e| self.typed_expr_dtype(e))?);

        Ok(match op {
            // ----
            // Bitwise operators
            // ----
            SQLBinaryOperator::BitwiseAnd => lhs.and(rhs), // "x & y"
            SQLBinaryOperator::BitwiseOr => lhs.or(rhs),   // "x | y"
            SQLBinaryOperator::Xor => lhs.xor(rhs),        // "x XOR y"

            // ----
            // Comparison operators
            // ----
            SQLBinaryOperator::Eq if resolved_later => sql_binary(lhs, SqlBinaryOp::Eq, rhs),
            SQLBinaryOperator::Gt if resolved_later => sql_binary(lhs, SqlBinaryOp::Gt, rhs),
            SQLBinaryOperator::GtEq if resolved_later => sql_binary(lhs, SqlBinaryOp::GtEq, rhs),
            SQLBinaryOperator::Lt if resolved_later => sql_binary(lhs, SqlBinaryOp::Lt, rhs),
            SQLBinaryOperator::LtEq if resolved_later => sql_binary(lhs, SqlBinaryOp::LtEq, rhs),
            SQLBinaryOperator::NotEq if resolved_later => {
                sql_binary(lhs, SqlBinaryOp::Eq, rhs).not()
            },
            SQLBinaryOperator::Spaceship if resolved_later => {
                sql_binary(lhs, SqlBinaryOp::EqMissing, rhs)
            },
            SQLBinaryOperator::Eq => lhs.eq(rhs), // "x = y"
            SQLBinaryOperator::Gt => lhs.gt(rhs), // "x > y"
            SQLBinaryOperator::GtEq => lhs.gt_eq(rhs), // "x >= y"
            SQLBinaryOperator::Lt => lhs.lt(rhs), // "x < y"
            SQLBinaryOperator::LtEq => lhs.lt_eq(rhs), // "x <= y"
            SQLBinaryOperator::NotEq => lhs.eq(rhs).not(), // "x != y"
            SQLBinaryOperator::Spaceship => lhs.eq_missing(rhs), // "x <=> y"

            // ----
            // Logical operators
            // ----
            SQLBinaryOperator::And => lhs.and(rhs), // "x AND y"
            SQLBinaryOperator::Or => lhs.or(rhs),   // "x OR y"

            // ----
            // Mathematical operators
            // ----
            SQLBinaryOperator::Divide => sql_binary(lhs, SqlBinaryOp::Div, rhs), // "x / y"
            SQLBinaryOperator::DuckIntegerDivide => sql_binary(lhs, SqlBinaryOp::IntDiv, rhs), // "x // y"
            SQLBinaryOperator::Minus if resolved_later => sql_binary(lhs, SqlBinaryOp::Minus, rhs),
            SQLBinaryOperator::Minus => lhs - rhs, // "x - y"
            SQLBinaryOperator::Modulo => sql_binary(lhs, SqlBinaryOp::Rem, rhs), // "x % y"
            SQLBinaryOperator::Multiply => sql_binary(lhs, SqlBinaryOp::Mul, rhs), // "x * y"
            SQLBinaryOperator::Plus if resolved_later => sql_binary(lhs, SqlBinaryOp::Plus, rhs),
            SQLBinaryOperator::Plus => lhs + rhs, // "x + y"

            // ----
            // Regular expression operators
            // ----
            SQLBinaryOperator::PGRegexMatch => match rhs {
                // "x ~ y"
                Expr::Literal(ref lv) if lv.extract_str().is_some() => {
                    lhs.str().contains(rhs, true)
                },
                _ => polars_bail!(SQLSyntax: "invalid pattern for '~' operator: {:?}", rhs),
            },
            SQLBinaryOperator::PGRegexNotMatch => match rhs {
                // "x !~ y"
                Expr::Literal(ref lv) if lv.extract_str().is_some() => {
                    lhs.str().contains(rhs, true).not()
                },
                _ => polars_bail!(SQLSyntax: "invalid pattern for '!~' operator: {:?}", rhs),
            },
            SQLBinaryOperator::PGRegexIMatch => match rhs {
                // "x ~* y"
                Expr::Literal(ref lv) if lv.extract_str().is_some() => {
                    let pat = lv.extract_str().unwrap();
                    lhs.str().contains(lit(format!("(?i){pat}")), true)
                },
                _ => polars_bail!(SQLSyntax: "invalid pattern for '~*' operator: {:?}", rhs),
            },
            SQLBinaryOperator::PGRegexNotIMatch => match rhs {
                // "x !~* y"
                Expr::Literal(ref lv) if lv.extract_str().is_some() => {
                    let pat = lv.extract_str().unwrap();
                    lhs.str().contains(lit(format!("(?i){pat}")), true).not()
                },
                _ => {
                    polars_bail!(SQLSyntax: "invalid pattern for '!~*' operator: {:?}", rhs)
                },
            },
            // ----
            // String operators
            // ----
            SQLBinaryOperator::PGStartsWith => lhs.str().starts_with(rhs), // "x ^@ y"
            SQLBinaryOperator::StringConcat => {
                // "x || y"
                lhs.cast(DataType::String) + rhs.cast(DataType::String)
            },
            // ----
            // Nested (JSON) field access operators
            // ----
            SQLBinaryOperator::Arrow | SQLBinaryOperator::LongArrow => {
                // "x -> y", "x ->> y"
                #[cfg(feature = "json")]
                if let Some(e) = self.json_text_access(&lhs, &rhs, false)? {
                    return Ok(e);
                }
                match rhs {
                    Expr::Literal(lv) if lv.extract_str().is_some() => {
                        let path = lv.extract_str().unwrap();
                        let mut expr = self.struct_field_access_expr(&lhs, path, false)?;
                        if let SQLBinaryOperator::LongArrow = op {
                            expr = expr.cast(DataType::String);
                        }
                        expr
                    },
                    Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(idx))) => {
                        let mut expr =
                            self.struct_field_access_expr(&lhs, &idx.to_string(), true)?;
                        if let SQLBinaryOperator::LongArrow = op {
                            expr = expr.cast(DataType::String);
                        }
                        expr
                    },
                    _ => {
                        polars_bail!(SQLSyntax: "invalid json/struct path-extract definition: {:?}", rhs)
                    },
                }
            },
            SQLBinaryOperator::HashArrow | SQLBinaryOperator::HashLongArrow => {
                // "x #> y", "x #>> y"
                #[cfg(feature = "json")]
                if let Some(e) = self.json_text_access(&lhs, &rhs, true)? {
                    return Ok(e);
                }
                match rhs {
                    Expr::Literal(lv) if lv.extract_str().is_some() => {
                        let path = lv.extract_str().unwrap();
                        let mut expr = self.struct_field_access_expr(&lhs, path, true)?;
                        if let SQLBinaryOperator::HashLongArrow = op {
                            expr = expr.cast(DataType::String);
                        }
                        expr
                    },
                    _ => {
                        polars_bail!(SQLSyntax: "invalid json/struct path-extract definition: {:?}", rhs)
                    },
                }
            },
            other => {
                polars_bail!(SQLInterface: "operator `{}` is not currently supported", other)
            },
        })
    }

    /// Visit a SQL unary operator.
    ///
    /// e.g. +column or -column
    fn visit_unary_op(&mut self, op: &SQLUnaryOperator, expr: &SQLExpr) -> PolarsResult<Expr> {
        let mut operand = expr;
        while let SQLExpr::Nested(e)
        | SQLExpr::UnaryOp {
            op: SQLUnaryOperator::Plus,
            expr: e,
        } = operand
        {
            operand = e;
        }
        if let (
            SQLUnaryOperator::Minus,
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::Placeholder(p),
                ..
            }),
        ) = (op, operand)
        {
            return Ok(param_lit(negate_param(self.ctx.param(p)?.value(), p)?));
        }
        if let (SQLUnaryOperator::Minus, Some((interval, negated))) = (op, signed_interval(operand))
        {
            let duration = interval_to_duration(interval, true)?;
            return Ok(lit(if negated { duration } else { -duration }));
        }
        let expr = self.visit_expr(expr)?;
        Ok(match (op, expr.clone()) {
            // simplify the parse tree by special-casing common unary +/- ops
            (SQLUnaryOperator::Plus, Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n)))) => {
                lit(n)
            },
            (
                SQLUnaryOperator::Plus,
                Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(n))),
            ) => lit(n),
            (
                SQLUnaryOperator::Minus,
                Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))),
            ) => lit(-n),
            (
                SQLUnaryOperator::Minus,
                Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(n))),
            ) => lit(-n),
            (SQLUnaryOperator::Plus, _) if decimal_literal(&expr).is_some() => expr,
            (SQLUnaryOperator::Minus, _) if let Some((v, p, s)) = decimal_literal(&expr) => {
                decimal_lit((-v, p, s))
            },
            // general case
            (SQLUnaryOperator::Plus, _) => lit(0) + expr,
            (SQLUnaryOperator::Minus, _) => lit(0) - expr,
            (SQLUnaryOperator::Not, _) => match &expr {
                Expr::Column(name)
                    if self
                        .active_schema
                        .and_then(|schema| schema.get(name))
                        .is_some_and(|dtype| matches!(dtype, DataType::Boolean)) =>
                {
                    // if already boolean, can operate bitwise
                    expr.not()
                },
                // otherwise SQL "NOT" expects logical, not bitwise, behaviour (eg: on integers)
                _ => expr.strict_cast(DataType::Boolean).not(),
            },
            other => polars_bail!(SQLInterface: "unary operator `{}` is not supported", other.0),
        })
    }

    /// Visit a SQL function.
    ///
    /// e.g. SUM(column) or COUNT(*)
    ///
    /// See [SQLFunctionVisitor] for more details
    fn visit_function(&mut self, function: &SQLFunction) -> PolarsResult<Expr> {
        polars_ensure!(
            self.ctx.lambda_depth == 0 || function.over.is_none(),
            SQLInterface: "window functions are not supported in a lambda"
        );
        let window = match &function.over {
            Some(window) => Some(self.ctx.resolve_window(window)?),
            None => None,
        };
        let is_window = window.is_some();
        let in_window = self.ctx.group_scope.in_window;
        self.ctx.group_scope.in_window |= is_window;
        let stripped;
        let (function, order_by) = match split_aggregate_order_by(function, self.ctx) {
            Some((function, order_by)) => {
                stripped = function;
                (&stripped, order_by)
            },
            None => (function, vec![]),
        };
        let mut visitor = SQLFunctionVisitor {
            func: function,
            ctx: self.ctx,
            active_schema: self.active_schema,
            filter: None,
            window,
            reads_rows: false,
            string_input: false,
            value_order: None,
        };
        let expr = visitor.visit_function(&order_by);
        self.ctx.group_scope.in_window = in_window;
        let expr = expr?;

        polars_ensure!(
            self.ctx.lambda_depth == 0
                || !PolarsSQLFunctions::is_aggregate_call(function, self.ctx, &expr)?,
            SQLInterface: "aggregate functions are not supported in a lambda"
        );
        if !is_window
            && (in_window || self.ctx.group_scope.mark_aggregates)
            && let Some(over_no_rows) =
                PolarsSQLFunctions::aggregate_call_over_no_rows(function, self.ctx, &expr)?
        {
            polars_ensure!(
                !has_marked_aggregate(&expr),
                SQLSyntax: "aggregate function calls cannot be nested"
            );
            return Ok(mark_aggregate(expr, over_no_rows));
        }
        Ok(expr)
    }

    /// Visit a SQL `ALL` expression.
    ///
    /// e.g. `a > ALL(y)`
    fn visit_all(
        &mut self,
        left: &SQLExpr,
        compare_op: &SQLBinaryOperator,
        right: &SQLExpr,
    ) -> PolarsResult<Expr> {
        quantified_subquery_unsupported(self.ctx, compare_op, right)?;
        if let SQLExpr::Subquery(subquery) = right {
            // `x > ALL (S)` is `NOT (x <= ANY (S))`.
            let any_op = match compare_op {
                SQLBinaryOperator::Gt => SQLBinaryOperator::LtEq,
                SQLBinaryOperator::Lt => SQLBinaryOperator::GtEq,
                SQLBinaryOperator::GtEq => SQLBinaryOperator::Lt,
                SQLBinaryOperator::LtEq => SQLBinaryOperator::Gt,
                SQLBinaryOperator::Eq => SQLBinaryOperator::NotEq,
                SQLBinaryOperator::NotEq => SQLBinaryOperator::Eq,
                _ => polars_bail!(SQLInterface: "invalid comparison operator"),
            };
            return Ok(self.visit_any_subquery(left, &any_op, subquery)?.not());
        }
        let left = self.visit_expr(left)?;
        let right = self.visit_expr(right)?;

        match compare_op {
            SQLBinaryOperator::Gt | SQLBinaryOperator::GtEq => {
                self.compare_values(left, compare_op, right.max())
            },
            SQLBinaryOperator::Lt | SQLBinaryOperator::LtEq => {
                self.compare_values(left, compare_op, right.min())
            },
            SQLBinaryOperator::Eq => polars_bail!(SQLSyntax: "ALL cannot be used with ="),
            SQLBinaryOperator::NotEq => polars_bail!(SQLSyntax: "ALL cannot be used with !="),
            _ => polars_bail!(SQLInterface: "invalid comparison operator"),
        }
    }

    /// Visit a SQL `ANY` expression.
    ///
    /// e.g. `a != ANY(y)`
    fn visit_any(
        &mut self,
        left: &SQLExpr,
        compare_op: &SQLBinaryOperator,
        right: &SQLExpr,
    ) -> PolarsResult<Expr> {
        quantified_subquery_unsupported(self.ctx, compare_op, right)?;
        if let SQLExpr::Subquery(subquery) = right {
            return self.visit_any_subquery(left, compare_op, subquery);
        }
        let left = self.visit_expr(left)?;
        let right = self.visit_expr(right)?;

        match compare_op {
            SQLBinaryOperator::Gt | SQLBinaryOperator::GtEq => {
                self.compare_values(left, compare_op, right.min())
            },
            SQLBinaryOperator::Lt | SQLBinaryOperator::LtEq => {
                self.compare_values(left, compare_op, right.max())
            },
            SQLBinaryOperator::Eq => Ok(sql_is_in(left, right)),
            SQLBinaryOperator::NotEq => Ok(sql_is_in(left, right).not()),
            _ => polars_bail!(SQLInterface: "invalid comparison operator"),
        }
    }

    /// Visit `left <op> ANY (subquery)`: true if the comparison holds for a value of the
    /// subquery, false if it holds for none, and null if that depends on a null.
    fn visit_any_subquery(
        &mut self,
        left: &SQLExpr,
        compare_op: &SQLBinaryOperator,
        subquery: &Subquery,
    ) -> PolarsResult<Expr> {
        if *compare_op == SQLBinaryOperator::Eq {
            return self.visit_in_subquery(left, subquery, false);
        }
        let mut lf = self.execute_subquery(subquery)?;
        let schema = self.ctx.get_frame_schema(&mut lf)?;
        polars_ensure!(schema.len() == 1, SQLSyntax: "SQL subquery returns more than one column");
        let mut values_dtype = schema.get_at_index(0).unwrap().1.clone();
        let mut left = self.visit_expr(left)?;
        let typed_left = self.ctx.with_typed_subqueries(&left)?;
        let mut left_dtype = self
            .expr_dtype(&typed_left)
            .filter(|dtype| dtype.is_known());

        // The comparison casts keep the order of the values, except as handled here.
        let mut values = first().as_expr();
        if let Some(dtype) = &left_dtype
            && let Some((left_to, values_to)) =
                align_operand_time_zones(dtype, &values_dtype, false, false)
        {
            left = cast_time_zone(left, dtype, &left_to);
            values = cast_time_zone(values, &values_dtype, &values_to);
            (left_dtype, values_dtype) = (Some(left_to), values_to);
        }
        if let Some(dtype) = &left_dtype {
            if dtype.is_enum()
                && values_dtype.is_string()
                && *compare_op != SQLBinaryOperator::NotEq
            {
                // A string orders with an Enum in the order of the Enum.
                values = values.strict_cast(dtype.clone());
            } else if (dtype.is_integer() && values_dtype.is_integer())
                || (dtype.is_datetime() && values_dtype.is_date())
            {
                // The comparison casts the values to this type, and those out of its range
                // compare as null.
                if let Ok(supertype) = try_get_supertype(dtype, &values_dtype) {
                    values = values.cast(supertype);
                }
            }
        }
        let mut fields = vec![
            values.clone().null_count().gt(lit(0)).alias("has_null"),
            values.clone().len().eq(lit(0)).alias("is_empty"),
        ];
        let compare_nested = *compare_op == SQLBinaryOperator::NotEq && values_dtype.is_nested();
        if compare_nested {
            // Values that differ can be equal once cast to the type of the other side.
            polars_ensure!(
                left_dtype.as_ref() == Some(&values_dtype),
                SQLInterface: "ANY/ALL equality on nested values of different types is not supported; found {} and {}",
                left_dtype.map_or_else(|| "an unknown type".to_string(), |dtype| dtype.to_string()),
                values_dtype
            );
            let non_null = values.drop_nulls();
            fields.push(non_null.clone().n_unique().gt(lit(1)).alias("has_other"));
            fields.push(non_null.first().alias("value"));
        } else {
            // NaN is the largest value.
            fields.push(values.clone().min().alias("min"));
            fields.push(values.nan_max().alias("max"));
        }
        let summary = reduced_subquery(lf, as_struct(fields));
        let Expr::SubPlan(_, cols) = &summary else {
            unreachable!("a subquery must lower to a SubPlan");
        };
        let name = cols[0].0.clone();
        let field = |field: &str| col(name.clone()).first().struct_().field_by_name(field);

        let compare_field = |name: &str| {
            let compare = match left_dtype {
                Some(_) => compare,
                None => sql_compare,
            };
            compare(left.clone(), compare_op, field(name)).unwrap()
        };
        // Whether the comparison holds for a value that is not null.
        let holds = match compare_op {
            SQLBinaryOperator::Gt | SQLBinaryOperator::GtEq => compare_field("min"),
            SQLBinaryOperator::Lt | SQLBinaryOperator::LtEq => compare_field("max"),
            SQLBinaryOperator::NotEq if compare_nested => {
                let has_other = field("has_other").and(left.clone().is_not_null());
                left.neq(field("value")).or(has_other)
            },
            SQLBinaryOperator::NotEq => compare_field("min").or(compare_field("max")),
            _ => polars_bail!(SQLInterface: "invalid comparison operator"),
        };
        Ok(when(summary.struct_().field_by_name("is_empty"))
            .then(lit(false))
            .otherwise(holds.or(field("has_null").and(sql_unknown()))))
    }

    /// Fallback for `[NOT] IN (e1, e2, ...)` when the element list contains
    /// one or more non-literal expressions (eg: column references or arithmetic).
    ///
    /// Builds `expr = e1 OR expr = e2 OR ...` (negated with a trailing `NOT`, if
    /// applicable), which carries SQL's three-valued logic: `1 IN (2, NULL)` is
    /// unknown, not FALSE.
    fn visit_in_list_fallback(
        &mut self,
        expr: Expr,
        list: &[SQLExpr],
        negated: bool,
    ) -> PolarsResult<Expr> {
        polars_ensure!(!list.is_empty(), SQLSyntax: "IN list must not be empty");
        let mut elements = list.iter();
        let first = self.visit_expr(elements.next().unwrap())?;
        let mut membership =
            self.visit_binary_exprs(expr.clone(), &SQLBinaryOperator::Eq, first)?;
        for e in elements {
            let e = self.visit_expr(e)?;
            membership =
                membership.or(self.visit_binary_exprs(expr.clone(), &SQLBinaryOperator::Eq, e)?);
        }
        Ok(if negated {
            membership.not()
        } else {
            membership
        })
    }

    /// Handle implicit temporal strings, eg: "dt IN ('2024-04-30','2024-05-01')", and
    /// integer literals tested against a String expression, eg: "str IN (13, 31)".
    /// `None` if the strings are compared with a date/time value but not all of them
    /// read as one: compared one by one, such a string raises as in `=`.
    fn cast_array_elements_for(
        &mut self,
        elems: Series,
        dtype_expr_match: Option<&Expr>,
    ) -> PolarsResult<Option<Series>> {
        let target = match dtype_expr_match {
            Some(expr) => self.typed_cast_or_expr_dtype(expr)?,
            None => None,
        };
        if let Some(dtype) = &target {
            if elems.dtype() == &DataType::String
                && matches!(
                    dtype,
                    DataType::Date | DataType::Time | DataType::Datetime(_, _)
                )
            {
                let read = cast_literal_series(&elems, dtype, true)?;
                return Ok((read.null_count() == elems.null_count()).then_some(read));
            }
        }
        if elems.dtype().is_integer() && target == Some(DataType::String) {
            return elems.cast(&DataType::String).map(Some);
        }
        Ok(Some(elems))
    }

    /// Visit a SQL `ARRAY` list (including `IN` values).
    fn visit_array_expr(
        &mut self,
        elements: &[SQLExpr],
        result_as_element: bool,
        dtype_expr_match: Option<&Expr>,
    ) -> PolarsResult<Expr> {
        let elems = self.array_expr_to_series(elements, true)?;
        let elems = match self.cast_array_elements_for(elems.clone(), dtype_expr_match)? {
            Some(cast) => cast,
            None => elems,
        };

        // if we are parsing the list as an element in a series, the result is one
        // (scalar) list value; otherwise, return the series as-is.
        Ok(if result_as_element {
            let name = elems.name().clone();
            let dtype = DataType::List(Box::new(elems.dtype().clone()));
            lit(Scalar::new(dtype, AnyValue::List(elems))).alias(name)
        } else {
            lit(elems)
        })
    }

    /// Visit a struct literal, e.g. `{'a': 1, 'b': x}`.
    fn visit_struct_literal(&mut self, fields: &[DictionaryField]) -> PolarsResult<Expr> {
        polars_ensure!(!fields.is_empty(), SQLSyntax: "a struct literal needs at least one field");
        let mut names = PlHashSet::with_capacity(fields.len());
        let mut values = Vec::with_capacity(fields.len());
        for field in fields {
            let name = field.key.value.as_str();
            polars_ensure!(
                names.insert(name),
                SQLInterface: "struct literal has a duplicate field name '{}'", name
            );
            values.push(self.visit_literal_entry(&field.value)?);
        }
        // built from literals: one literal, which VALUES takes
        if let Some(values) = values.iter().map(literal_value).collect::<Option<Vec<_>>>() {
            let (dtypes, values): (Vec<_>, Vec<_>) = values.into_iter().unzip();
            let fields = Arc::new(Schema::from_iter_check_duplicate_fields(
                fields
                    .iter()
                    .zip(dtypes)
                    .map(|(field, dtype)| Field::new(field.key.value.as_str().into(), dtype)),
            )?);
            let dtype = DataType::Struct(fields.clone());
            return Ok(lit(Scalar::new(
                dtype,
                AnyValue::StructOwned(Box::new((values, fields))),
            )));
        }
        let name = entry_name(&values[0]);
        let expr = as_struct(
            values
                .into_iter()
                .zip(fields)
                .map(|(value, field)| value.alias(field.key.value.as_str()))
                .collect(),
        );
        Ok(named(expr, name))
    }

    /// Visit a map literal, e.g. `MAP {'k': 1, 'j': x}`, cast to `target` (a `Map` type)
    /// if given. Keys cast strictly, as a key cannot be NULL; values per `cast_kind`.
    #[cfg(feature = "dtype-map")]
    fn visit_map_literal(
        &mut self,
        entries: &[MapEntry],
        target: Option<(&DataType, &CastKind)>,
    ) -> PolarsResult<Expr> {
        if entries.is_empty() {
            let Some((dtype, _)) = target else {
                polars_bail!(
                    SQLInterface: "an empty map literal has no type; give it one with CAST(MAP {{}} AS MAP(<key type>, <value type>))"
                )
            };
            let entries = Series::new_empty(PlSmallStr::EMPTY, &dtype.map_entries_dtype().unwrap());
            return Ok(lit(Scalar::new(dtype.clone(), AnyValue::Map(entries))));
        }
        let target = target.map(|(dtype, cast_kind)| (dtype.as_map().unwrap(), cast_kind));
        let mut keys = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        for entry in entries {
            let key = self.visit_literal_entry(&entry.key)?;
            polars_ensure!(
                !literal_value(&key).is_some_and(|(_, value)| value.is_null()),
                SQLInterface: "map keys cannot be NULL"
            );
            let value = match (target, strip_parentheses(&entry.value)) {
                // a nested map literal takes its type from the target as well
                (Some(((_, value_dtype), cast_kind)), SQLExpr::Map(inner))
                    if value_dtype.is_map() =>
                {
                    self.visit_map_literal(&inner.entries, Some((value_dtype, cast_kind)))?
                },
                (Some(((_, value_dtype), cast_kind)), _) => {
                    let value = self.visit_literal_entry(&entry.value)?;
                    self.cast_entry(value, value_dtype, cast_kind)?
                },
                (None, _) => self.visit_literal_entry(&entry.value)?,
            };
            keys.push(match target {
                Some(((key_dtype, _), _)) => self.cast_entry(key, key_dtype, &CastKind::Cast)?,
                None => self.materialized_key(key),
            });
            values.push(value);
        }
        let resolved_later = target.is_none()
            && (align_values(&mut keys, |e| self.typed_expr_dtype(e))?
                | align_values(&mut values, |e| self.typed_expr_dtype(e))?);
        // built from literals: one literal, which VALUES takes
        if let (Some(keys), Some(values)) = (
            keys.iter().map(literal_value).collect::<Option<Vec<_>>>(),
            values.iter().map(literal_value).collect::<Option<Vec<_>>>(),
        ) {
            let keys = series_of_literals("key", keys)?;
            let values = series_of_literals("value", values)?;
            ensure_unique_keys(&keys)?;
            let dtype = DataType::Map(
                Box::new(keys.dtype().clone()),
                Box::new(values.dtype().clone()),
            );
            let entries =
                StructChunked::from_series(PlSmallStr::EMPTY, keys.len(), [keys, values].iter())?;
            return Ok(lit(Scalar::new(
                dtype,
                AnyValue::Map(entries.into_series()),
            )));
        }
        let name = entry_name(&keys[0]);
        let constant_keys: Vec<_> = keys.iter().filter_map(literal_value).collect();
        let entries: Vec<Expr> = keys
            .into_iter()
            .zip(values)
            .map(|(key, value)| as_struct(vec![key.alias("key"), value.alias("value")]))
            .collect();
        let list = if resolved_later {
            Expr::n_ary(FunctionExpr::Sql(SqlFunction::List), entries)
        } else {
            concat_list(entries)?
        };
        // constant keys among computed ones compare in the type of all keys, when known
        if constant_keys.len() > 1
            && let Some(DataType::List(entry)) = self.expr_dtype(&list)
            && let DataType::Struct(fields) = entry.as_ref()
        {
            // each converted from its own type, as the map converts it
            let mut keys = Series::new_empty("key".into(), fields.field_at(0).unwrap().dtype());
            for (dtype, value) in constant_keys {
                let key = Series::from_any_values_and_dtype("key".into(), &[value], &dtype, true)?;
                keys.append(&key.strict_cast(fields.field_at(0).unwrap().dtype())?)?;
            }
            ensure_unique_keys(&keys)?;
        }
        Ok(named(list.list().to_map(), name))
    }

    #[cfg(not(feature = "dtype-map"))]
    fn visit_map_literal(
        &mut self,
        _entries: &[MapEntry],
        _target: Option<(&DataType, &CastKind)>,
    ) -> PolarsResult<Expr> {
        polars_bail!(SQLInterface: "MAP requires the `dtype-map` feature")
    }

    /// Visit an entry of a struct or map literal, evaluating it if it is built from literals.
    fn visit_literal_entry(&mut self, entry: &SQLExpr) -> PolarsResult<Expr> {
        let expr = self.visit_expr(entry)?;
        if !is_literal(&expr) && is_constant(&expr) {
            fold_scalar(expr)
        } else {
            Ok(expr)
        }
    }

    /// A map literal's entry cast as SQL casts, evaluated if it is a literal.
    #[cfg(feature = "dtype-map")]
    fn cast_entry(
        &mut self,
        entry: Expr,
        dtype: &DataType,
        cast_kind: &CastKind,
    ) -> PolarsResult<Expr> {
        let constant = is_literal(&entry);
        let cast = self.cast_to(entry, dtype.clone(), cast_kind)?;
        if constant {
            fold_scalar(cast)
        } else {
            Ok(cast)
        }
    }

    /// A map key with a concrete type, as a map needs: a literal takes its own (`1` is
    /// `Int32`), a computed dynamic one the widest of its kind.
    #[cfg(feature = "dtype-map")]
    fn materialized_key(&self, key: Expr) -> Expr {
        if let Expr::Literal(lv) = key {
            return Expr::Literal(lv.materialize());
        }
        match self.expr_dtype(&key) {
            Some(DataType::Unknown(UnknownKind::Int(_))) => key.strict_cast(DataType::Int64),
            Some(DataType::Unknown(UnknownKind::Float)) => key.strict_cast(DataType::Float64),
            _ => key,
        }
    }

    /// Visit a SQL `CAST` or `TRY_CAST` expression.
    ///
    /// e.g. `CAST(col AS INT)`, `col::int4`, or `TRY_CAST(col AS VARCHAR)`,
    fn visit_cast(
        &mut self,
        expr: &SQLExpr,
        dtype: &SQLDataType,
        format: &Option<CastFormat>,
        cast_kind: &CastKind,
    ) -> PolarsResult<Expr> {
        if format.is_some() {
            return Err(
                polars_err!(SQLInterface: "use of FORMAT is not currently supported in CAST"),
            );
        }
        // a map literal casts its entries, as Polars cannot cast map keys
        #[cfg(feature = "dtype-map")]
        if let SQLExpr::Map(map) = strip_parentheses(expr) {
            let target = map_sql_dtype_to_polars(dtype)?;
            if target.is_map() {
                return self.visit_map_literal(&map.entries, Some((&target, cast_kind)));
            }
        }
        let expr = self.visit_expr(expr)?;

        // A JSON value is its text, which the JSON operators read.
        #[cfg(feature = "json")]
        if dtype == &SQLDataType::JSON {
            let typed = self.ctx.with_typed_subqueries(&expr)?;
            let dtype = self.expr_dtype(&typed);
            if matches!(dtype, None | Some(DataType::String)) {
                // TRY_CAST would need to check that the text is JSON.
                polars_ensure!(
                    matches!(cast_kind, CastKind::Cast | CastKind::DoubleColon),
                    SQLInterface: "only CAST of text to JSON is supported"
                );
            }
            return Ok(match dtype {
                None | Some(DataType::String) => expr.cast(DataType::String),
                Some(dtype) if dtype.is_float() => {
                    let text = expr.cast(DataType::String);
                    when(text.clone().eq(lit("inf")))
                        .then(lit("Infinity"))
                        .when(text.clone().eq(lit("-inf")))
                        .then(lit("-Infinity"))
                        .otherwise(text)
                },
                Some(dtype @ DataType::Struct(_)) => {
                    polars_ensure!(
                        !dtype.satisfies_recursive(|dt| dt.is_binary() || dt.is_object()),
                        SQLInterface: "cannot cast {} to JSON", sql_type_name(&dtype)
                    );
                    when(expr.clone().is_not_null())
                        .then(expr.struct_().json_encode())
                        .otherwise(lit(NULL))
                },
                Some(dtype)
                    if dtype.is_null() || dtype.is_bool() || dtype.is_primitive_numeric() =>
                {
                    expr.cast(DataType::String)
                },
                Some(dtype) => polars_bail!(
                    SQLInterface: "cannot cast {} to JSON", sql_type_name(&dtype)
                ),
            });
        }
        self.cast_to(expr, map_sql_dtype_to_polars(dtype)?, cast_kind)
    }

    /// `expr` cast to `polars_type` as SQL casts: a string parses into a temporal type, and
    /// only a nested value casts to a nested type.
    fn cast_to(
        &mut self,
        expr: Expr,
        polars_type: DataType,
        cast_kind: &CastKind,
    ) -> PolarsResult<Expr> {
        if nested_target_name(&polars_type).is_some() {
            // A scalar subquery only gets a type from its plan, and a window has the type of its
            // function (`OVER ()` partitions by a column that isn't in the schema).
            let typed = self
                .ctx
                .with_typed_subqueries(&expr)?
                .map_expr(|e| match e {
                    Expr::Over { function, .. } => Arc::unwrap_or_clone(function),
                    e => e,
                });
            if let Some(source) = self.cast_or_expr_dtype(&typed) {
                let kind = match cast_kind {
                    CastKind::TryCast => "TRY_CAST",
                    CastKind::SafeCast => "SAFE_CAST",
                    CastKind::Cast | CastKind::DoubleColon => "CAST",
                };
                ensure_nested_cast_source(kind, &polars_type, &source)?;
            }
        }
        let strict = !is_try_cast(cast_kind);

        if strict
            && let Expr::Literal(lv) = &expr
            && let Some(value) = lv.extract_str()
            && !cast_reads(value, &polars_type)
        {
            polars_bail!(
                InvalidOperation:
                "cannot cast '{}' to {}: a cast reads a date with the year first, as in \
                '2024-03-05'. Read another layout with a format, as in STRPTIME(s, '%d/%m/%Y').",
                value,
                sql_type_name(&polars_type)
            );
        }

        // `CAST(<string> AS DATE/TIME/TIMESTAMP)` parses rather than casts
        if matches!(
            polars_type,
            DataType::Date | DataType::Time | DataType::Datetime(_, _)
        ) && self.expr_dtype(&expr) == Some(DataType::String)
            && let Some(parsed) = string_to_temporal(expr.clone(), &polars_type, strict)
        {
            return Ok(parsed);
        }
        let expr = round_for_cast(expr, &polars_type, strict);
        Ok(if strict {
            expr.strict_cast(polars_type)
        } else {
            expr.cast(polars_type)
        })
    }

    fn convert_int_literal_for_string(&self, lhs: Expr, rhs: Expr) -> (Expr, Expr) {
        let is_string = |e: &Expr| self.expr_dtype(e) == Some(DataType::String);
        convert_int_literal_for_string(lhs, rhs, is_string, is_string)
    }

    /// Visit a SQL literal.
    ///
    /// e.g. 1, 'foo', 1.0, NULL
    ///
    /// See [SQLValue] and [LiteralValue] for more details
    fn visit_literal(&self, value: &SQLValue) -> PolarsResult<Expr> {
        // note: double-quoted strings will be parsed as identifiers, not literals
        Ok(match value {
            SQLValue::Boolean(b) => lit(*b),
            SQLValue::DollarQuotedString(s) => lit(s.value.clone()),
            #[cfg(feature = "binary_encoding")]
            SQLValue::HexStringLiteral(x) => {
                if x.len() % 2 != 0 {
                    polars_bail!(SQLSyntax: "hex string literal must have an even number of digits; found '{}'", x)
                };
                lit(hex::decode(x.clone())
                    .map_err(|_| polars_err!(SQLSyntax: "invalid hex string literal: '{}'", x))?)
            },
            SQLValue::Null => Expr::Literal(LiteralValue::untyped_null()),
            SQLValue::Number(s, _) => match parse_numeric_literal(s, false)? {
                AnyValue::Int64(value) => lit(value),
                AnyValue::Float64(value) => lit(value),
                AnyValue::Decimal(value, precision, scale) => {
                    decimal_lit((value, precision, scale))
                },
                _ => unreachable!(),
            },
            SQLValue::SingleQuotedByteStringLiteral(b) => {
                // note: for PostgreSQL this represents a BIT string literal (eg: b'10101') not a BYTE string
                // literal (see https://www.postgresql.org/docs/current/datatype-bit.html), but sqlparser-rs
                // patterned the token name after BigQuery (where b'str' really IS a byte string)
                bitstring_to_bytes_literal(b)?
            },
            SQLValue::SingleQuotedString(s) => lit(s.clone()),
            SQLValue::Placeholder(p) if let Some(depth) = element_depth(p) => {
                lambda_element(depth, self.ctx.lambda_depth)?
            },
            SQLValue::Placeholder(p) => match self.ctx.param(p)? {
                // The value doesn't tell the dtype of a null.
                param if param.is_null() => param.clone().lit(),
                param => param_lit(param.value().clone().into_static()),
            },
            other => {
                polars_bail!(SQLInterface: "value `{}` is not a supported literal type", other)
            },
        })
    }

    /// Visit a SQL literal (like [visit_literal]), but return AnyValue instead of Expr.
    fn visit_any_value(
        &self,
        value: &SQLValue,
        op: Option<&SQLUnaryOperator>,
    ) -> PolarsResult<AnyValue<'_>> {
        polars_ensure!(
            op.is_none()
                || matches!(
                    value,
                    SQLValue::Number(..) | SQLValue::Null | SQLValue::Placeholder(_)
                ),
            SQLInterface: "unary operator `{}` is not supported for the value `{}`", op.unwrap(), value
        );
        Ok(match value {
            SQLValue::Boolean(b) => AnyValue::Boolean(*b),
            SQLValue::DollarQuotedString(s) => AnyValue::StringOwned(s.clone().value.into()),
            #[cfg(feature = "binary_encoding")]
            SQLValue::HexStringLiteral(x) => {
                if x.len() % 2 != 0 {
                    polars_bail!(SQLSyntax: "hex string literal must have an even number of digits; found '{}'", x)
                };
                AnyValue::BinaryOwned(
                    hex::decode(x.clone()).map_err(
                        |_| polars_err!(SQLSyntax: "invalid hex string literal: '{}'", x),
                    )?,
                )
            },
            SQLValue::Null => AnyValue::Null,
            SQLValue::Number(s, _) => {
                let negate = match op {
                    Some(SQLUnaryOperator::Minus) => true,
                    // no op should be taken as plus.
                    Some(SQLUnaryOperator::Plus) | None => false,
                    Some(op) => {
                        polars_bail!(SQLInterface: "unary op `{}` not supported for numeric SQL value", op)
                    },
                };
                parse_numeric_literal(s, negate)?
            },
            SQLValue::SingleQuotedByteStringLiteral(b) => {
                // note: for PostgreSQL this represents a BIT literal (eg: b'10101') not BYTE
                let bytes_literal = bitstring_to_bytes_literal(b)?;
                match bytes_literal {
                    Expr::Literal(lv) if lv.extract_binary().is_some() => {
                        AnyValue::BinaryOwned(lv.extract_binary().unwrap().to_vec())
                    },
                    _ => {
                        polars_bail!(SQLInterface: "failed to parse bitstring literal: {:?}", b)
                    },
                }
            },
            SQLValue::SingleQuotedString(s) => AnyValue::StringOwned(s.as_str().into()),
            SQLValue::Placeholder(p) if element_depth(p).is_some() => {
                polars_bail!(SQLInterface: "a lambda parameter is not supported in a literal")
            },
            SQLValue::Placeholder(p) => {
                let value = self.ctx.param(p)?;
                match op {
                    None | Some(SQLUnaryOperator::Plus) => value.value().clone().into_static(),
                    Some(SQLUnaryOperator::Minus) => negate_param(value.value(), p)?,
                    Some(op) => polars_bail!(
                        SQLInterface: "unary op `{}` not supported for query parameter {}", op, p
                    ),
                }
            },
            other => polars_bail!(SQLInterface: "value `{}` is not currently supported", other),
        })
    }

    /// Validate a typed string literal (e.g. DATE '2024-01-01'), returning its dtype.
    fn resolve_typed_literal_dtype(
        &self,
        data_type: &SQLDataType,
        value: &str,
    ) -> PolarsResult<DataType> {
        match data_type {
            SQLDataType::Date => {
                polars_ensure!(is_iso_date(value), SQLSyntax: "invalid DATE literal '{}'", value);
                Ok(DataType::Date)
            },
            SQLDataType::Time(None, TimezoneInfo::None | TimezoneInfo::WithoutTimeZone) => {
                polars_ensure!(is_iso_time(value), SQLSyntax: "invalid TIME literal '{}'", value);
                Ok(DataType::Time)
            },
            SQLDataType::Timestamp(_, _) | SQLDataType::Datetime(_) => {
                let fn_name = match data_type {
                    SQLDataType::Timestamp(_, _) => "TIMESTAMP",
                    _ => "DATETIME",
                };
                polars_ensure!(
                    is_iso_datetime(value) || is_iso_date(value),
                    SQLSyntax: "invalid {} literal '{}'", fn_name, value,
                );
                map_sql_dtype_to_polars(data_type)
            },
            _ => {
                let dtype = map_sql_dtype_to_polars(data_type)?;
                polars_ensure!(
                    dtype.is_primitive_numeric() || dtype.is_decimal() || dtype.is_string(),
                    SQLInterface: "typed literal should be a numeric, string or temporal type (found {})", data_type
                );
                Ok(dtype)
            },
        }
    }

    /// Visit a SQL `AT TIME ZONE` expression.
    ///
    /// A naive timestamp is read as a local time in the given zone (the result is in
    /// UTC); a time-zone-aware timestamp becomes the naive local time in that zone.
    fn visit_at_time_zone(
        &mut self,
        timestamp: &SQLExpr,
        time_zone: &SQLExpr,
    ) -> PolarsResult<Expr> {
        let zone_expr = self.visit_expr(time_zone)?;
        let Some(zone) = (match &zone_expr {
            Expr::Literal(lv) => lv.extract_str(),
            _ => None,
        }) else {
            polars_bail!(SQLInterface: "AT TIME ZONE expects a string literal time zone; found {}", time_zone)
        };
        let time_zone = TimeZone::opt_try_new(Some(zone))?.ok_or_else(
            || polars_err!(SQLInterface: "AT TIME ZONE expects a time zone; found '{}'", zone),
        )?;
        let expr = self.visit_expr(timestamp)?;
        let ambiguous = || lit("latest");
        Ok(match self.cast_or_expr_dtype(&expr) {
            Some(DataType::Datetime(_, None)) => expr
                .dt()
                .replace_time_zone(Some(time_zone), ambiguous(), NonExistent::Raise)
                .dt()
                .convert_time_zone(TimeZone::UTC),
            Some(DataType::Datetime(_, Some(_))) => expr
                .dt()
                .convert_time_zone(time_zone)
                .dt()
                .replace_time_zone(None, ambiguous(), NonExistent::Raise),
            Some(dtype) => {
                polars_bail!(SQLInterface: "AT TIME ZONE expects a timestamp; found {}", dtype)
            },
            None => {
                polars_bail!(SQLInterface: "AT TIME ZONE could not resolve the type of {}", timestamp)
            },
        })
    }

    /// Visit a SQL `BETWEEN` expression.
    /// See [sqlparser::ast::Expr::Between] for more details
    fn visit_between(
        &mut self,
        expr: &SQLExpr,
        negated: bool,
        low: &SQLExpr,
        high: &SQLExpr,
    ) -> PolarsResult<Expr> {
        let expr = self.visit_expr(expr)?;
        let low = self.visit_expr(low)?;
        let high = self.visit_expr(high)?;

        let (low_op, high_op) = if negated {
            (SQLBinaryOperator::Lt, SQLBinaryOperator::Gt)
        } else {
            (SQLBinaryOperator::GtEq, SQLBinaryOperator::LtEq)
        };
        let mut bound = |op: &SQLBinaryOperator, value: Expr| -> PolarsResult<Expr> {
            let value = self.convert_temporal_strings_typed(&expr, &value)?;
            let expr = self.convert_temporal_strings_typed(&value, &expr)?;
            match self.compare_date_with_timestamp(&expr, op, &value) {
                Some(expr) => Ok(expr),
                None => self.compare_values(expr, op, value),
            }
        };
        let (low, high) = (bound(&low_op, low)?, bound(&high_op, high)?);
        Ok(if negated { low.or(high) } else { low.and(high) })
    }

    /// The string input of a string operation, where a NULL literal is a NULL string.
    fn visit_string_input(&mut self, expr: &SQLExpr) -> PolarsResult<Expr> {
        Ok(null_as_string(self.visit_expr(expr)?))
    }

    /// Visit a SQL `TRIM` function.
    /// See [sqlparser::ast::Expr::Trim] for more details
    fn visit_trim(
        &mut self,
        expr: &SQLExpr,
        trim_where: &Option<TrimWhereField>,
        trim_what: &Option<Box<SQLExpr>>,
        trim_characters: &Option<Vec<SQLExpr>>,
    ) -> PolarsResult<Expr> {
        if trim_characters.is_some() {
            // TODO: allow compact snowflake/bigquery syntax?
            return Err(polars_err!(SQLSyntax: "unsupported TRIM syntax (custom chars)"));
        };
        let expr = self.visit_string_input(expr)?;
        let trim_what = trim_what.as_ref().map(|e| self.visit_expr(e)).transpose()?;
        let trim_what = match trim_what {
            Some(Expr::Literal(lv)) if lv.extract_str().is_some() => {
                Some(PlSmallStr::from_str(lv.extract_str().unwrap()))
            },
            None => None,
            _ => {
                polars_bail!(SQLInterface: "TRIM characters that are not a string literal are not supported")
            },
        };
        Ok(match (trim_where, trim_what) {
            (None | Some(TrimWhereField::Both), None) => {
                expr.str().strip_chars(lit(LiteralValue::untyped_null()))
            },
            (None | Some(TrimWhereField::Both), Some(val)) => expr.str().strip_chars(lit(val)),
            (Some(TrimWhereField::Leading), None) => expr
                .str()
                .strip_chars_start(lit(LiteralValue::untyped_null())),
            (Some(TrimWhereField::Leading), Some(val)) => expr.str().strip_chars_start(lit(val)),
            (Some(TrimWhereField::Trailing), None) => expr
                .str()
                .strip_chars_end(lit(LiteralValue::untyped_null())),
            (Some(TrimWhereField::Trailing), Some(val)) => expr.str().strip_chars_end(lit(val)),
        })
    }

    fn visit_substring(
        &mut self,
        expr: &SQLExpr,
        substring_from: Option<&SQLExpr>,
        substring_for: Option<&SQLExpr>,
    ) -> PolarsResult<Expr> {
        let e = self.visit_string_input(expr)?;

        match (substring_from, substring_for) {
            // SUBSTRING(expr FROM start FOR length)
            (Some(from_expr), Some(for_expr)) => {
                let start = self.visit_expr(from_expr)?;
                let raw_length = approximate_literal(self.visit_expr(for_expr)?);
                let length = clip_substring_length(raw_length.clone());

                // note: SQL is 1-indexed, so we need to adjust the offsets accordingly
                let result = match (start.clone(), length.clone()) {
                    (Expr::Literal(lv), _) | (_, Expr::Literal(lv)) if lv.is_null() => {
                        null_reading(Some(DataType::String), &[e, start, length])
                    },
                    (_, Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n)))) if n < 0 => {
                        polars_bail!(SQLSyntax: "SUBSTR does not support negative length ({})", n)
                    },
                    (Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))), _) if n > 0 => {
                        e.str().slice(lit(n - 1), length)
                    },
                    (Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))), _) => e
                        .str()
                        .slice(lit(0), (length + lit(n - 1)).clip_min(lit(0))),
                    (Expr::Literal(_), _) => {
                        polars_bail!(SQLSyntax: "invalid 'start' for SUBSTRING")
                    },
                    (_, Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(_)))) => {
                        polars_bail!(SQLSyntax: "invalid 'length' for SUBSTRING")
                    },
                    _ => {
                        let adjusted_start = substring_offset(start);
                        when(adjusted_start.clone().lt(lit(0)))
                            .then(e.clone().str().slice(
                                lit(0),
                                (length.clone() + adjusted_start.clone()).clip_min(lit(0)),
                            ))
                            .otherwise(e.str().slice(adjusted_start, length))
                    },
                };
                Ok(null_on_null_length(result, &raw_length))
            },
            // SUBSTRING(expr FROM start)
            (Some(from_expr), None) => {
                let start = self.visit_expr(from_expr)?;

                Ok(match start {
                    Expr::Literal(lv) if lv.is_null() => null_reading(Some(DataType::String), &[e]),
                    Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))) if n <= 0 => e,
                    Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))) => {
                        e.str().slice(lit(n - 1), lit(LiteralValue::untyped_null()))
                    },
                    Expr::Literal(_) => {
                        polars_bail!(SQLSyntax: "invalid 'start' for SUBSTRING")
                    },
                    _ => e.str().slice(
                        substring_offset(start).clip_min(lit(0)),
                        lit(LiteralValue::untyped_null()),
                    ),
                })
            },
            // SUBSTRING(expr) - not valid, but handle gracefully
            (None, _) => {
                polars_bail!(SQLSyntax: "SUBSTR expects 2-3 arguments (found 1)")
            },
        }
    }

    /// Visit a SQL subquery inside an `IN` expression.
    fn visit_in_subquery(
        &mut self,
        expr: &SQLExpr,
        subquery: &Subquery,
        negated: bool,
    ) -> PolarsResult<Expr> {
        let subquery_result = self.visit_subquery(subquery, SubqueryRestriction::SingleColumn)?;
        let expr = self.visit_expr(expr)?;
        let Expr::SubPlan(_, cols) = &subquery_result else {
            unreachable!("SingleColumn subquery must lower to a SubPlan");
        };
        let value_set = col(cols[0].0.clone()).first();
        let is_in = sql_in_membership(
            sql_is_in(expr, subquery_result),
            value_set.clone(),
            value_set.list().len().eq(lit(0u32)),
        );

        Ok(if negated { is_in.not() } else { is_in })
    }

    /// Visit `CASE` control flow expression.
    fn visit_case_when_then(&mut self, expr: &SQLExpr) -> PolarsResult<Expr> {
        let SQLExpr::Case {
            case_token: _,
            end_token: _,
            operand,
            conditions,
            else_result,
        } = expr
        else {
            unreachable!()
        };
        polars_ensure!(
            !conditions.is_empty(),
            SQLSyntax: "WHEN and THEN expressions must have at least one element"
        );
        // ELSE, then each THEN
        let mut results = Vec::with_capacity(conditions.len() + 1);
        results.push(match else_result {
            Some(else_res) => self.visit_expr(else_res)?,
            None => lit(LiteralValue::untyped_null()), // ELSE clause is optional; when omitted, it is implicitly NULL
        });
        let operand = operand.as_ref().map(|e| self.visit_expr(e)).transpose()?;
        let mut whens = Vec::with_capacity(conditions.len());
        for case_when in conditions {
            let condition = self.visit_expr(&case_when.condition)?;
            // `CASE x WHEN v` compares as `x = v`.
            whens.push(match &operand {
                Some(operand) => {
                    self.visit_binary_exprs(operand.clone(), &SQLBinaryOperator::Eq, condition)?
                },
                None => condition,
            });
            results.push(self.visit_expr(&case_when.result)?);
        }
        let resolved_later = align_values(&mut results, |e| self.typed_expr_dtype(e))?;
        let read_strings = read_temporal_strings(&mut results, |e| self.typed_expr_dtype(e))?;
        if resolved_later || read_strings {
            results.rotate_left(1);
            return Ok(deferred_case(whens, results));
        }

        let mut results = results.into_iter();
        let else_res = results.next().unwrap();
        let mut branches = whens.into_iter().zip(results);
        let (cond, then) = branches.next().unwrap();
        let first = when(cond).then(then);
        let Some((cond, then)) = branches.next() else {
            return Ok(first.otherwise(else_res));
        };
        let mut when_then = first.when(cond).then(then);
        for (cond, then) in branches {
            when_then = when_then.when(cond).then(then);
        }
        Ok(when_then.otherwise(else_res))
    }
}

/// parse a SQL expression to a polars expression
/// # Example
/// ```rust
/// # use polars_sql::{SQLContext, sql_expr};
/// # use polars_core::prelude::*;
/// # use polars_lazy::prelude::*;
/// # fn main() {
///
/// let mut ctx = SQLContext::new();
/// let df = df! {
///    "a" =>  [1, 2, 3],
/// }
/// .unwrap();
/// let expr = sql_expr("MAX(a)").unwrap();
/// df.lazy().select(vec![expr]).collect().unwrap();
/// # }
/// ```
pub fn sql_expr<S: AsRef<str>>(s: S) -> PolarsResult<Expr> {
    sql_expr_str(s.as_ref(), None)
}

/// As [`sql_expr`], with the credential provider of the paths its subqueries read.
pub fn sql_expr_with_default_credential_provider<S: AsRef<str>>(
    s: S,
    default_credential_provider: Option<DefaultCredentialProvider>,
) -> PolarsResult<Expr> {
    sql_expr_str(s.as_ref(), default_credential_provider)
}

fn sql_expr_str(
    s: &str,
    default_credential_provider: Option<DefaultCredentialProvider>,
) -> PolarsResult<Expr> {
    let mut ctx = SQLContext::new();
    ctx.set_default_credential_provider(default_credential_provider);

    // `sql_expr` should only translate expressions, not statements or clauses
    let (mut ast, taken) = sql_parser(s)?;
    let has_lambdas = taken.has_lambdas;
    taken.refuse()?;
    if let Token::Word(word) = &ast.peek_token().token {
        if keywords::RESERVED_FOR_COLUMN_ALIAS.contains(&word.keyword) {
            polars_bail!(SQLInterface: "expected an expression (found '{}' clause)", word.value)
        }
    }
    let mut expr = ast
        .parse_select_item()
        .map_err(|_| polars_err!(SQLInterface: "unable to parse '{}' as Expr", s))?;
    if has_lambdas {
        resolve_lambda_params(&mut expr);
    }

    // ensure all input was consumed; remaining tokens indicate invalid trailing SQL
    match &ast.peek_token().token {
        Token::EOF => {},
        Token::Word(word) if keywords::RESERVED_FOR_COLUMN_ALIAS.contains(&word.keyword) => {
            polars_bail!(SQLInterface: "expected an expression (found '{}' clause)", word.value)
        },
        token => {
            polars_bail!(SQLInterface: "invalid expression (found unexpected token '{}')", token)
        },
    }
    if let Some(bound) = ctx.bind_item(&expr).map_err(|e| complete_location(e, s))? {
        expr = bound;
    }
    let expr = match &expr {
        SelectItem::ExprWithAlias { expr, alias } => {
            let expr = parse_sql_expr(expr, &mut ctx, None).map_err(|e| complete_location(e, s))?;
            expr.alias(alias.value.as_str())
        },
        SelectItem::UnnamedExpr(expr) => {
            parse_sql_expr(expr, &mut ctx, None).map_err(|e| complete_location(e, s))?
        },
        _ => polars_bail!(SQLInterface: "unable to parse '{}' as Expr", s),
    };
    // The expression is used in a DataFrame query, whose row order must be kept.
    Ok(expr.map_expr(|e| match e {
        Expr::Over {
            function,
            partition_by,
            order_by,
            mapping,
            may_reorder: _,
        } => Expr::Over {
            function,
            partition_by,
            order_by,
            mapping,
            may_reorder: false,
        },
        e => e,
    }))
}

pub(crate) fn interval_to_duration(interval: &Interval, fixed: bool) -> PolarsResult<Duration> {
    if interval.last_field.is_some()
        || interval.leading_precision.is_some()
        || interval.fractional_seconds_precision.is_some()
    {
        polars_bail!(SQLSyntax: "unsupported interval syntax ('{}')", interval)
    }
    let s: Cow<str> = match (&*interval.value, &interval.leading_field) {
        (SQLExpr::UnaryOp { .. }, _) => {
            polars_bail!(SQLSyntax: "unary ops are not valid on interval strings; found {}", interval.value)
        },
        (
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::SingleQuotedString(s),
                ..
            }),
            None,
        ) => Cow::Borrowed(s),
        // "INTERVAL '3' MONTH" and "INTERVAL 3 MONTH": the value is a bare count of the unit
        (
            SQLExpr::Value(ValueWithSpan {
                value: SQLValue::SingleQuotedString(n) | SQLValue::Number(n, _),
                ..
            }),
            Some(unit),
        ) if is_signed_integer(n) => Cow::Owned(format!("{n} {unit}")),
        _ => polars_bail!(SQLSyntax: "invalid interval {:?}", interval),
    };
    let (unsigned, negative) = split_interval_sign(&s)?;
    // years, quarters, and months do not have a fixed duration; these
    // interval parts can only be used with respect to a reference point
    let duration = Duration::try_parse_interval(&unsigned)?;
    let duration = if negative && !duration.is_zero() {
        -duration
    } else {
        duration
    };
    if fixed && duration.months() != 0 {
        polars_bail!(SQLSyntax: "fixed-duration interval cannot contain years, quarters, or months; found {}", s)
    };
    Ok(duration)
}

/// A date moved by an interval with a time of day becomes a timestamp.
fn promote_date(base: Expr, dtype: Option<DataType>, duration: &Duration) -> Expr {
    if dtype != Some(DataType::Date) || duration.nanoseconds() == 0 {
        return base;
    }
    let time_unit = if duration.nanoseconds() % 1_000 == 0 {
        TimeUnit::Microseconds
    } else {
        TimeUnit::Nanoseconds
    };
    base.strict_cast(DataType::Datetime(time_unit, None))
}

/// An INTERVAL literal under parentheses and unary signs, and whether the signs negate it.
fn signed_interval(mut expr: &SQLExpr) -> Option<(&Interval, bool)> {
    let mut negated = false;
    loop {
        match expr {
            SQLExpr::Nested(inner)
            | SQLExpr::UnaryOp {
                op: SQLUnaryOperator::Plus,
                expr: inner,
            } => expr = inner,
            SQLExpr::UnaryOp {
                op: SQLUnaryOperator::Minus,
                expr: inner,
            } => {
                negated = !negated;
                expr = inner;
            },
            SQLExpr::Interval(interval) => return Some((interval, negated)),
            _ => return None,
        }
    }
}

fn is_signed_integer(s: &str) -> bool {
    let digits = s.strip_prefix(['-', '+']).unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// An interval string without the signs of its parts, and whether it is negative. Each part
/// may have its own sign (`'-1 month -2 days'`), but a `Duration` has one sign for all parts,
/// so parts with different signs are refused.
fn split_interval_sign(s: &str) -> PolarsResult<(Cow<'_, str>, bool)> {
    if !s.contains(['-', '+']) {
        return Ok((Cow::Borrowed(s), false));
    }
    let mut unsigned = String::with_capacity(s.len());
    let mut pending_sign = None;
    let mut negative = None;
    let mut in_number = false;
    for c in s.chars() {
        match c {
            '-' | '+' if pending_sign.is_none() && !in_number => {
                pending_sign = Some(c == '-');
                continue;
            },
            '0'..='9' | '.' => {
                if !in_number {
                    let part_negative = pending_sign.take().unwrap_or(false);
                    polars_ensure!(
                        *negative.get_or_insert(part_negative) == part_negative,
                        SQLInterface: "interval parts with different signs are not supported; found '{}'", s
                    );
                }
                in_number = true;
            },
            ' ' => in_number = false,
            _ => {
                polars_ensure!(
                    pending_sign.is_none(),
                    SQLSyntax: "a sign in an interval string must come before a number; found '{}'", s
                );
                in_number = false;
            },
        }
        unsigned.push(c);
    }
    polars_ensure!(
        pending_sign.is_none(),
        SQLSyntax: "a sign in an interval string must come before a number; found '{}'", s
    );
    Ok((Cow::Owned(unsigned), negative.unwrap_or(false)))
}

/// A NULL literal without a type as a NULL string; other expressions as they are.
pub(crate) fn null_as_string(expr: Expr) -> Expr {
    if let Expr::Literal(lv) = &expr
        && lv.get_datatype().is_null()
    {
        expr.cast(DataType::String)
    } else {
        expr
    }
}

pub(crate) fn parse_sql_expr(
    expr: &SQLExpr,
    ctx: &mut SQLContext,
    active_schema: Option<&Schema>,
) -> PolarsResult<Expr> {
    let mut visitor = SQLExprVisitor { ctx, active_schema };
    visitor.visit_expr(expr)
}

/// Whether `expr` is known to be `String`; false if the dtype cannot be resolved.
pub(crate) fn is_string_expr(expr: &Expr, schema: &Schema) -> bool {
    matches!(expr.to_field(schema), Ok(fld) if fld.dtype == DataType::String)
}

/// `str_expr = 13` compares against the string '13'; each operand's dtype is
/// resolved against its own schema.
pub(crate) fn convert_int_literal_for_string(
    lhs: Expr,
    rhs: Expr,
    lhs_is_string: impl Fn(&Expr) -> bool,
    rhs_is_string: impl Fn(&Expr) -> bool,
) -> (Expr, Expr) {
    match (&lhs, &rhs) {
        (Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))), other)
            if rhs_is_string(other) =>
        {
            (lit(n.to_string()), rhs)
        },
        (other, Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))))
            if lhs_is_string(other) =>
        {
            (lhs, lit(n.to_string()))
        },
        _ => (lhs, rhs),
    }
}

pub(crate) fn parse_sql_array(expr: &SQLExpr, ctx: &mut SQLContext) -> PolarsResult<Series> {
    match expr {
        SQLExpr::Array(arr) => {
            let mut visitor = SQLExprVisitor {
                ctx,
                active_schema: None,
            };
            visitor.array_expr_to_series(arr.elem.as_slice(), true)
        },
        SQLExpr::Value(ValueWithSpan {
            value: SQLValue::Placeholder(p),
            ..
        }) => match ctx.param(p)?.value() {
            AnyValue::List(s) => Ok(s.clone()),
            _ => polars_bail!(SQLSyntax: "Expected array expression, found query parameter {}", p),
        },
        _ => polars_bail!(SQLSyntax: "Expected array expression, found `{}`", expr),
    }
}

pub(crate) fn parse_extract_date_part(
    expr: Expr,
    field: &DateTimeField,
    dtype: Option<DataType>,
) -> PolarsResult<Expr> {
    let field = match field {
        // handle 'DATE_PART' and all valid abbreviations/alternates
        DateTimeField::Custom(Ident { value, .. }) => {
            let value = value.to_ascii_lowercase();
            match value.as_str() {
                "millennium" | "millennia" => &DateTimeField::Millennium,
                "century" | "centuries" | "c" => &DateTimeField::Century,
                "decade" | "decades" => &DateTimeField::Decade,
                "isoyear" => &DateTimeField::Isoyear,
                "year" | "years" | "y" => &DateTimeField::Year,
                "quarter" | "quarters" => &DateTimeField::Quarter,
                "month" | "months" | "mon" | "mons" => &DateTimeField::Month,
                "dayofyear" | "doy" => &DateTimeField::DayOfYear,
                "dayofweek" | "dow" => &DateTimeField::DayOfWeek,
                "isoweek" | "week" | "weeks" => &DateTimeField::IsoWeek,
                "isodow" => &DateTimeField::Isodow,
                "day" | "days" | "dayofmonth" | "d" => &DateTimeField::Day,
                "hour" | "hours" | "h" => &DateTimeField::Hour,
                "minute" | "minutes" | "mins" | "min" | "m" => &DateTimeField::Minute,
                "second" | "seconds" | "sec" | "secs" | "s" => &DateTimeField::Second,
                "millisecond" | "milliseconds" | "ms" => &DateTimeField::Millisecond,
                "microsecond" | "microseconds" | "us" => &DateTimeField::Microsecond,
                "nanosecond" | "nanoseconds" | "ns" => &DateTimeField::Nanosecond,
                #[cfg(feature = "timezones")]
                "timezone" => &DateTimeField::Timezone,
                "time" => &DateTimeField::Time,
                "epoch" => &DateTimeField::Epoch,
                _ => {
                    polars_bail!(SQLSyntax: "EXTRACT/DATE_PART does not support '{}' part", value)
                },
            }
        },
        _ => field,
    };
    // A date is midnight of its day.
    let expr = if dtype == Some(DataType::Date)
        && matches!(
            field,
            DateTimeField::Hour
                | DateTimeField::Hours
                | DateTimeField::Minute
                | DateTimeField::Minutes
                | DateTimeField::Second
                | DateTimeField::Seconds
                | DateTimeField::Millisecond
                | DateTimeField::Milliseconds
                | DateTimeField::Microsecond
                | DateTimeField::Microseconds
                | DateTimeField::Nanosecond
                | DateTimeField::Nanoseconds
                | DateTimeField::Time
        ) {
        expr.cast(DataType::Datetime(TimeUnit::Microseconds, None))
    } else {
        expr
    };
    Ok(match field {
        DateTimeField::Millisecond | DateTimeField::Milliseconds => {
            (expr.clone().dt().second() * typed_lit(1_000f64))
                + expr.dt().nanosecond().div(typed_lit(1_000_000f64))
        },
        DateTimeField::Microsecond | DateTimeField::Microseconds => {
            (expr.clone().dt().second() * typed_lit(1_000_000f64))
                + expr.dt().nanosecond().div(typed_lit(1_000f64))
        },
        DateTimeField::Nanosecond | DateTimeField::Nanoseconds => {
            (expr.clone().dt().second() * typed_lit(1_000_000_000f64)) + expr.dt().nanosecond()
        },
        DateTimeField::Time => expr.dt().time(),
        #[cfg(feature = "timezones")]
        DateTimeField::Timezone => expr.dt().base_utc_offset().dt().total_seconds(false),
        DateTimeField::Epoch if dtype == Some(DataType::Date) => {
            (expr.cast(DataType::Int32).cast(DataType::Int64) * typed_lit(86_400i64))
                .cast(DataType::Float64)
        },
        DateTimeField::Epoch => {
            expr.clone()
                .dt()
                .timestamp(TimeUnit::Nanoseconds)
                .div(typed_lit(1_000_000_000i64))
                + expr.dt().nanosecond().div(typed_lit(1_000_000_000f64))
        },
        _ => {
            let part = match field {
                DateTimeField::Millennium => expr.dt().millennium(),
                DateTimeField::Century => expr.dt().century(),
                DateTimeField::Decade => expr.dt().year() / typed_lit(10i32),
                DateTimeField::Isoyear => expr.dt().iso_year(),
                DateTimeField::Year | DateTimeField::Years => expr.dt().year(),
                DateTimeField::Quarter => expr.dt().quarter(),
                DateTimeField::Month | DateTimeField::Months => expr.dt().month(),
                DateTimeField::Week(weekday) => {
                    if weekday.is_some() {
                        polars_bail!(SQLSyntax: "EXTRACT/DATE_PART does not support '{}' part", field)
                    }
                    expr.dt().week()
                },
                DateTimeField::IsoWeek | DateTimeField::Weeks => expr.dt().week(),
                DateTimeField::DayOfYear | DateTimeField::Doy => expr.dt().ordinal_day(),
                DateTimeField::DayOfWeek | DateTimeField::Dow => {
                    let w = expr.dt().weekday();
                    when(w.clone().eq(typed_lit(7i8)))
                        .then(typed_lit(0i8))
                        .otherwise(w)
                },
                DateTimeField::Isodow => expr.dt().weekday(),
                DateTimeField::Day | DateTimeField::Days => expr.dt().day(),
                DateTimeField::Hour | DateTimeField::Hours => expr.dt().hour(),
                DateTimeField::Minute | DateTimeField::Minutes => expr.dt().minute(),
                DateTimeField::Second | DateTimeField::Seconds => expr.dt().second(),
                _ => {
                    polars_bail!(SQLSyntax: "EXTRACT/DATE_PART does not support '{}' part", field)
                },
            };
            part.cast(DataType::Int64)
        },
    })
}

/// The 1-indexed position of `substring` in `e`, or 0 if it is not found.
pub(crate) fn sql_position(e: Expr, substring: Expr) -> Expr {
    let e = e.cast(DataType::String);
    let substring = substring.cast(DataType::String);
    let found = e
        .clone()
        .str()
        .find_literal(substring.clone())
        .cast(DataType::Int64)
        + typed_lit(1i64);
    when(e.is_null().or(substring.is_null()))
        .then(lit(LiteralValue::untyped_null()))
        .otherwise(found.fill_null(typed_lit(0i64)))
}

/// A NULL of `dtype`, for a call with a NULL argument. An aggregate in `inputs` is still read,
/// so that the call stays an aggregate; the first one names the result.
pub(crate) fn null_reading(dtype: Option<DataType>, inputs: &[Expr]) -> Expr {
    let null = match &dtype {
        Some(dtype) => Scalar::null(dtype.clone()).lit(),
        None => lit(LiteralValue::untyped_null()),
    };
    let read = |e: Expr| match &dtype {
        Some(dtype) => e.cast(dtype.clone()),
        None => e,
    };
    inputs
        .iter()
        .rev()
        .filter(|e| has_marked_aggregate(e))
        .fold(null, |acc, e| {
            when(lit(false)).then(read(e.clone())).otherwise(acc)
        })
}

/// The 0-indexed offset of a 1-indexed SUBSTRING start.
pub(crate) fn substring_offset(start: Expr) -> Expr {
    start.strict_cast(DataType::Int64) - lit(1)
}

/// A negative SUBSTRING length gives an empty string.
pub(crate) fn clip_substring_length(length: Expr) -> Expr {
    match length {
        Expr::Literal(_) => length,
        _ => numeric_length(length).clip_min(lit(0)),
    }
}

/// A length column as a number. Adding 0 keeps the dtype of a number, and gives a length of the
/// Null dtype an integer dtype.
pub(crate) fn numeric_length(length: Expr) -> Expr {
    length + Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(0)))
}

/// `result`, or NULL where the SUBSTRING `length` is NULL, which `str.slice` reads as the rest
/// of the string.
pub(crate) fn null_on_null_length(result: Expr, length: &Expr) -> Expr {
    match (&result, length) {
        (Expr::Literal(lv), _) if lv.is_null() => result,
        (_, Expr::Literal(_)) => result,
        _ => when(length.clone().is_not_null())
            .then(result)
            .otherwise(lit(LiteralValue::untyped_null())),
    }
}

/// `xs[lower:upper]`: the elements from 1-based position `lower` to `upper`, both included. A
/// negative position counts from the end, a missing one is the start or the end, and a NULL one
/// gives NULL.
fn list_slice_one_indexed(xs: Expr, lower: Option<Expr>, upper: Option<Expr>) -> Expr {
    let int = |e: &Option<Expr>| match e {
        None => Some(None),
        Some(Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n)))) if *n > 0 => Some(Some(*n)),
        _ => None,
    };
    if let (Some(lower), Some(upper)) = (int(&lower), int(&upper)) {
        let offset = lower.unwrap_or(1) - 1;
        let length = match upper {
            Some(upper) => lit((upper - offset).max(0)),
            None => lit(LiteralValue::untyped_null()),
        };
        return xs.list().slice(lit(offset), length);
    }
    let len = xs.clone().list().len().cast(DataType::Int64);
    // The 0-based start, and the end that is not included.
    let start = match lower {
        None => lit(0i64),
        Some(lower) => {
            let lower = lower.cast(DataType::Int64);
            when(lower.clone().lt(lit(0)))
                .then(len.clone() + lower.clone())
                .otherwise(lower - lit(1))
                .clip_min(lit(0))
        },
    };
    let Some(upper) = upper else {
        return xs.list().slice(start, lit(LiteralValue::untyped_null()));
    };
    let upper = upper.cast(DataType::Int64);
    let end = when(upper.clone().lt(lit(0)))
        .then(len + upper.clone() + lit(1))
        .otherwise(upper.clone());
    // A NULL length would slice to the end.
    when(upper.is_not_null())
        .then(
            xs.list()
                .slice(start.clone(), (end - start).clip_min(lit(0))),
        )
        .otherwise(lit(LiteralValue::untyped_null()))
}

/// Allow an expression that represents a 1-indexed parameter to
/// be adjusted from 1-indexed (SQL) to 0-indexed (Rust/Polars)
pub(crate) fn adjust_one_indexed_param(idx: Expr, null_if_zero: bool) -> Expr {
    match idx {
        Expr::Literal(sc) if sc.is_null() => lit(LiteralValue::untyped_null()),
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(0))) => {
            if null_if_zero {
                lit(LiteralValue::untyped_null())
            } else {
                idx
            }
        },
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))) if n < 0 => idx,
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(n))) => lit(n - 1),
        // TODO: when 'saturating_sub' is available, should be able
        //  to streamline the when/then/otherwise block below -
        _ => when(idx.clone().gt(lit(0)))
            .then(idx.clone() - lit(1))
            .otherwise(if null_if_zero {
                when(idx.clone().eq(lit(0)))
                    .then(lit(LiteralValue::untyped_null()))
                    .otherwise(idx.clone())
            } else {
                idx.clone()
            }),
    }
}

fn resolve_column<'a>(
    ctx: &'a mut SQLContext,
    relation: &'a str,
    name: &'a str,
    dtype: &'a DataType,
) -> PolarsResult<(Expr, Option<&'a DataType>)> {
    let resolved = ctx.resolve_name(relation, name);
    let resolved = resolved.as_str();
    Ok((
        if name != resolved {
            col(resolved).alias(name)
        } else {
            col(name)
        },
        Some(dtype),
    ))
}

pub(crate) fn resolve_compound_identifier(
    ctx: &mut SQLContext,
    idents: &[Ident],
    active_schema: Option<&Schema>,
) -> PolarsResult<Vec<Expr>> {
    // inference priority: table > struct > column; the longest qualifier naming a table wins
    let ident_root = &idents[0];
    let (relation, mut lf, qualifier_len) = match ctx.resolve_qualifier(idents)? {
        Some((name, len)) => match ctx.get_relation_frame(&name)? {
            Some(lf) => (Some(name), Some(lf), len),
            None => (None, None, 1),
        },
        None => (None, None, 1),
    };
    let mut remaining_idents = idents.iter().skip(qualifier_len);

    // a SELECT alias of a struct, read by an item after it
    if lf.is_none()
        && !active_schema.is_some_and(|schema| schema.contains(&ident_root.value))
        && let Some(expr) = ctx.select_aliases.get(ident_root.value.as_str()).cloned()
    {
        let typed = ctx.with_typed_subqueries(&expr)?;
        let dtype = ctx.expr_dtype(&typed, active_schema);
        return read_struct_fields(expr, dtype.as_ref(), &idents[1..]);
    }

    // get schema from table (or the active/default schema)
    let schema = if let Some(ref mut lf) = lf {
        lf.schema_with_arenas(&mut ctx.lp_arena, &mut ctx.expr_arena)?
    } else {
        Arc::new(active_schema.cloned().unwrap_or_default())
    };

    // handle simple/unqualified column reference with no schema
    if lf.is_none() && schema.is_empty() {
        return read_struct_fields(col(ident_root.value.as_str()), None, remaining_idents);
    }

    let name_ident = remaining_idents.next().unwrap();
    let name = &name_ident.value;

    // handle "table.*" wildcard expansion
    if lf.is_some() && is_wildcard(name_ident) {
        return schema
            .iter_names_and_dtypes()
            .map(|(name, dtype)| {
                resolve_column(ctx, relation.as_deref().unwrap(), name, dtype).map(|(expr, _)| expr)
            })
            .collect();
    }

    // resolve column/struct reference
    let col_dtype: PolarsResult<(Expr, Option<&DataType>)> = match (
        lf.is_none(),
        schema.get(&ident_root.value),
    ) {
        // root is a column/struct in schema (no table)
        (true, Some(dtype)) => {
            remaining_idents = idents.iter().skip(1);
            Ok((col(ident_root.value.as_str()), Some(dtype)))
        },
        // root is not in schema and no table found
        (true, None) => {
            let hint = (1..idents.len())
                .rev()
                .find_map(|len| ctx.hidden_by_alias_hint(&join_idents(&idents[..len])))
                .unwrap_or_default();
            polars_ensure!(
                !is_bound_relation(ident_root),
                SQLInterface: "a subquery that reads column '{}' of a query around it is not supported in this position",
                idents[1]
            );
            polars_bail!(
                SQLInterface: "no table or struct column named '{}' found{}",
                ident_root, hint
            )
        },
        // root is a table, resolve column from table schema
        (false, _) => {
            let relation = relation.as_deref().unwrap();
            if let Some((_, col_name, dtype)) = schema.get_full(name) {
                resolve_column(ctx, relation, col_name, dtype)
            } else {
                polars_bail!(
                    SQLInterface: "no column named '{}' found in table '{}'",
                    name, relation
                )
            }
        },
    };

    // additional ident levels index into struct fields (eg: "df.col.field.nested_field")
    let (column, dtype) = col_dtype?;
    read_struct_fields(column, dtype, remaining_idents)
}

/// `column`, of type `dtype` if known, with the struct fields `idents` read in turn; a `*`
/// expands the fields of a struct.
fn read_struct_fields<'a>(
    mut column: Expr,
    mut dtype: Option<&DataType>,
    idents: impl IntoIterator<Item = &'a Ident>,
) -> PolarsResult<Vec<Expr>> {
    for ident in idents {
        let name = ident.value.as_str();
        match dtype {
            Some(DataType::Struct(fields)) if is_wildcard(ident) => {
                return Ok(fields
                    .iter_field_refs()
                    .map(|fld| struct_field(column.clone(), fld.name.clone()))
                    .collect());
            },
            Some(DataType::Struct(fields)) => {
                dtype = fields.get(name);
            },
            Some(dtype) if is_wildcard(ident) => {
                polars_bail!(SQLSyntax: "cannot expand '*' on non-Struct dtype; found {:?}", dtype)
            },
            _ => dtype = None,
        }
        column = struct_field(column, name);
    }
    Ok(vec![column])
}

/// Whether `ident` is a `*` wildcard; a quoted `"*"` names a column or field.
fn is_wildcard(ident: &Ident) -> bool {
    ident.quote_style.is_none() && ident.value == "*"
}

/// `lhs <op> rhs` with SQL semantics, resolved once the operand dtypes are known
/// (see [`SqlFunction`]).
pub(crate) fn sql_binary(lhs: Expr, op: SqlBinaryOp, rhs: Expr) -> Expr {
    lhs.map_binary(FunctionExpr::Sql(SqlFunction::Binary(op)), rhs)
}

/// Whether `expr` only takes literal values, at least one a decimal: a decimal literal,
/// or a `CASE` of literals.
pub(crate) fn is_decimal_literal_valued(expr: &Expr) -> bool {
    match expr {
        Expr::Ternary { truthy, falsy, .. } => {
            let literal_valued =
                |e: &Expr| matches!(e, Expr::Literal(_)) || is_decimal_literal_valued(e);
            literal_valued(truthy)
                && literal_valued(falsy)
                && (is_decimal_literal_valued(truthy) || is_decimal_literal_valued(falsy))
        },
        e => decimal_literal(e).is_some(),
    }
}

/// `-value` for the query parameter `p`. An integer that doesn't fit its type widens to Int128.
fn negate_param(value: &AnyValue, p: &str) -> PolarsResult<AnyValue<'static>> {
    let dtype = value.dtype();
    let negated = match value {
        AnyValue::Float32(v) => Some(AnyValue::Float32(-v)),
        AnyValue::Float64(v) => Some(AnyValue::Float64(-v)),
        AnyValue::Decimal(v, precision, scale) => Some(AnyValue::Decimal(-v, *precision, *scale)),
        AnyValue::Duration(v, unit) => v.checked_neg().map(|v| AnyValue::Duration(v, *unit)),
        _ if dtype.is_integer() => value
            .extract::<i128>()
            .and_then(i128::checked_neg)
            .map(|v| {
                let v = AnyValue::Int128(v);
                v.strict_cast(&dtype).map_or(v, |v| v.into_static())
            }),
        _ => polars_bail!(
            SQLInterface: "cannot negate query parameter {} of type {}", p, dtype
        ),
    };
    negated.ok_or_else(|| polars_err!(ComputeError: "negating query parameter {} overflows", p))
}

/// The literal of the query parameter value `value`. An Int64 or Float64 value acts as a
/// numeric literal.
fn param_lit(value: AnyValue<'static>) -> Expr {
    match value {
        AnyValue::Int64(v) => lit(v),
        AnyValue::Float64(v) => lit(v),
        v => Scalar::new(v.dtype(), v).lit(),
    }
}

/// Integers that fit `i64` are `Int64`, other exact literals (no exponent) are decimals
/// with the spelled scale, and exponent forms are approximate (`Float64`). An exact
/// literal needing more than 38 digits raises rather than being approximated.
fn parse_numeric_literal(s: &str, negate: bool) -> PolarsResult<AnyValue<'static>> {
    if !s.contains(['.', 'e', 'E'])
        && let Some(n) = s
            .parse::<i64>()
            .ok()
            .and_then(|n| if negate { n.checked_neg() } else { Some(n) })
    {
        return Ok(AnyValue::Int64(n));
    }
    if !s.contains(['e', 'E']) {
        if let Some((value, precision, scale)) = parse_exact_literal(s) {
            let value = if negate { -value } else { value };
            return Ok(AnyValue::Decimal(value, precision, scale));
        }
        polars_ensure!(
            !s.bytes().all(|b| b.is_ascii_digit() || b == b'.'),
            SQLInterface: "numeric literal {} needs more than {} digits; use an exponent (e.g. 1.5e40) for an approximate value",
            s, DEC128_MAX_PREC
        );
    }
    s.parse::<f64>()
        .map(|n| AnyValue::Float64(if negate { -n } else { n }))
        .map_err(|_| polars_err!(SQLInterface: "cannot parse literal: {:?}", s))
}

/// A Series of the supertype of the literal `values`, raising if a value doesn't fit it.
pub(crate) fn series_from_literals(name: PlSmallStr, values: &[AnyValue]) -> PolarsResult<Series> {
    let dtypes = values.iter().map(AnyValue::dtype).collect();
    series_from_typed_literals(name, values, dtypes)
}

/// [`series_from_literals`] for `values` of the types `dtypes`, where a null can have a type.
fn series_from_typed_literals(
    name: PlSmallStr,
    values: &[AnyValue],
    dtypes: Vec<DataType>,
) -> PolarsResult<Series> {
    let dtype = match values_dtypes_to_supertype(&dtypes.iter().cloned().collect()) {
        Ok(dtype) => dtype,
        Err(e) => {
            let Some(aligned) = align_time_zones(&dtypes) else {
                return Err(e);
            };
            let values = values
                .iter()
                .zip(dtypes.iter().zip(&aligned))
                .map(|(value, (from, to))| align_literal(value, from, to))
                .collect::<PolarsResult<Vec<_>>>()?;
            return series_from_typed_literals(name, &values, aligned);
        },
    };
    let s = Series::from_any_values_and_dtype(name, values, &dtype, false)?;
    let n_null = values.iter().filter(|v| v.is_null()).count();
    polars_ensure!(
        s.null_count() == n_null && values.iter().all(|v| nested_values_fit(v, &dtype)),
        SQLInterface: "literal values don't fit their common type {}", dtype
    );
    Ok(s)
}

/// Whether the values inside the nested literal `value` fit the common type `dtype`.
fn nested_values_fit(value: &AnyValue, dtype: &DataType) -> bool {
    let from = value.dtype();
    if !dtype.is_nested() || value.is_null() || from == *dtype {
        return true;
    }
    Series::from_any_values_and_dtype(PlSmallStr::EMPTY, slice::from_ref(value), &from, true)
        .is_ok_and(|s| values_fit(&s, dtype))
}

/// Whether a cast of `s` to `dtype` keeps all values. Unlike in a strict cast, the structs of
/// `dtype` can have more fields, in another order.
fn values_fit(s: &Series, dtype: &DataType) -> bool {
    if s.dtype() == dtype {
        return true;
    }
    match (s.dtype(), dtype) {
        (DataType::List(_), DataType::List(inner)) => {
            // Only check the values that the lists hold.
            let s = s.propagate_nulls().unwrap_or_else(|| s.clone());
            let s = s.trim_lists_to_normalized_offsets().unwrap_or(s);
            values_fit(&s.list().unwrap().get_inner(), inner)
        },
        (DataType::Struct(_), DataType::Struct(fields)) => {
            let s = s.propagate_nulls().unwrap_or_else(|| s.clone());
            s.struct_().unwrap().fields_as_series().iter().all(|s| {
                fields
                    .get(s.name())
                    .is_some_and(|dtype| values_fit(s, dtype))
            })
        },
        #[cfg(feature = "dtype-map")]
        (DataType::Map(..), DataType::Map(..)) => values_fit(
            s.map().unwrap().storage(),
            &dtype.map_storage_dtype().unwrap(),
        ),
        _ => s.strict_cast(dtype).is_ok(),
    }
}

/// The literal `value`, of type `from`, cast to `to` (see [`cast_time_zone`]).
fn align_literal(
    value: &AnyValue,
    from: &DataType,
    to: &DataType,
) -> PolarsResult<AnyValue<'static>> {
    let value = value.clone().into_static();
    if from == to {
        return Ok(value);
    }
    let value = lit(Scalar::new(from.clone(), value));
    match fold_scalar(cast_time_zone(value, from, to))? {
        Expr::Literal(LiteralValue::Scalar(scalar)) => Ok(scalar.into_value()),
        _ => unreachable!(),
    }
}

/// The `(mantissa, precision, scale)` of an exact decimal literal.
pub(crate) fn decimal_literal(expr: &Expr) -> Option<(i128, usize, usize)> {
    match expr {
        Expr::Literal(LiteralValue::Scalar(sc)) => match sc.value() {
            AnyValue::Decimal(v, p, s) => Some((*v, *p, *s)),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn decimal_literal_to_f64(expr: &Expr) -> Option<f64> {
    decimal_literal(expr).map(|(v, _, s)| polars_compute::decimal::dec128_to_f64(v, s))
}

/// A decimal literal as a dynamic float literal.
pub(crate) fn approximate_literal(expr: Expr) -> Expr {
    decimal_literal_to_f64(&expr).map_or(expr, lit)
}

/// `expr` named `name`, if any.
fn named(expr: Expr, name: Option<PlSmallStr>) -> Expr {
    match name {
        Some(name) => expr.alias(name),
        None => expr,
    }
}

/// The name an expression gets: a struct or map is named after its first entry, as an
/// expression is named after its first input. An array literal has an empty name.
fn entry_name(expr: &Expr) -> Option<PlSmallStr> {
    match expr {
        Expr::Alias(inner, name) if name.is_empty() => entry_name(inner),
        _ => expr_output_name(expr).ok(),
    }
}

/// The type and value of a literal, possibly named, with a concrete type in place of a
/// dynamic one (`dyn int`).
fn literal_value(expr: &Expr) -> Option<(DataType, AnyValue<'static>)> {
    match expr {
        Expr::Alias(inner, _) => literal_value(inner),
        Expr::Literal(lv) if lv.is_scalar() => {
            let lv = lv.clone().materialize();
            Some((lv.get_datatype(), lv.to_any_value()?.into_static()))
        },
        _ => None,
    }
}

/// Whether `expr` is built from literals only, by operators and casts.
fn is_constant(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(lv) => lv.is_scalar(),
        Expr::Alias(inner, _) => is_constant(inner),
        Expr::Cast { expr: inner, .. } => is_constant(strip_round_for_cast(inner)),
        Expr::BinaryExpr { left, right, .. } => is_constant(left) && is_constant(right),
        Expr::Ternary {
            predicate,
            truthy,
            falsy,
        } => is_constant(predicate) && is_constant(truthy) && is_constant(falsy),
        _ => false,
    }
}

/// A Series of the literal `values` in the common type of their types (a NULL keeps its
/// type), raising if a value doesn't fit it.
#[cfg(feature = "dtype-map")]
fn series_of_literals(
    name: &str,
    values: Vec<(DataType, AnyValue<'static>)>,
) -> PolarsResult<Series> {
    let dtype = values.iter().try_fold(DataType::Null, |acc, (dtype, _)| {
        try_get_supertype(&acc, dtype)
    })?;
    let values: Vec<AnyValue> = values.into_iter().map(|(_, value)| value).collect();
    let s = Series::from_any_values_and_dtype(name.into(), &values, &dtype, false)?;
    let n_null = values.iter().filter(|v| v.is_null()).count();
    polars_ensure!(
        s.null_count() == n_null && values.iter().all(|v| nested_values_fit(v, &dtype)),
        SQLInterface: "literal values don't fit their common type {}", dtype
    );
    Ok(s)
}

/// Refuse map keys that repeat, compared as the map compares them.
#[cfg(feature = "dtype-map")]
fn ensure_unique_keys(keys: &Series) -> PolarsResult<()> {
    if keys.n_unique()? == keys.len() {
        return Ok(());
    }
    // the first key that an earlier one repeats
    let at = (1..keys.len())
        .find(|&i| keys.head(Some(i + 1)).n_unique().is_ok_and(|n| n <= i))
        .unwrap();
    polars_bail!(SQLInterface: "map literal has a duplicate key {}", keys.get(at)?)
}

/// Whether `expr` is a literal, possibly named.
fn is_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(_) => true,
        Expr::Alias(inner, _) => is_literal(inner),
        _ => false,
    }
}

/// `expr` without enclosing parentheses.
#[cfg(feature = "dtype-map")]
fn strip_parentheses(expr: &SQLExpr) -> &SQLExpr {
    match expr {
        SQLExpr::Nested(inner) => strip_parentheses(inner),
        _ => expr,
    }
}

/// Best-effort dtype for an expression; `None` if it cannot be resolved.
pub(crate) fn resolve_expr_dtype(expr: &Expr, schema: Option<&Schema>) -> Option<DataType> {
    let empty = Schema::default();
    expr.to_field(schema.unwrap_or(&empty))
        .ok()
        .map(|fld| fld.dtype)
}

/// The SQL name of a `STRUCT` or `MAP` cast target, possibly inside lists (`STRUCT[]`).
fn nested_target_name(dtype: &DataType) -> Option<String> {
    match dtype {
        DataType::List(inner) | DataType::Array(inner, _) => {
            nested_target_name(inner).map(|name| format!("{name}[]"))
        },
        DataType::Struct(_) => Some("STRUCT".to_string()),
        #[cfg(feature = "dtype-map")]
        DataType::Map(..) => Some("MAP".to_string()),
        _ => None,
    }
}

/// Only a `STRUCT` (`MAP`) value or `NULL` casts to `STRUCT` (`MAP`), at any depth, as in
/// PostgreSQL. Polars' cast would wrap a value into a 1-field struct (`1` -> `{1}`), and strings
/// stay free for parsing later. A source of unknown type (no schema) still uses Polars' cast.
fn ensure_nested_cast_source(
    cast_kind: &str,
    target: &DataType,
    source: &DataType,
) -> PolarsResult<()> {
    let Some(mismatch) = nested_cast_mismatch(target, source) else {
        return Ok(());
    };
    // A literal's dynamic type (`dyn int`) is shown as the type it becomes.
    let source = source.clone().materialize_unknown(true)?;
    let name = mismatch.target;
    if mismatch.path.is_empty() {
        polars_bail!(
            SQLInterface: "{} from {} to {} is not supported; only {} values or NULL can be cast to {}",
            cast_kind, source, name, name, name
        )
    }
    polars_bail!(
        SQLInterface: "{} from {} to {} is not supported: {} is {}; only {} values or NULL can be cast to {}",
        cast_kind, source, nested_target_name(target).unwrap_or_default(),
        mismatch.path.join(" of "), mismatch.source.materialize_unknown(true)?, name, name
    )
}

/// Where a cast source doesn't fit a `STRUCT` or `MAP` in the target.
struct NestedCastMismatch {
    source: DataType,
    target: String,
    /// Where in the cast it is, innermost first: `["list element", "field 'a'"]`.
    path: Vec<String>,
}

fn nested_cast_mismatch(target: &DataType, source: &DataType) -> Option<NestedCastMismatch> {
    let within = |segment: String, mismatch: Option<NestedCastMismatch>| {
        mismatch.map(|mut mismatch| {
            mismatch.path.push(segment);
            mismatch
        })
    };
    match (target, source) {
        (_, DataType::Null | DataType::Unknown(UnknownKind::Any)) => None,
        (
            DataType::List(target) | DataType::Array(target, _),
            DataType::List(source) | DataType::Array(source, _),
        ) => within("list element".into(), nested_cast_mismatch(target, source)),
        (DataType::Struct(target_fields), DataType::Struct(source_fields)) => {
            target_fields.iter_field_refs().find_map(|field| {
                let source_dtype = source_fields.get(field.name)?;
                within(
                    format!("field '{}'", field.name),
                    nested_cast_mismatch(field.dtype, source_dtype),
                )
            })
        },
        #[cfg(feature = "dtype-map")]
        (DataType::Map(key, value), DataType::Map(source_key, source_value)) => {
            within("map key".into(), nested_cast_mismatch(key, source_key)).or_else(|| {
                within(
                    "map value".into(),
                    nested_cast_mismatch(value, source_value),
                )
            })
        },
        // A map is stored as a list of `{key, value}` structs, which a list target can take.
        #[cfg(feature = "dtype-map")]
        (DataType::List(target) | DataType::Array(target, _), DataType::Map(..)) => within(
            "map entry".into(),
            nested_cast_mismatch(target, &source.map_entries_dtype()?),
        ),
        _ => nested_target_name(target).map(|target| NestedCastMismatch {
            source: source.clone(),
            target,
            path: Vec::new(),
        }),
    }
}
