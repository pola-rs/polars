use polars_core::prelude::DataType;
use polars_error::{PolarsResult, polars_ensure};
use polars_lazy::prelude::{DataTypeExpr, DataTypeSelector, Expr, NULL, concat_str, lit, when};
use spark_connect_proto::Expression;

use crate::expr::ExprContext;

pub(super) fn lower(
    ctx: &ExprContext,
    name: &str,
    args: &[Expression],
) -> PolarsResult<Option<Expr>> {
    let string = |arg| ctx.scalar(arg).map(|e| e.strict_cast(DataType::String));
    let bytes = |arg| ctx.scalar(arg).map(|e| e.strict_cast(DataType::Binary));
    let text = |arg| ctx.scalar(arg).map(string_overload);

    Ok(Some(match (name, args) {
        ("lower" | "lcase", [s]) => string(s)?.str().to_lowercase(),
        ("upper" | "ucase", [s]) => string(s)?.str().to_uppercase(),
        ("length" | "len" | "char_length" | "character_length", [s]) => {
            let s = ctx.scalar(s)?;
            let binary = DataTypeExpr::OfExpr(Box::new(s.clone())).equals(DataType::Binary.into());
            when(binary)
                .then(s.clone().cast(DataType::Binary).binary().size_bytes())
                .otherwise(s.cast(DataType::String).str().len_chars())
                .strict_cast(DataType::Int32)
        },
        ("octet_length" | "bit_length", [s]) => {
            let len = bytes(s)?.binary().size_bytes().strict_cast(DataType::Int32);
            if name == "bit_length" {
                len * lit(8)
            } else {
                len
            }
        },
        ("ascii", [s]) => {
            let s = string(s)?;
            when(s.clone().eq(lit("")))
                .then(lit(0))
                .otherwise(s.str().to_code_point().strict_cast(DataType::Int32))
        },
        ("char" | "chr", [n]) => {
            let n = ctx.scalar(n)?.strict_cast(DataType::Int64);
            when(n.clone().lt(lit(0)))
                .then(lit(""))
                .otherwise(n.and(lit(255)).str().from_code_point())
        },
        ("startswith", [s, pat]) => bytes(s)?.binary().starts_with(bytes(pat)?),
        ("endswith", [s, pat]) => bytes(s)?.binary().ends_with(bytes(pat)?),
        ("contains", [s, pat]) => bytes(s)?.binary().contains_literal(bytes(pat)?),
        ("instr", [s, pat]) | ("position" | "locate", [pat, s]) => {
            position(string(s)?, string(pat)?, None)
        },
        ("position" | "locate", [pat, s, start]) => {
            position(string(s)?, string(pat)?, Some(ctx.scalar(start)?))
        },
        ("trim" | "btrim", [s]) => string(s)?.str().strip_chars(lit(" ")),
        ("ltrim", [s]) => string(s)?.str().strip_chars_start(lit(" ")),
        ("rtrim", [s]) => string(s)?.str().strip_chars_end(lit(" ")),
        ("trim" | "ltrim" | "rtrim", [chars, s]) | ("btrim", [s, chars]) => {
            let s = string(s)?.str();
            let chars = string(chars)?;
            // Polars treats a null pattern as whitespace, Spark returns null.
            when(chars.clone().is_null())
                .then(lit(NULL))
                .otherwise(match name {
                    "ltrim" => s.strip_chars_start(chars),
                    "rtrim" => s.strip_chars_end(chars),
                    _ => s.strip_chars(chars),
                })
        },
        ("left", [s, n]) => text(s)?.str().head(literal_length(ctx.scalar(n)?)?),
        ("right", [s, n]) => string(s)?.str().tail(literal_length(ctx.scalar(n)?)?),
        ("substr" | "substring", [s, pos] | [s, pos, _]) => {
            let pos = ctx.scalar(pos)?.strict_cast(DataType::Int32);
            // Only positive positions are one-based; zero and negatives already align.
            let offset = pos.clone() - pos.gt(lit(0)).cast(DataType::Int32);
            let n = match args.get(2) {
                Some(n) => literal_length(ctx.scalar(n)?)?,
                None => lit(i32::MAX),
            };
            // A null slice length in Polars would mean "to the end".
            when(n.clone().is_null())
                .then(lit(NULL))
                .otherwise(text(s)?.str().slice(offset, n))
        },
        ("lpad" | "rpad", [s, n] | [s, n, _]) => {
            let pad = match args.get(2) {
                Some(pad) => ctx.scalar(pad)?,
                None => lit(" "),
            };
            let Expr::Literal(pad) = pad else {
                return Ok(None);
            };
            let Some(pad) = pad.extract_str() else {
                return Ok(None);
            };
            let n = literal_length(ctx.scalar(n)?)?;
            let truncated = text(s)?.str().head(n.clone());
            if pad.is_empty() {
                truncated
            } else {
                let Ok(ch) = pad.parse::<char>() else {
                    return Ok(None);
                };
                if name == "lpad" {
                    truncated.str().pad_start(n, ch)
                } else {
                    truncated.str().pad_end(n, ch)
                }
            }
        },
        ("concat", []) => lit(""),
        ("concat", args) => {
            let exprs = args.iter().map(text).collect::<PolarsResult<Vec<_>>>()?;
            concat_str(exprs, "", false)
        },
        ("concat_ws", [sep, rest @ ..]) => {
            let Expr::Literal(sep) = ctx.scalar(sep)? else {
                return Ok(None);
            };
            match sep.extract_str() {
                Some(_) if rest.is_empty() => lit(""),
                Some(sep) => {
                    let exprs = rest.iter().map(text).collect::<PolarsResult<Vec<_>>>()?;
                    concat_str(exprs, sep, true)
                },
                None if sep.get_datatype().is_null() => lit(NULL).cast(DataType::String),
                None => return Ok(None),
            }
        },
        ("replace", [s, pat] | [s, pat, _]) => {
            let pat = string(pat)?;
            let value = match args.get(2) {
                Some(value) => string(value)?,
                None => lit(""),
            };
            // replace_all rejects null arguments and inserts between characters for "".
            let s = when(pat.clone().is_null().or(value.clone().is_null()))
                .then(lit(NULL))
                .otherwise(string(s)?);
            let pat = pat.fill_null(lit(""));
            let value = when(pat.clone().eq(lit("")))
                .then(lit(""))
                .otherwise(value.fill_null(lit("")));
            s.str().replace_all(pat, value, true)
        },
        _ => return Ok(None),
    }))
}

fn string_overload(input: Expr) -> Expr {
    // Do not turn byte- or collection-valued overloads into UTF-8 operations.
    let dtype = DataTypeExpr::OfExpr(Box::new(input.clone()));
    let unsupported = dtype
        .clone()
        .equals(DataType::Binary.into())
        .or(dtype.matches(DataTypeSelector::Nested));
    let error = when(unsupported)
        .then(lit("unsupported Spark binary or collection overload"))
        .otherwise(lit(NULL))
        .raise_error();
    when(error.is_null())
        .then(input.strict_cast(DataType::String))
        .otherwise(lit(NULL))
}

fn literal_length(n: Expr) -> PolarsResult<Expr> {
    // Column lengths need Spark's ANSI argument coercion before slicing.
    polars_ensure!(matches!(&n, Expr::Literal(v) if v.get_datatype().is_integer() || v.get_datatype().is_null()), InvalidOperation: "expected an integer literal Spark string length");
    let n = n.strict_cast(DataType::Int32);
    Ok(when(n.clone().lt(lit(0))).then(lit(0)).otherwise(n))
}

fn position(s: Expr, pat: Expr, start: Option<Expr>) -> Expr {
    let null = s.clone().is_null().or(pat.clone().is_null());
    let Some(start) = start else {
        let found = s.str().find_literal(pat).strict_cast(DataType::Int32) + lit(1);
        return when(null)
            .then(lit(NULL))
            .otherwise(found.fill_null(lit(0)));
    };
    let start = start.strict_cast(DataType::Int32);
    let offset = start.clone().cast(DataType::Int64) - lit(1);
    let suffix = s.str().slice(offset, lit(NULL));
    let found = suffix
        .str()
        .find_literal(pat.clone())
        .strict_cast(DataType::Int32)
        + start.clone();
    // Spark checks a null start before null strings and always finds "" at 1.
    when(start.clone().is_null())
        .then(lit(0))
        .when(null)
        .then(lit(NULL))
        .when(start.lt(lit(1)))
        .then(lit(0))
        .when(pat.eq(lit("")))
        .then(lit(1))
        .otherwise(found.fill_null(lit(0)))
}
