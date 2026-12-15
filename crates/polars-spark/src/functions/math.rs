use std::f64::consts::{E, PI};

use polars_core::prelude::DataType;
use polars_error::PolarsResult;
use polars_lazy::prelude::{Expr, FunctionExpr, NULL, SqlBinaryOp, SqlFunction, lit, when};
use polars_plan::plans::typed_lit;
use spark_connect_proto::Expression;

use crate::expr::ExprContext;

fn remainder(l: Expr, r: Expr) -> Expr {
    // Spark and SQL truncate the quotient toward zero; Polars `%` floors it.
    l.map_binary(FunctionExpr::Sql(SqlFunction::Binary(SqlBinaryOp::Rem)), r)
}

fn log_input(x: Expr, lower_bound: f64) -> Expr {
    // Spark returns null outside the log domain but propagates NaN.
    when(x.clone().lt_eq(lit(lower_bound)))
        .then(lit(NULL))
        .otherwise(x)
}

fn ln(x: Expr) -> Expr {
    log_input(x, 0.0).log(lit(E))
}

fn power(base: Expr, exponent: Expr) -> Expr {
    // StrictMath.pow differs from powf for unit bases and non-finite exponents.
    when(
        base.clone()
            .abs()
            .eq(lit(1.0))
            .and(exponent.clone().is_finite().not()),
    )
    .then(lit(f64::NAN))
    // Polars can specialize pow(x, 0.5) to sqrt, which gives NaN for -inf.
    .when(
        base.clone()
            .eq(lit(f64::NEG_INFINITY))
            .and(exponent.clone().eq(lit(0.5))),
    )
    .then(lit(f64::INFINITY))
    .otherwise(base.pow(exponent))
}

pub(super) fn lower(
    ctx: &ExprContext,
    name: &str,
    args: &[Expression],
) -> PolarsResult<Option<Expr>> {
    let double = |arg| ctx.scalar(arg).map(|x| x.strict_cast(DataType::Float64));
    Ok(Some(match (name, args) {
        ("+", [l, r]) => ctx.scalar(l)? + ctx.scalar(r)?,
        ("-", [l, r]) => ctx.scalar(l)? - ctx.scalar(r)?,
        ("*", [l, r]) => ctx.scalar(l)? * ctx.scalar(r)?,
        ("/", [l, r]) => ctx.scalar(l)?.true_div(ctx.scalar(r)?),
        ("try_divide", [l, r]) => {
            let divisor = double(r)?;
            when(divisor.clone().eq(lit(0.0)))
                .then(lit(NULL))
                .otherwise(double(l)?.true_div(divisor))
        },
        ("%" | "mod", [l, r]) => remainder(ctx.scalar(l)?, ctx.scalar(r)?),
        ("pmod", [l, r]) => {
            let divisor = ctx.scalar(r)?;
            let rem = remainder(ctx.scalar(l)?, divisor.clone());
            when(rem.clone().lt(lit(0)))
                .then(remainder(rem.clone() + divisor.clone(), divisor))
                .otherwise(rem)
        },
        ("positive", [x]) => ctx.scalar(x)?,
        ("negate" | "negative", [x]) => -ctx.scalar(x)?,
        ("abs", [x]) => ctx.scalar(x)?.abs(),
        ("sign" | "signum", [x]) => double(x)?.sign(),
        ("&", [l, r]) => ctx.scalar(l)?.and(ctx.scalar(r)?),
        ("|", [l, r]) => ctx.scalar(l)?.or(ctx.scalar(r)?),
        ("^", [l, r]) => ctx.scalar(l)?.xor(ctx.scalar(r)?),
        ("~", [x]) => ctx.scalar(x)?.not(),
        // Long.bitCount sign-extends narrower integers before counting.
        ("bit_count", [x]) => ctx
            .scalar(x)?
            .strict_cast(DataType::Int64)
            .bitwise_count_ones()
            .strict_cast(DataType::Int32),
        ("ceil" | "ceiling" | "floor", [x]) => {
            // Spark's rounded double-to-long cast maps NaN to zero.
            let x = ctx.scalar(x)?.fill_nan(lit(0));
            let rounded = if name == "floor" { x.floor() } else { x.ceil() };
            rounded.strict_cast(DataType::Int64)
        },
        ("rint", [x]) => double(x)?.round(0, Default::default()),
        ("e", []) => typed_lit(E),
        ("pi", []) => typed_lit(PI),
        ("exp", [x]) => double(x)?.exp(),
        ("ln" | "log", [x]) => ln(double(x)?),
        ("log", [base, x]) => ln(double(x)?).true_div(ln(double(base)?)),
        ("log1p", [x]) => log_input(double(x)?, -1.0).log1p(),
        ("pow" | "power", [x, y]) => power(double(x)?, double(y)?),
        ("sqrt", [x]) => double(x)?.sqrt(),
        ("cbrt", [x]) => double(x)?.cbrt(),
        ("degrees", [x]) => double(x)?.degrees(),
        ("radians", [x]) => double(x)?.radians(),
        ("cos", [x]) => double(x)?.cos(),
        ("cot", [x]) => double(x)?.cot(),
        ("sec", [x]) => lit(1.0).true_div(double(x)?.cos()),
        ("atan2", [y, x]) => {
            // Spark treats either sign of zero as +0 before choosing the quadrant.
            (double(y)? + lit(0.0)).arctan2(double(x)? + lit(0.0))
        },
        ("cosh", [x]) => double(x)?.cosh(),
        ("tanh", [x]) => double(x)?.tanh(),
        ("acosh", [x]) => double(x)?.arccosh(),
        ("asinh", [x]) => double(x)?.arcsinh(),
        ("atanh", [x]) => {
            // Spark uses this log1p difference rather than the platform atanh.
            let x = double(x)?;
            lit(0.5) * (x.clone().log1p() - (-x).log1p())
        },
        _ => return Ok(None),
    }))
}
