"""Shared inputs for native, SQL and Spark ANSI arithmetic."""

import operator
from decimal import Decimal as D
from itertools import product

import polars as pl

NUMBERS = {
    "i8": pl.Int8,
    "i16": pl.Int16,
    "i32": pl.Int32,
    "i64": pl.Int64,
    "f32": pl.Float32,
    "f64": pl.Float64,
    "d10s2": pl.Decimal(10, 2),
    "d20s6": pl.Decimal(20, 6),
}
OPERATORS = {
    "add": (operator.add, "+"),
    "sub": (operator.sub, "-"),
    "mul": (operator.mul, "*"),
    "div": (operator.truediv, "/"),
    "rem": (operator.mod, "%"),
}

# Strings are typed columns, integers are Int32 scalars (not native weak literals).
Case = tuple[str, str | int, str | int]
CASES: dict[str, Case] = {
    f"{op}_column_{left}_{right}": (op, left, f"rhs_{right}")
    for op, left, right in product(OPERATORS, NUMBERS, NUMBERS)
}
CASES.update(
    {
        "add_scalar_i8_lit": ("add", "i8", 2),
        "add_scalar_lit_i8": ("add", 2, "rhs_i8"),
        "add_overflow_i64": ("add", "max_i64", "rhs_i64"),
        "div_zero_i32": ("div", "i32", "zero_i32"),
    }
)


def inputs() -> pl.DataFrame:
    columns = {
        "row": pl.Series(range(6), dtype=pl.Int32),
        "max_i64": pl.Series([2**63 - 1, 0, 1, 2, None, None], dtype=pl.Int64),
        "zero_i32": pl.Series([0, 0, 0, 0, None, None], dtype=pl.Int32),
    }
    for name, dtype in NUMBERS.items():
        if dtype.is_decimal():
            first = D("1.234567") if dtype.scale == 6 else D("1.20")
            left = [D("1.23"), D("-5.25"), D(0), D(9), None, None]
            right = [first, D("-3.50"), D(3), None, D(4), None]
        elif dtype.is_float():
            left = [-5.25, 7.0, 0.0, 9.0, None, None]
            right = [2.0, -3.5, 3.0, None, 4.0, None]
        else:
            left = [-5, 7, 0, 9, None, None]
            right = [2, -3, 3, None, 4, None]
        columns[name] = pl.Series(left, dtype=dtype)
        columns[f"rhs_{name}"] = pl.Series(right, dtype=dtype)
    return pl.DataFrame(columns)


def spark_expr(op: str, left: pl.Expr, right: pl.Expr) -> pl.Expr:
    return pl.Expr._from_pyexpr(
        pl._plr._spark_ansi_arithmetic(op, left._pyexpr, right._pyexpr)
    )


def projection(case: Case, personality: str) -> pl.Expr:
    op, left, right = case
    fn, symbol = OPERATORS[op]
    if personality in {"native", "spark"}:
        a, b = (
            pl.col(x) if isinstance(x, str) else pl.lit(x, pl.Int32)
            for x in (left, right)
        )
        return spark_expr(op, a, b) if personality == "spark" else fn(a, b)
    if personality == "sql":
        a, b = (x if isinstance(x, str) else f"CAST({x} AS INT)" for x in (left, right))
        return pl.sql_expr(f"{a} {symbol} {b}")
    raise ValueError(personality)
