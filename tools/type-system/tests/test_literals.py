"""Current observations, not a choice of default for LIT-001."""

import polars as pl
import pytest

from typing_checks import check_query


@pytest.mark.parametrize(
    ("value", "dtype", "result"),
    [
        (255, pl.UInt8, 0),
        (256, pl.UInt16, 257),
        (-1, pl.Int16, 0),
        (700, pl.UInt16, 701),
    ],
)
def test_integer_fit(value, dtype, result):
    x = pl.col("x")
    typed = pl.lit(value, dtype=pl.Int32)
    query = pl.LazyFrame({"x": [1, None]}, schema={"x": pl.UInt8}).select(
        left=value + x, right=x + value, typed=x + typed
    )
    check_query(
        query,
        schema={"left": dtype, "right": dtype, "typed": pl.Int32},
        rows=[(result, result, value + 1), (None, None, None)],
    )


def test_division_precision_before_cast():
    f = pl.col("f")
    typed = pl.lit(1, dtype=pl.Int32)
    query = pl.LazyFrame({"f": [3.0]}, schema={"f": pl.Float32}).select(
        weak=1 / f,
        typed=typed / f,
        widened=(1 / f).cast(pl.Float64),
        weak_right=f / 1,
        typed_right=f / typed,
    )
    check_query(
        query,
        schema={
            "weak": pl.Float32,
            "typed": pl.Float64,
            "widened": pl.Float64,
            "weak_right": pl.Float32,
            "typed_right": pl.Float64,
        },
        rows=[(0.3333333432674408, 0.3333333333333333, 0.3333333432674408, 3.0, 3.0)],
    )


def test_float_division_left_mismatch():
    f = pl.col("f")
    typed = pl.lit(1.5, dtype=pl.Float64)
    query = pl.LazyFrame({"f": [3.0]}, schema={"f": pl.Float32}).select(
        left=1.5 / f, right=f / 1.5, typed=typed / f
    )
    check_query(
        query,
        planned={"left": pl.Float64, "right": pl.Float32, "typed": pl.Float64},
        schema={"left": pl.Float32, "right": pl.Float32, "typed": pl.Float64},
        rows=[(0.5, 2.0, 0.5)],
    )


def test_wrapped_literal():
    lf = pl.LazyFrame({"x": [1], "f": [3.0]}, schema={"x": pl.UInt8, "f": pl.Float32})
    weak = pl.lit(2)
    typed = pl.lit(2, dtype=pl.Int32)
    query = lf.select(
        standalone=weak.abs(),
        contextual=weak.abs() + pl.col("f"),
        typed=typed.abs() + pl.col("f"),
        sorted=pl.col("x") + (weak.sort() + 1),
    )
    check_query(
        query,
        schema={
            "standalone": pl.Int32,
            "contextual": pl.Float32,
            "typed": pl.Float64,
            "sorted": pl.UInt8,
        },
        rows=[(2, 5.0, 5.0, 4)],
    )


@pytest.mark.parametrize("simplify", [False, True], ids=["unfolded", "folded"])
@pytest.mark.parametrize(
    ("left", "right", "folded_dtype", "result"),
    [(300, -1, pl.UInt16, 300), (-300, 301, pl.UInt8, 2)],
)
def test_folded_child_31386(left, right, folded_dtype, result, simplify):
    query = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8}).select(
        out=pl.col("x") + (pl.lit(left) + pl.lit(right))
    )
    check_query(
        query,
        simplify=simplify,
        planned={"out": pl.Int16},
        schema={"out": folded_dtype if simplify else pl.Int16},
        rows=[(result,)],
    )


@pytest.mark.parametrize("simplify", [False, True], ids=["unfolded", "folded"])
def test_folded_overflow(simplify):
    query = pl.LazyFrame().select(out=pl.lit(2**31 - 1) + pl.lit(1))
    check_query(
        query,
        simplify=simplify,
        planned={"out": pl.Int32},
        schema={"out": pl.Int64 if simplify else pl.Int32},
        rows=[(2**31 if simplify else -(2**31),)],
    )
