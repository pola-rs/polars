from __future__ import annotations

import itertools
import pickle
import re
from functools import reduce

import numpy as np
import pytest

import polars as pl
from polars.exceptions import (
    ArgumentRemovedError,
    ComputeError,
    InvalidOperationError,
)
from polars.testing import assert_frame_equal


@pytest.mark.may_fail_cloud  # reason: eager - return_dtype must be set
def test_map_return_py_object() -> None:
    df = pl.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})

    result = df.select(
        [
            pl.all().map_batches(
                lambda s: reduce(lambda a, b: a + b, s), returns_scalar=True
            )
        ]
    )

    expected = pl.DataFrame({"A": [6], "B": [15]})
    assert_frame_equal(result, expected)


@pytest.mark.may_fail_cloud  # reason: eager - return_dtype must be set
def test_map_no_dtype_set_8531() -> None:
    df = pl.DataFrame({"a": [1]})

    result = df.with_columns(
        pl.col("a").map_batches(lambda x: x * 2).shift(n=0, fill_value=0)
    )

    expected = pl.DataFrame({"a": [2]})
    assert_frame_equal(result, expected)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # cut
def test_error_on_reducing_map() -> None:
    df = pl.DataFrame(
        {"id": [0, 0, 0, 1, 1, 1], "t": [2, 4, 5, 10, 11, 14], "y": [0, 1, 1, 2, 3, 4]}
    )
    assert_frame_equal(
        df.group_by("id").agg(
            pl.map_batches(["t", "y"], np.mean, pl.Float64(), returns_scalar=True)
        ),
        pl.DataFrame(
            {
                "id": [0, 1],
                "t": [2.166667, 7.333333],
            }
        ),
        check_row_order=False,
    )

    df = pl.DataFrame({"x": [1, 2, 3, 4], "group": [1, 2, 1, 2]})

    with pytest.raises(
        InvalidOperationError,
        match=(
            r"output length of `map` \(1\) must be equal to "
            r"the input length \(4\); consider using `apply` instead"
        ),
    ):
        df.select(
            pl.col("x")
            .map_batches(
                lambda x: pl.Series(
                    [x.cut(breaks=[1, 2, 3], include_breaks=True).struct.unnest()]
                ),
                is_elementwise=True,
            )
            .over("group")
        )


def test_map_batches_group() -> None:
    df = pl.DataFrame(
        {"id": [0, 0, 0, 1, 1, 1], "t": [2, 4, 5, 10, 11, 14], "y": [0, 1, 1, 2, 3, 4]}
    )
    with pytest.raises(
        TypeError,
        match="`map` with `returns_scalar=False` must return a Series; found 'int'",
    ):
        df.group_by("id").agg(
            pl.col("t").map_batches(lambda s: s.sum(), return_dtype=pl.self_dtype())
        )
    # If returns_scalar is True, the result won't be wrapped in a list:
    assert df.group_by("id").agg(
        pl.col("t").map_batches(
            lambda s: s.sum(), returns_scalar=True, return_dtype=pl.self_dtype()
        )
    ).sort("id").to_dict(as_series=False) == {"id": [0, 1], "t": [11, 35]}


def test_ufunc_args() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]})
    result = df.select(
        z=np.add(pl.col("a"), pl.col("b"))  # type: ignore[call-overload]
    )
    expected = pl.DataFrame({"z": [3, 6, 9]})
    assert_frame_equal(result, expected)
    result = df.select(z=np.add(2, pl.col("a")))  # type: ignore[call-overload]
    expected = pl.DataFrame({"z": [3, 4, 5]})
    assert_frame_equal(result, expected)


@pytest.mark.may_fail_lazy_schema  # reason: validate_output_schema=False
def test_lazy_map_schema() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["a", "b", "c"]})

    # identity
    assert_frame_equal(df.lazy().map_batches(lambda x: x).collect(), df)

    def custom(df: pl.DataFrame) -> pl.Series:
        return df["a"]

    with pytest.raises(
        ComputeError,
        match=r"Expected 'LazyFrame\.map' to return a 'DataFrame', got a",
    ):
        df.lazy().map_batches(custom).collect()  # type: ignore[arg-type]

    def custom2(
        df: pl.DataFrame,
    ) -> pl.DataFrame:
        # changes schema
        return df.select(pl.all().cast(pl.String))

    with pytest.raises(
        ComputeError,
        match=r"The output schema of 'LazyFrame\.map' is incorrect\. Expected",
    ):
        df.lazy().map_batches(custom2).collect()

    assert df.lazy().map_batches(
        custom2, validate_output_schema=False
    ).collect().to_dict(as_series=False) == {"a": ["1", "2", "3"], "b": ["a", "b", "c"]}


def test_map_batches_collect_schema_17327() -> None:
    df = pl.LazyFrame({"a": [1, 1, 1], "b": [2, 3, 4]})
    q = df.group_by("a").agg(
        pl.col("b").map_batches(lambda s: s, return_dtype=pl.self_dtype())
    )
    expected = pl.Schema({"a": pl.Int64(), "b": pl.List(pl.Int64)})
    assert q.collect_schema() == expected


@pytest.mark.may_fail_cloud  # reason: eager - return_dtype must be set
@pytest.mark.parametrize(
    ("data", "literal", "expected_data"),
    [
        ([0, 1, 2, 3], 10, [10, 11, 12, 13]),
        ([0.0, 1.0, 2.0, 3.0], 10.5, [10.5, 11.5, 12.5, 13.5]),
        (["hello", "world"], " there", ["hello there", "world there"]),
    ],
)
def test_map_batches_no_return_dtype_25601(
    data: list[object], literal: object, expected_data: list[object]
) -> None:
    # previously this would panic with "internal error: entered unreachable code"
    # when trying to create default values for Unknown dtype literal inference
    result = pl.DataFrame({"colx": data}).select(
        pl.map_batches(
            exprs=["colx", pl.lit(literal)],
            function=lambda d: d[0] + d[1],
            return_dtype=None,
        )
    )
    expected = pl.DataFrame({"colx": expected_data})
    assert_frame_equal(result, expected)


def test_removed_no_optimizations_parameter() -> None:
    lf = pl.LazyFrame({"a": [1]})
    msg = (
        "Use the `predicate_pushdown`, `projection_pushdown`,"
        " and `slice_pushdown` flags instead."
    )
    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        lf.map_batches(lambda df: df, no_optimizations=True)  # type: ignore[call-arg]


def test_map_batches_reused_expr_resolves_dtype_per_use() -> None:
    e = pl.col("x").map_batches(
        lambda s: s, return_dtype=pl.self_dtype(), is_elementwise=True
    )
    inferred = pl.col("x").map_elements(lambda v: v)

    for expr in [e, inferred]:
        assert pl.DataFrame({"x": [1]}).select(expr).dtypes == [pl.Int64]
        assert pl.DataFrame({"x": ["a"]}).select(expr).dtypes == [pl.String]

    lf = (
        pl.LazyFrame({"x": [1]}).select(e).select(pl.col("x").cast(pl.String)).select(e)
    )
    assert lf.collect_schema() == {"x": pl.String}
    assert_frame_equal(lf.collect(), pl.DataFrame({"x": ["1"]}))

    e = pl.all().map_batches(lambda s: s, return_dtype=pl.self_dtype())
    lf = pl.LazyFrame({"a": [1], "b": ["s"], "c": [1.0]})
    expected = {"a": pl.Int64, "b": pl.String, "c": pl.Float64}
    assert lf.select(e).collect_schema() == expected
    assert lf.select(pickle.loads(pickle.dumps(e))).collect().schema == expected

    e = pl.all().map_batches(lambda s: s if s.name == "a" else s.cast(pl.String))
    lf = pl.LazyFrame({"a": [1], "b": [1]})
    assert lf.select(e).collect().schema == {"a": pl.Int64, "b": pl.String}


def test_map_batches_reused_expr_cse() -> None:
    calls = []

    def record(s: pl.Series) -> pl.Series:
        calls.append(s.name)
        return s

    e = pl.all().map_batches(record, return_dtype=pl.self_dtype(), is_elementwise=True)
    lf = pl.LazyFrame({"a": [1], "b": ["s"], "c": [1.0]})
    lf.select(e.name.suffix("1"), e.name.suffix("2")).collect()
    assert sorted(calls) == ["a", "b", "c"]


def test_map_batches_inference_not_repeated_by_inspect() -> None:
    calls = []

    def record(s: pl.Series) -> pl.Series:
        calls.append(s.name)
        return s

    e = pl.col("x").map_batches(record)
    lf = pl.LazyFrame({"x": [1]})
    lf.select(e).collect_schema()
    base = len(calls)

    for _ in range(6):
        e = e.inspect()
    calls.clear()
    assert lf.select(e).collect_schema() == {"x": pl.Int64}
    assert len(calls) == base


def test_map_batches_output_dtype_errors() -> None:
    lf = pl.LazyFrame()
    assert lf.select(pl.lit(1).inspect()).collect_schema() == {"literal": pl.Int32}

    e = pl.col("s").str.json_decode(pl.Unknown).inspect()
    with pytest.raises(
        InvalidOperationError, match="could not resolve the output dtype"
    ):
        pl.LazyFrame({"s": ["2"]}).select(e).collect_schema()

    e = pl.map_batches([], lambda _: pl.Series([1]), return_dtype=pl.Int64)
    with pytest.raises(ComputeError, match="didn't get any inputs"):
        lf.select(e).collect_schema()


def test_map_scalar_column_evaluated_per_row() -> None:
    # A literal that `with_columns` broadcasts is stored as one repeated value.
    df = pl.DataFrame({"a": range(100)}).with_columns(x=pl.lit(1))
    counter = itertools.count()
    exprs = [
        pl.col("x").map_elements(lambda _: next(counter), return_dtype=pl.Int64),
        pl.col("x").map_batches(
            lambda s: pl.Series([next(counter) for _ in range(len(s))]),
            return_dtype=pl.Int64,
            is_elementwise=True,
        ),
    ]
    for e in exprs:
        assert df.select(e.n_unique()).item() == 100
        assert df.lazy().select(e.n_unique()).collect().item() == 100
