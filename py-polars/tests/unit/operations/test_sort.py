from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pytest
from hypothesis import given

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import dataframes, series

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType, PolarsDataType
    from tests.conftest import PlMonkeyPatch


@pytest.mark.slow
@given(
    s=series(
        excluded_dtypes=[
            pl.Object,  # Unsortable type
            pl.Struct,  # Bug, see: https://github.com/pola-rs/polars/issues/17007
        ],
    )
)
def test_series_sort_idempotent(s: pl.Series) -> None:
    result = s.sort()
    assert result.len() == s.len()
    assert_series_equal(result, result.sort())


@pytest.mark.slow
@given(
    df=dataframes(
        excluded_dtypes=[
            pl.Object,  # Unsortable type
            pl.Null,  # Bug, see: https://github.com/pola-rs/polars/issues/17007
            pl.Decimal,  # Bug, see: https://github.com/pola-rs/polars/issues/17009
            pl.Categorical(),  # Bug, see: https://github.com/pola-rs/polars/issues/20364
        ],
    )
)
def test_df_sort_idempotent(df: pl.DataFrame) -> None:
    cols = df.columns
    result = df.sort(cols, maintain_order=True)
    assert result.shape == df.shape
    assert_frame_equal(result, result.sort(cols, maintain_order=True))


def test_sort_dates_multiples() -> None:
    df = pl.DataFrame(
        [
            pl.Series(
                "date",
                [
                    "2021-01-01 00:00:00",
                    "2021-01-01 00:00:00",
                    "2021-01-02 00:00:00",
                    "2021-01-02 00:00:00",
                    "2021-01-03 00:00:00",
                ],
            ).str.strptime(pl.Datetime, "%Y-%m-%d %T"),
            pl.Series("values", [5, 4, 3, 2, 1]),
        ]
    )

    expected = [4, 5, 2, 3, 1]

    # datetime
    out: pl.DataFrame = df.sort(["date", "values"])
    assert out["values"].to_list() == expected

    # Date
    out = df.with_columns(pl.col("date").cast(pl.Date)).sort(["date", "values"])
    assert out["values"].to_list() == expected


@pytest.mark.parametrize(
    ("sort_function", "expected"),
    [
        (
            lambda x: x,
            ([3, 1, 2, 5, 4], [4, 5, 2, 1, 3], [5, 4, 3, 1, 2], [1, 2, 3, 4, 5]),
        ),
        (
            lambda x: x.sort("b", descending=True, maintain_order=True),
            ([3, 1, 2, 5, 4], [4, 5, 2, 1, 3], [5, 4, 3, 1, 2], [1, 2, 3, 4, 5]),
        ),
        (
            lambda x: x.sort("b", "c", descending=False, maintain_order=True),
            ([3, 1, 2, 5, 4], [4, 5, 2, 1, 3], [5, 4, 3, 1, 2], [3, 1, 2, 5, 4]),
        ),
    ],
)
def test_sort_by(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
    expected: tuple[list[int], list[int], list[int], list[int]],
) -> None:
    df = pl.DataFrame(
        {"a": [1, 2, 3, 4, 5], "b": [1, 1, 1, 2, 2], "c": [2, 3, 1, 2, 1]}
    )
    df = sort_function(df)
    by: list[pl.Expr | str]
    for by in [["b", "c"], [pl.col("b"), "c"]]:  # type: ignore[assignment]
        out = df.select(pl.col("a").sort_by(by))
        assert out["a"].to_list() == expected[0]

    # Columns as positional arguments are also accepted
    out = df.select(pl.col("a").sort_by("b", "c"))
    assert out["a"].to_list() == expected[0]

    out = df.select(pl.col("a").sort_by(by, descending=False))
    assert out["a"].to_list() == expected[0]

    out = df.select(pl.col("a").sort_by(by, descending=True))
    assert out["a"].to_list() == expected[1]

    out = df.select(pl.col("a").sort_by(by, descending=[True, False]))
    assert out["a"].to_list() == expected[2]

    # by can also be a single column
    out = df.select(pl.col("a").sort_by("b", descending=[False], maintain_order=True))
    assert out["a"].to_list() == expected[3]


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("a", descending=False, maintain_order=True),
        lambda x: x.sort("a", descending=True, maintain_order=True),
        lambda x: x.sort("a", descending=False, nulls_last=True),
    ],
)
def test_expr_sort_by_nulls_last(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    df = pl.DataFrame({"a": [1, 2, None, None, 5], "b": [None, 1, 1, 2, None]})
    df = sort_function(df)

    # nulls last
    out = df.select(pl.all().sort_by("a", nulls_last=True))
    assert out["a"].to_list() == [1, 2, 5, None, None]
    # We don't maintain order so there are two possibilities
    assert out["b"].to_list()[:3] == [None, 1, None]
    assert out["b"].to_list()[3:] in [[1, 2], [2, 1]]

    # nulls first (default)
    for out in (
        df.select(pl.all().sort_by("a", nulls_last=False)),
        df.select(pl.all().sort_by("a")),
    ):
        assert out["a"].to_list() == [None, None, 1, 2, 5]
        # We don't maintain order so there are two possibilities
        assert out["b"].to_list()[2:] == [None, 1, None]
        assert out["b"].to_list()[:2] in [[1, 2], [2, 1]]


def test_expr_sort_by_multi_nulls_last() -> None:
    df = pl.DataFrame({"x": [None, 1, None, 3], "y": [3, 2, None, 1]})

    res = df.sort("x", "y", nulls_last=[False, True])
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 1, 3],
        "y": [3, None, 2, 1],
    }

    res = df.sort("x", "y", nulls_last=[True, False])
    assert res.to_dict(as_series=False) == {
        "x": [1, 3, None, None],
        "y": [2, 1, None, 3],
    }

    res = df.sort("x", "y", nulls_last=[True, False], descending=True)
    assert res.to_dict(as_series=False) == {
        "x": [3, 1, None, None],
        "y": [1, 2, None, 3],
    }

    res = df.sort("x", "y", nulls_last=[False, True], descending=True)
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [3, None, 1, 2],
    }

    res = df.sort("x", "y", nulls_last=[False, True], descending=[True, False])
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [3, None, 1, 2],
    }


def test_sort_by_exprs() -> None:
    # make sure that the expression does not overwrite columns in the dataframe
    df = pl.DataFrame({"a": [1, 2, -1, -2]})
    out = df.sort(pl.col("a").abs()).to_series()

    assert out.to_list() == [1, -1, 2, -2]


@pytest.mark.parametrize(
    ("sort_function", "expected"),
    [
        (lambda x: x, ([0, 1, 2, 3, 4], [3, 4, 0, 1, 2])),
        (
            lambda x: x.sort(descending=False, nulls_last=True),
            ([0, 1, 2, 3, 4], [3, 4, 0, 1, 2]),
        ),
        (
            lambda x: x.sort(descending=False, nulls_last=False),
            ([2, 3, 4, 0, 1], [0, 1, 2, 3, 4]),
        ),
    ],
)
def test_arg_sort_nulls(
    sort_function: Callable[[pl.Series], pl.Series],
    expected: tuple[list[int], list[int]],
) -> None:
    a = pl.Series("a", [1.0, 2.0, 3.0, None, None])

    a = sort_function(a)

    assert a.arg_sort(nulls_last=True).to_list() == expected[0]
    assert a.arg_sort(nulls_last=False).to_list() == expected[1]

    res = a.to_frame().sort(by="a", nulls_last=False).to_series().to_list()
    assert res == [None, None, 1.0, 2.0, 3.0]

    res = a.to_frame().sort(by="a", nulls_last=True).to_series().to_list()
    assert res == [1.0, 2.0, 3.0, None, None]


def test_arg_sort_by_nulls() -> None:
    order = [0, 2, 1, 3, 4]
    df = pl.DataFrame({"x": [None] * 5, "y": [None] * 5, "z": order})
    assert_frame_equal(
        df.select(pl.arg_sort_by("x", "y", "z")),
        pl.DataFrame({"x": order}, schema={"x": pl.get_index_type()}),
    )


@pytest.mark.parametrize(
    ("nulls_last", "expected"),
    [
        (True, [0, 1, 4, 3, 2]),
        (False, [2, 3, 0, 1, 4]),
        ([True, False], [0, 1, 4, 2, 3]),
        ([False, True], [3, 2, 0, 1, 4]),
    ],
)
def test_expr_arg_sort_nulls_last(
    nulls_last: bool | list[bool], expected: list[int]
) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, None, None, 5],
            "b": [1, 2, None, 1, None],
            "c": [2, 3, 1, 2, 1],
        },
    )

    out = (
        df.select(pl.arg_sort_by("a", "b", nulls_last=nulls_last, maintain_order=True))
        .to_series()
        .to_list()
    )
    assert out == expected


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("Id", descending=False, maintain_order=True),
        lambda x: x.sort("Id", descending=True, maintain_order=True),
    ],
)
def test_arg_sort_window_functions(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    df = pl.DataFrame({"Id": [1, 1, 2, 2, 3, 3], "Age": [1, 2, 3, 4, 5, 6]})
    df = sort_function(df)

    out = df.select(
        pl.col("Age").arg_sort().over("Id").alias("arg_sort"),
        pl.arg_sort_by("Age").over("Id").alias("arg_sort_by"),
    )
    assert (
        out["arg_sort"].to_list() == out["arg_sort_by"].to_list() == [0, 1, 0, 1, 0, 1]
    )


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("val", descending=False, maintain_order=True),
        lambda x: x.sort("val", descending=True, maintain_order=True),
    ],
)
def test_sort_nans_3740(sort_function: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
    df = pl.DataFrame(
        {
            "key": [1, 2, 3, 4, 5],
            "val": [0.0, None, float("nan"), float("-inf"), float("inf")],
        }
    )
    df = sort_function(df)
    assert df.sort("val")["key"].to_list() == [2, 4, 1, 5, 3]


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("a", descending=False, maintain_order=True),
        lambda x: x.sort("a", descending=True, maintain_order=True),
    ],
)
def test_sort_by_exps_nulls_last(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    df = pl.DataFrame({"a": [1, 3, -2, None, 1]}).with_row_index()
    df = sort_function(df)

    assert df.sort(pl.col("a") ** 2, nulls_last=True).to_dict(as_series=False) == {
        "index": [0, 4, 2, 1, 3],
        "a": [1, 1, -2, 3, None],
    }


def test_sort_aggregation_fast_paths() -> None:
    df = pl.DataFrame(
        {
            "a": [None, 3, 2, 1],
            "b": [3, 2, 1, None],
            "c": [3, None, None, None],
            "e": [None, None, None, 1],
            "f": [1, 2, 5, 1],
        }
    )

    expected = df.select(
        pl.all().max().name.suffix("_max"),
        pl.all().min().name.suffix("_min"),
    )

    assert expected.to_dict(as_series=False) == {
        "a_max": [3],
        "b_max": [3],
        "c_max": [3],
        "e_max": [1],
        "f_max": [5],
        "a_min": [1],
        "b_min": [1],
        "c_min": [3],
        "e_min": [1],
        "f_min": [1],
    }

    for descending in [True, False]:
        for null_last in [True, False]:
            out = df.select(
                pl.all()
                .sort(descending=descending, nulls_last=null_last)
                .max()
                .name.suffix("_max"),
                pl.all()
                .sort(descending=descending, nulls_last=null_last)
                .min()
                .name.suffix("_min"),
            )
            assert_frame_equal(out, expected)


@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int16, pl.Int32, pl.Int64])
def test_sorted_join_and_dtypes(dtype: PolarsDataType) -> None:
    df_a = (
        pl.DataFrame({"a": [-5, -2, 3, 3, 9, 10]})
        .with_row_index()
        .with_columns(pl.col("a").cast(dtype).set_sorted())
    )

    df_b = pl.DataFrame({"a": [-2, -3, 3, 10]}).with_columns(
        pl.col("a").cast(dtype).set_sorted()
    )

    result_inner = df_a.join(df_b, on="a", how="inner")
    assert_frame_equal(
        result_inner,
        pl.DataFrame(
            {
                "index": [1, 2, 3, 5],
                "a": [-2, 3, 3, 10],
            },
            schema={"index": pl.get_index_type(), "a": dtype},
        ),
        check_row_order=False,
    )

    result_left = df_a.join(df_b, on="a", how="left")
    assert_frame_equal(
        result_left,
        pl.DataFrame(
            {
                "index": [0, 1, 2, 3, 4, 5],
                "a": [-5, -2, 3, 3, 9, 10],
            },
            schema={"index": pl.get_index_type(), "a": dtype},
        ),
        check_row_order=False,
    )


def test_sorted_fast_paths() -> None:
    s = pl.Series([1, 2, 3]).sort()
    rev = s.sort(descending=True)

    assert rev.to_list() == [3, 2, 1]
    assert s.sort().to_list() == [1, 2, 3]

    s = pl.Series([None, 1, 2, 3]).sort()
    rev = s.sort(descending=True)
    assert rev.to_list() == [None, 3, 2, 1]
    assert rev.sort(descending=True).to_list() == [None, 3, 2, 1]
    assert rev.sort().to_list() == [None, 1, 2, 3]


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        (
            pl.DataFrame({"Idx": [0, 1, 2, 3, 4, 5, 6], "Val": [0, 1, 2, 3, 4, 5, 6]}),
            (
                [[0, 1, 2, 3, 4, 5, 6]],
                [[6, 5, 4, 3, 2, 1, 0]],
                [[0, 1, 2, 3, 4, 5, 6]],
                [[6, 5, 4, 3, 2, 1, 0]],
            ),
        ),
        (
            pl.DataFrame(
                {"Idx": [0, 1, 2, 3, 4, 5, 6], "Val": [0, 1, None, 3, None, 5, 6]}
            ),
            # We don't use maintain order here, so it might as well do anything
            # with the None elements.
            (
                [[0, 1, 3, 5, 6, 2, 4], [0, 1, 3, 5, 6, 4, 2]],
                [[6, 5, 3, 1, 0, 2, 4], [6, 5, 3, 1, 0, 4, 2]],
                [[2, 4, 0, 1, 3, 5, 6], [4, 2, 0, 1, 3, 5, 6]],
                [[2, 4, 6, 5, 3, 1, 0], [4, 2, 6, 5, 3, 1, 0]],
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x.sort("Val", descending=False, nulls_last=True),
        lambda x: x.sort("Val", descending=True, nulls_last=True),
        lambda x: x.sort("Val", descending=False, nulls_last=False),
        lambda x: x.sort("Val", descending=True, nulls_last=False),
    ],
)
def test_sorted_arg_sort_fast_paths(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
    df: pl.DataFrame,
    expected: tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]],
) -> None:
    # Test that an already sorted df is correctly sorted (by a single column)
    # In certain cases below we will not go through fast path; this test
    # is to assert correctness of sorting.

    df = sort_function(df)
    # s will be sorted
    s = df["Val"]

    # Test dataframe.sort
    assert (
        df.sort("Val", descending=False, nulls_last=True)["Idx"].to_list()
        in expected[0]
    )
    assert (
        df.sort("Val", descending=True, nulls_last=True)["Idx"].to_list() in expected[1]
    )
    assert (
        df.sort("Val", descending=False, nulls_last=False)["Idx"].to_list()
        in expected[2]
    )
    assert (
        df.sort("Val", descending=True, nulls_last=False)["Idx"].to_list()
        in expected[3]
    )
    # Test series.arg_sort
    assert (
        df["Idx"][s.arg_sort(descending=False, nulls_last=True)].to_list()
        in expected[0]
    )
    assert (
        df["Idx"][s.arg_sort(descending=True, nulls_last=True)].to_list() in expected[1]
    )
    assert (
        df["Idx"][s.arg_sort(descending=False, nulls_last=False)].to_list()
        in expected[2]
    )
    assert (
        df["Idx"][s.arg_sort(descending=True, nulls_last=False)].to_list()
        in expected[3]
    )


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("val", descending=False, maintain_order=True),
    ],
)
def test_arg_sort_rank_nans(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    df = pl.DataFrame(
        {
            "val": [1.0, float("nan")],
        }
    )
    df = sort_function(df)
    assert (
        df.with_columns(
            pl.col("val").rank().alias("rank"),
            pl.col("val").arg_sort().alias("arg_sort"),
        ).select(["rank", "arg_sort"])
    ).to_dict(as_series=False) == {"rank": [1.0, 2.0], "arg_sort": [0, 1]}


def test_set_sorted_schema() -> None:
    assert (
        pl.DataFrame({"A": [0, 1]})
        .lazy()
        .with_columns(pl.col("A").set_sorted())
        .collect_schema()
    ) == {"A": pl.Int64}


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("foo", descending=False, maintain_order=True),
        lambda x: x.sort("foo", descending=True, maintain_order=True),
    ],
)
def test_sort_slice_fast_path_5245(
    sort_function: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    df = pl.DataFrame(
        {
            "foo": ["f", "c", "b", "a"],
            "bar": [1, 2, 3, 4],
        }
    ).lazy()
    df = sort_function(df)

    assert df.sort("foo").limit(1).select("foo").collect().to_dict(as_series=False) == {
        "foo": ["a"]
    }


def test_explicit_list_agg_sort_in_group_by() -> None:
    df = pl.DataFrame({"A": ["a", "a", "a", "b", "b", "a"], "B": [1, 2, 3, 4, 5, 6]})

    # this was col().implode().sort() before we changed the logic
    result = df.group_by("A").agg(pl.col("B").sort(descending=True)).sort("A")
    expected = df.group_by("A").agg(pl.col("B").sort(descending=True)).sort("A")
    assert_frame_equal(result, expected)


def test_sorted_join_query_5406() -> None:
    df = (
        pl.DataFrame(
            {
                "Datetime": [
                    "2022-11-02 08:00:00",
                    "2022-11-02 08:00:00",
                    "2022-11-02 08:01:00",
                    "2022-11-02 07:59:00",
                    "2022-11-02 08:02:00",
                    "2022-11-02 08:02:00",
                ],
                "Group": ["A", "A", "A", "B", "B", "B"],
                "Value": [1, 2, 1, 1, 2, 1],
            }
        )
        .with_columns(pl.col("Datetime").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"))
        .with_row_index("RowId")
    )

    df1 = df.sort(by=["Datetime", "RowId"])

    filter1 = (
        df1.group_by(["Datetime", "Group"])
        .agg([pl.all().sort_by("Value", descending=True).first()])
        .sort(["Datetime", "RowId"])
    )

    out = df1.join(filter1, on="RowId", how="left").select(
        pl.exclude(["Datetime_right", "Group_right"])
    )
    assert_series_equal(
        out["Value_right"],
        pl.Series("Value_right", [1, None, 2, 1, 2, None]),
        check_order=False,
    )


def test_sort_by_in_over_5499() -> None:
    df = pl.DataFrame(
        {
            "group": [1, 1, 1, 2, 2, 2],
            "idx": pl.arange(0, 6, eager=True),
            "a": [1, 3, 2, 3, 1, 2],
        }
    )
    assert df.select(
        pl.col("idx").sort_by("a").over("group").alias("sorted_1"),
        pl.col("idx").shift(1).sort_by("a").over("group").alias("sorted_2"),
    ).to_dict(as_series=False) == {
        "sorted_1": [0, 2, 1, 4, 5, 3],
        "sorted_2": [None, 1, 0, 3, 4, None],
    }


def test_merge_sorted() -> None:
    df_a = (
        pl.datetime_range(
            datetime(2022, 1, 1), datetime(2022, 12, 1), "1mo", eager=True
        )
        .to_frame("range")
        .with_row_index()
    )

    df_b = (
        pl.datetime_range(
            datetime(2022, 1, 1), datetime(2022, 12, 1), "2mo", eager=True
        )
        .to_frame("range")
        .with_row_index()
        .with_columns(pl.col("index") * 10)
    )
    out = df_a.merge_sorted(df_b, key="range")
    assert out["range"].is_sorted()
    assert out.to_dict(as_series=False) == {
        "index": [0, 0, 1, 2, 10, 3, 4, 20, 5, 6, 30, 7, 8, 40, 9, 10, 50, 11],
        "range": [
            datetime(2022, 1, 1, 0, 0),
            datetime(2022, 1, 1, 0, 0),
            datetime(2022, 2, 1, 0, 0),
            datetime(2022, 3, 1, 0, 0),
            datetime(2022, 3, 1, 0, 0),
            datetime(2022, 4, 1, 0, 0),
            datetime(2022, 5, 1, 0, 0),
            datetime(2022, 5, 1, 0, 0),
            datetime(2022, 6, 1, 0, 0),
            datetime(2022, 7, 1, 0, 0),
            datetime(2022, 7, 1, 0, 0),
            datetime(2022, 8, 1, 0, 0),
            datetime(2022, 9, 1, 0, 0),
            datetime(2022, 9, 1, 0, 0),
            datetime(2022, 10, 1, 0, 0),
            datetime(2022, 11, 1, 0, 0),
            datetime(2022, 11, 1, 0, 0),
            datetime(2022, 12, 1, 0, 0),
        ],
    }


def test_merge_sorted_one_empty() -> None:
    df1 = pl.DataFrame({"key": [1, 2, 3], "a": [1, 2, 3]})
    df2 = pl.DataFrame([], schema=df1.schema)
    out = df1.merge_sorted(df2, key="a")
    assert_frame_equal(out, df1)
    out = df2.merge_sorted(df1, key="a")
    assert_frame_equal(out, df1)


def test_sort_args() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, None],
            "b": [6.0, 5.0, 4.0],
            "c": ["a", "c", "b"],
        }
    )
    expected = pl.DataFrame(
        {
            "a": [None, 1, 2],
            "b": [4.0, 6.0, 5.0],
            "c": ["b", "a", "c"],
        }
    )

    # Single column name
    result = df.sort("a")
    assert_frame_equal(result, expected)

    # Column names as list
    result = df.sort(["a", "b"])
    assert_frame_equal(result, expected)

    # Column names as positional arguments
    result = df.sort("a", "b")
    assert_frame_equal(result, expected)

    # nulls_last
    result = df.sort("a", nulls_last=True)
    assert_frame_equal(result, df)


def test_sort_type_coercion_6892() -> None:
    df = pl.DataFrame({"a": [2, 1], "b": [2, 3]})
    assert df.lazy().sort(pl.col("a") // 2).collect().to_dict(as_series=False) == {
        "a": [1, 2],
        "b": [3, 2],
    }


@pytest.mark.slow
def test_sort_row_fmt(str_ints_df: pl.DataFrame) -> None:
    # we sort nulls_last as this will always dispatch
    # to row_fmt and is the default in pandas

    df = str_ints_df
    df_pd = df.to_pandas()

    for descending in [True, False]:
        assert_frame_equal(
            df.sort(["strs", "vals"], nulls_last=True, descending=descending),
            pl.from_pandas(
                df_pd.sort_values(["strs", "vals"], ascending=not descending)
            ),
        )


def test_sort_by_logical() -> None:
    test = pl.DataFrame(
        {
            "start": [date(2020, 5, 6), date(2020, 5, 13), date(2020, 5, 10)],
            "end": [date(2020, 12, 31), date(2020, 12, 31), date(2021, 1, 1)],
            "num": [0, 1, 2],
        }
    )
    assert test.select([pl.col("num").sort_by(["start", "end"]).alias("n1")])[
        "n1"
    ].to_list() == [0, 2, 1]
    df = pl.DataFrame(
        {
            "dt1": [date(2022, 2, 1), date(2022, 3, 1), date(2022, 4, 1)],
            "dt2": [date(2022, 2, 2), date(2022, 3, 2), date(2022, 4, 2)],
            "name": ["a", "b", "a"],
            "num": [3, 4, 1],
        }
    )
    assert df.group_by("name").agg([pl.col("num").sort_by(["dt1", "dt2"])]).sort(
        "name"
    ).to_dict(as_series=False) == {"name": ["a", "b"], "num": [[3, 1], [4]]}


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("a", descending=False),
        lambda x: x.sort("a", descending=True),
    ],
)
def test_limit_larger_than_sort(
    sort_function: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    df = pl.LazyFrame({"a": [1]})
    df = sort_function(df)
    assert df.sort("a").limit(30).collect().to_dict(as_series=False) == {"a": [1]}


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("st", descending=False),
        lambda x: x.sort("st", descending=True),
    ],
)
def test_sort_by_struct(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    df = pl.Series([{"a": 300}, {"a": 20}, {"a": 55}]).to_frame("st").with_row_index()
    df = sort_function(df)
    assert df.sort("st").to_dict(as_series=False) == {
        "index": [1, 2, 0],
        "st": [{"a": 20}, {"a": 55}, {"a": 300}],
    }


def test_sort_descending() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    result = df.sort(["a", "b"], descending=True)
    expected = pl.DataFrame({"a": [3, 2, 1], "b": [6, 5, 4]})
    assert_frame_equal(result, expected)
    result = df.sort(["a", "b"], descending=[True, True])
    assert_frame_equal(result, expected)
    with pytest.raises(
        ValueError,
        match=r"the length of `descending` \(1\) does not match the length of `by` \(2\)",
    ):
        df.sort(["a", "b"], descending=[True])


def test_sort_by_descending() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    result = df.select(pl.col("a").sort_by(["a", "b"], descending=True))
    expected = pl.DataFrame({"a": [3, 2, 1]})
    assert_frame_equal(result, expected)
    result = df.select(pl.col("a").sort_by(["a", "b"], descending=[True, True]))
    assert_frame_equal(result, expected)
    with pytest.raises(
        ValueError,
        match=r"the length of `descending` \(1\) does not match the length of `by` \(2\)",
    ):
        df.select(pl.col("a").sort_by(["a", "b"], descending=[True]))


def test_arg_sort_by_descending() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    result = df.select(pl.arg_sort_by(["a", "b"], descending=True))
    expected = pl.DataFrame({"a": [2, 1, 0]}).select(
        pl.col("a").cast(pl.get_index_type())
    )
    assert_frame_equal(result, expected)
    result = df.select(pl.arg_sort_by(["a", "b"], descending=[True, True]))
    assert_frame_equal(result, expected)
    with pytest.raises(
        ValueError,
        match=r"the length of `descending` \(1\) does not match the length of `exprs` \(2\)",
    ):
        df.select(pl.arg_sort_by(["a", "b"], descending=[True]))


def test_arg_sort_struct() -> None:
    df = pl.DataFrame(
        {
            "a": [100, 300, 100, 200, 200, 100, 300, 200, 400, 400],
            "b": [5, 5, 6, 7, 8, 1, 1, 2, 2, 3],
        }
    )
    expected = [5, 0, 2, 7, 3, 4, 6, 1, 8, 9]
    assert df.select(pl.struct("a", "b").arg_sort()).to_series().to_list() == expected


def test_sort_top_k_fast_path() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, None],
            "b": [6.0, 5.0, 4.0],
            "c": ["a", "c", "b"],
        }
    )
    # this triggers fast path as head is equal to n-rows
    assert df.lazy().sort("b").head(3).collect().to_dict(as_series=False) == {
        "a": [None, 2, 1],
        "b": [4.0, 5.0, 6.0],
        "c": ["b", "c", "a"],
    }


def test_sort_by_11653() -> None:
    df = pl.DataFrame(
        {
            "id": [0, 0, 0, 0, 0, 1],
            "weights": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "other": [0.8, 0.4, 0.5, 0.6, 0.7, 0.8],
        }
    )

    assert df.group_by("id").agg(
        (pl.col("weights") / pl.col("weights").sum())
        .sort_by("other")
        .sum()
        .alias("sort_by"),
    ).sort("id").to_dict(as_series=False) == {"id": [0, 1], "sort_by": [1.0, 1.0]}


def test_sort_by_nulls_last_agg_map_batches() -> None:
    df = pl.DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b"],
            "val": [10, 20, 30, 40, 50, 60],
            "order": [None, 2.0, 1.0, 3.0, None, 1.0],
        }
    )

    result = df.group_by("g", maintain_order=True).agg(
        pl.col("val")
        .map_batches(lambda s: s, return_dtype=pl.Int64)
        .sort_by("order", nulls_last=True)
    )
    assert result["val"].to_list() == [[30, 20, 10], [60, 40, 50]]

    result = df.group_by("g", maintain_order=True).agg(
        pl.col("val")
        .map_batches(lambda s: s, return_dtype=pl.Int64)
        .sort_by("order", nulls_last=False)
    )
    assert result["val"].to_list() == [[10, 30, 20], [50, 60, 40]]


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("bool", descending=False, nulls_last=True),
        lambda x: x.sort("bool", descending=True, nulls_last=True),
        lambda x: x.sort("bool", descending=False, nulls_last=False),
        lambda x: x.sort("bool", descending=True, nulls_last=False),
    ],
)
def test_sort_with_null_12139(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
) -> None:
    df = pl.DataFrame(
        {
            "bool": [True, False, None, True, False],
            "float": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    df = sort_function(df)
    assert df.sort(
        "bool", descending=False, nulls_last=False, maintain_order=True
    ).to_dict(as_series=False) == {
        "bool": [None, False, False, True, True],
        "float": [3.0, 2.0, 5.0, 1.0, 4.0],
    }

    assert df.sort(
        "bool", descending=False, nulls_last=True, maintain_order=True
    ).to_dict(as_series=False) == {
        "bool": [False, False, True, True, None],
        "float": [2.0, 5.0, 1.0, 4.0, 3.0],
    }

    assert df.sort(
        "bool", descending=True, nulls_last=True, maintain_order=True
    ).to_dict(as_series=False) == {
        "bool": [True, True, False, False, None],
        "float": [1.0, 4.0, 2.0, 5.0, 3.0],
    }

    assert df.sort(
        "bool", descending=True, nulls_last=False, maintain_order=True
    ).to_dict(as_series=False) == {
        "bool": [None, True, True, False, False],
        "float": [3.0, 1.0, 4.0, 2.0, 5.0],
    }


def test_sort_with_null_12272() -> None:
    df = pl.DataFrame(
        {
            "a": [1.0, 1.0, 1.0],
            "b": [2.0, -1.0, None],
        }
    )
    out = df.select((pl.col("a") * pl.col("b")).alias("product"))

    assert out.sort("product").to_dict(as_series=False) == {
        "product": [None, -1.0, 2.0]
    }


@pytest.mark.parametrize(
    ("input", "expected"),
    [
        ([1, None, 3], [1, 3, None]),
        (
            [date(2024, 1, 1), None, date(2024, 1, 3)],
            [date(2024, 1, 1), date(2024, 1, 3), None],
        ),
        (["a", None, "c"], ["a", "c", None]),
    ],
)
def test_sort_series_nulls_last(input: list[Any], expected: list[Any]) -> None:
    assert pl.Series(input).sort(nulls_last=True).to_list() == expected


@pytest.mark.parametrize(
    ("sort_function"),
    [
        lambda x: x,
        lambda x: x.sort("x", descending=False, nulls_last=True),
        lambda x: x.sort("x", descending=True, nulls_last=True),
        lambda x: x.sort("x", descending=False, nulls_last=False),
        lambda x: x.sort("x", descending=True, nulls_last=False),
    ],
)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("nulls_last", [True, False])
def test_sort_descending_nulls_last(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame],
    descending: bool,
    nulls_last: bool,
) -> None:
    df = pl.DataFrame({"x": [1, 3, None, 2, None], "y": [1, 3, 0, 2, 0]})
    df = sort_function(df)
    null_sentinel = 100 if descending ^ nulls_last else -100
    ref_x = [1, 3, None, 2, None]
    ref_x.sort(key=lambda k: null_sentinel if k is None else k, reverse=descending)
    ref_y = [1, 3, 0, 2, 0]
    ref_y.sort(key=lambda k: null_sentinel if k == 0 else k, reverse=descending)

    assert_frame_equal(
        df.sort("x", descending=descending, nulls_last=nulls_last),
        pl.DataFrame({"x": ref_x, "y": ref_y}),
    )

    assert_frame_equal(
        df.sort(["x", "y"], descending=descending, nulls_last=nulls_last),
        pl.DataFrame({"x": ref_x, "y": ref_y}),
    )


@pytest.mark.release
def test_sort_nan_1942() -> None:
    # https://github.com/pola-rs/polars/issues/1942
    import time

    start = time.time()
    pl.repeat(float("nan"), 2**13, eager=True).sort()
    end = time.time()

    assert (end - start) < 1.0


@pytest.mark.parametrize(
    ("sort_function", "expected"),
    [
        (lambda x: x, [1, 3, 0, 2]),
        (lambda x: x.sort("values", descending=False), [0, 1, 2, 3]),
        (lambda x: x.sort("values", descending=True), [2, 3, 0, 1]),
    ],
)
def test_sort_chunked_no_nulls(
    sort_function: Callable[[pl.DataFrame], pl.DataFrame], expected: list[int]
) -> None:
    df = pl.DataFrame({"values": [3.0, 2.0]})
    df = pl.concat([df, df], rechunk=False)
    df = sort_function(df)

    assert df.with_columns(pl.col("values").arg_sort())["values"].to_list() == expected


def test_sort_string_nulls() -> None:
    str_series = pl.Series(
        "b", ["a", None, "c", None, "x", "z", "y", None], dtype=pl.String
    )
    assert str_series.sort(descending=False, nulls_last=False).to_list() == [
        None,
        None,
        None,
        "a",
        "c",
        "x",
        "y",
        "z",
    ]
    assert str_series.sort(descending=True, nulls_last=False).to_list() == [
        None,
        None,
        None,
        "z",
        "y",
        "x",
        "c",
        "a",
    ]
    assert str_series.sort(descending=True, nulls_last=True).to_list() == [
        "z",
        "y",
        "x",
        "c",
        "a",
        None,
        None,
        None,
    ]
    assert str_series.sort(descending=False, nulls_last=True).to_list() == [
        "a",
        "c",
        "x",
        "y",
        "z",
        None,
        None,
        None,
    ]


def test_sort_by_unequal_lengths_7207() -> None:
    df = pl.DataFrame({"a": [0, 1, 1, 0]})
    result = df.select(pl.arg_sort_by(["a", 1]))

    expected = pl.DataFrame({"a": [0, 3, 1, 2]})
    assert_frame_equal(result, expected, check_dtypes=False)


def test_sort_literals() -> None:
    df = pl.DataFrame({"foo": [1, 2, 3]})
    s = pl.Series([3, 2, 1])
    assert df.sort([s])["foo"].to_list() == [3, 2, 1]

    with pytest.raises(pl.exceptions.ShapeError):
        df.sort(pl.Series(values=[1, 2]))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sort_by_untyped_literal_keys(engine: EngineType) -> None:
    lf = pl.LazyFrame({"k": [1, 2, 3], "v": [1.0, None, 3.0]})
    result = lf.sort(
        pl.when(pl.col("v").is_null()).then(1).otherwise(0),
        pl.col("k"),
        descending=[False, True],
    ).collect(engine=engine)
    assert result["k"].to_list() == [3, 1, 2]


def test_sorted_slice_after_function_20712() -> None:
    assert_frame_equal(
        pl.LazyFrame({"a": 10 * ["A"]})
        .with_columns(b=pl.col("a").str.extract("(.*)"))
        .sort("b")
        .head(2)
        .collect(),
        pl.DataFrame({"a": ["A", "A"], "b": ["A", "A"]}),
    )


@pytest.mark.slow
def test_sort_into_function_into_dynamic_groupby_20715() -> None:
    assert (
        pl.select(
            time=pl.datetime_range(
                pl.lit("2025-01-13 00:01:00.000000").str.to_datetime(
                    "%Y-%m-%d %H:%M:%S%.f"
                ),
                pl.lit("2025-01-17 00:00:00.000000").str.to_datetime(
                    "%Y-%m-%d %H:%M:%S%.f"
                ),
                interval="64m",
            )
            .cast(pl.String)
            .reverse(),
            val=pl.Series(range(90)),
            cat=pl.Series(list(range(2)) * 45),
        )
        .lazy()
        .with_columns(
            pl.col("time")
            .str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False)
            .alias("time2")
        )
        .sort("time2")
        .group_by_dynamic("time2", every="1m", group_by=["cat"])
        .agg(pl.sum("val"))
        .sort("time2")
        .collect()
        .shape
    ) == (90, 3)


def test_sort_multicolumn_null() -> None:
    df = pl.DataFrame({"a": [1], "b": [None]})
    assert df.sort(["a", "b"]).shape == (1, 2)


def test_sort_nested_multi_column() -> None:
    assert pl.DataFrame({"a": [0, 0], "b": [[2], [1]]}).sort(["a", "b"]).to_dict(
        as_series=False
    ) == {"a": [0, 0], "b": [[1], [2]]}


def test_sort_bool_nulls_last() -> None:
    assert_series_equal(pl.Series([False]).sort(nulls_last=True), pl.Series([False]))
    assert_series_equal(
        pl.Series([None, True, False]).sort(nulls_last=True),
        pl.Series([False, True, None]),
    )
    assert_series_equal(
        pl.Series([None, True, False]).sort(nulls_last=False),
        pl.Series([None, False, True]),
    )
    assert_series_equal(
        pl.Series([None, True, False]).sort(nulls_last=True, descending=True),
        pl.Series([True, False, None]),
    )
    assert_series_equal(
        pl.Series([None, True, False]).sort(nulls_last=False, descending=True),
        pl.Series([None, True, False]),
    )


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Enum(["a", "b"]),
        pl.Categorical(),
    ],
)
def test_sort_cat_nulls_last(dtype: PolarsDataType) -> None:
    assert_series_equal(
        pl.Series(["a"], dtype=dtype).sort(nulls_last=True),
        pl.Series(["a"], dtype=dtype),
    )
    assert_series_equal(
        pl.Series([None, "b", "a"], dtype=dtype).sort(nulls_last=True),
        pl.Series(["a", "b", None], dtype=dtype),
    )
    assert_series_equal(
        pl.Series([None, "b", "a"], dtype=dtype).sort(nulls_last=False),
        pl.Series([None, "a", "b"], dtype=dtype),
    )
    assert_series_equal(
        pl.Series([None, "b", "a"], dtype=dtype).sort(nulls_last=True, descending=True),
        pl.Series(["b", "a", None], dtype=dtype),
    )
    assert_series_equal(
        pl.Series([None, "b", "a"], dtype=dtype).sort(
            nulls_last=False, descending=True
        ),
        pl.Series([None, "b", "a"], dtype=dtype),
    )


@pytest.mark.parametrize(
    ("expr", "result"),
    [
        # NotAggregated, NotAggregated
        (
            pl.col("val").sort_by(pl.col("by")).alias("sorted"),
            [[2, 1], [2, 3], [3]],
        ),
        # AggregatedList, NotAggregated
        (
            pl.arange(pl.len()).sort_by(pl.col("by")).alias("sorted"),
            [[1, 0], [0, 1], [0]],
        ),
        # NotAggregated, AggregatedList
        (
            pl.col("val").sort_by(pl.arange(pl.len())).alias("sorted"),
            [[1, 2], [2, 3], [3]],
        ),
        # AggregatedList, AggregatedList
        (
            pl.arange(pl.len()).sort_by(pl.arange(pl.len())).alias("sorted"),
            [[0, 1], [0, 1], [0]],
        ),
        # AggregatedScalar, AggregatedScalar
        (
            pl.col("val").first().sort_by(pl.col("by").first()).alias("sorted"),
            [1, 2, 3],
        ),
        # LiteralScalar, LiteralScalar
        (
            pl.lit(7).cast(pl.Int64).sort_by(pl.lit(3)).alias("sorted"),
            [7, 7, 7],
        ),
    ],
)
def test_sort_by_dynamic_24057(expr: pl.Expr, result: list[list[int]]) -> None:
    df = pl.DataFrame(
        {
            "time": [0, 6, 12],
            "val": [1, 2, 3],
            "by": [8, 6, 7],
        }
    )
    q = (
        df.lazy()
        .group_by_dynamic(
            index_column="time",
            every="5i",
            period="10i",
        )
        .agg(expr)
    )
    out = q.collect()
    expected = pl.DataFrame({"time": [0, 5, 10], "sorted": result})
    assert_frame_equal(out, expected)


def test_sort_by_scalar_key_29583_29760() -> None:
    df = pl.DataFrame({"k": [0, 0, 0, 1, 1, 1], "a": [12, 10, 11, 22, 20, 21]})
    a = pl.col("a")
    by_scalar = (pl.lit(1), a.max())

    for key in by_scalar:
        out = df.select(a.sort_by(key))["a"].to_list()
        assert sorted(out) == sorted(df["a"])
        out = df.select(a.sort_by(key, "a", descending=[False, True]))["a"].to_list()
        assert out == [22, 21, 20, 12, 11, 10]

        grouped = df.group_by("k", maintain_order=True)
        out = grouped.agg(a.head(1).sort_by(key))["a"].to_list()
        assert out == [[12], [22]]
        out = grouped.agg(a.sort_by(key, "a", descending=[False, True]))["a"].to_list()
        assert out == [[12, 11, 10], [22, 21, 20]]

        out = df.select(a.sort_by(key, "a").over("k"))["a"].to_list()
        assert out == [10, 11, 12, 20, 21, 22]

    # A unit-length group of a non-scalar key is not broadcast.
    with pytest.raises(pl.exceptions.ShapeError):
        df.group_by("k").agg(a.sort_by(a.head(1)))

    # Sorting a scalar input keeps it scalar.
    q = df.lazy().group_by("k", maintain_order=True).agg(a.max().sort_by(a.max(), 1))
    expected = pl.DataFrame({"k": [0, 1], "a": [12, 22]})
    assert_frame_equal(q.collect(optimizations=pl.QueryOptFlags.none()), expected)
    q = df.lazy().group_by("a").agg(pl.col("k").max().sort_by("k"))
    assert q.collect().schema == q.collect_schema()

    # A scalar key is still evaluated.
    lf = pl.LazyFrame({"a": [3, 1], "s": ["x", "y"]})
    q = lf.select(a.sort_by(pl.col("s").first().cast(pl.Int64)))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion"):
        q.collect(optimizations=pl.QueryOptFlags.none())
    with pytest.raises(pl.exceptions.InvalidOperationError, match="arithmetic"):
        lf.select(a.sort_by(pl.col("s").first() + 1)).collect()


def test_sort_by_reordered_input_29630() -> None:
    df = pl.DataFrame({"k": [0, 0, 1, 1], "a": [10, 11, 20, 21], "b": [2, 1, 4, 3]})

    out = df.group_by("k", maintain_order=True).agg(pl.col("a").reverse().sort_by("b"))
    assert out["a"].to_list() == [[10, 11], [20, 21]]
    expected = out
    q = (
        df.lazy()
        .group_by("k", maintain_order=True)
        .agg(pl.col("a").reverse().sort_by("b"))
    )
    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(q.collect(engine="streaming"), expected)


def test_sort_by_reordered_key_29630() -> None:
    df = pl.DataFrame({"k": [0, 0, 1, 1], "a": [10, 11, 20, 21], "b": [2, 1, 4, 3]})
    out = df.group_by("k", maintain_order=True).agg(
        pl.col("a").sort_by(pl.col("b").reverse())
    )
    assert out["a"].to_list() == [[10, 11], [20, 21]]


def test_sort_by_reordered_later_key_29630() -> None:
    df = pl.DataFrame({"k": [0, 0, 1, 1], "a": [10, 11, 20, 21], "b": [2, 1, 4, 3]})
    out = (
        df.with_columns(key1=1)
        .group_by("k", maintain_order=True)
        .agg(pl.col("a").sort_by(["key1", pl.col("b").reverse()]))
    )
    assert out["a"].to_list() == [[10, 11], [20, 21]]


def test_sort_by_over_reordered_input_29630() -> None:
    df = pl.DataFrame({"k": [0, 0, 1, 1], "a": [10, 11, 20, 21], "b": [2, 1, 4, 3]})
    out = df.select(pl.col("a").reverse().sort_by("b").over("k"))
    assert out["a"].to_list() == [10, 11, 20, 21]


def test_sort_by_pending_group_update_29630() -> None:
    df = pl.DataFrame({"k": [0, 1, 0, 1], "b": [2, 4, 1, 3]})
    out = df.group_by("k", maintain_order=True).agg(
        pl.arange(pl.len()).sort_by("b").alias("out")
    )
    assert out["out"].to_list() == [[1, 0], [1, 0]]


def test_sort_by_multi_key_options_29630() -> None:
    df = pl.DataFrame(
        {
            "k": [0, 0, 0, 1, 1, 1],
            "a": [10, 11, 12, 20, 21, 22],
            "b": [1, 1, None, 2, 2, None],
            "c": [2, 1, 3, 1, 2, 3],
        }
    )
    out = df.group_by("k", maintain_order=True).agg(
        pl.col("a").sort_by(
            ["b", pl.col("c").reverse()],
            descending=[True, False],
            nulls_last=[True, False],
        )
    )
    assert out["a"].to_list() == [[11, 10, 12], [21, 20, 22]]


def test_sort_by_empty_group_29630() -> None:
    df = pl.DataFrame(
        {
            "k": [0, 0, 1, 1],
            "a": [10, 11, 20, 21],
            "b": [2, 1, None, None],
        }
    )
    out = df.group_by("k", maintain_order=True).agg(
        pl.col("a")
        .filter(pl.col("b").is_not_null())
        .reverse()
        .sort_by(pl.col("b").filter(pl.col("b").is_not_null()))
    )
    assert out["a"].to_list() == [[10, 11], []]


def test_sort_by_sliced_groups_29630() -> None:
    df = pl.DataFrame(
        {
            "k": [0, 1, 0, 1, 0, 1],
            "a": [10, 20, 11, 21, 12, 22],
            "b": [3, 6, 1, 4, 2, 5],
        }
    )
    out = df.group_by("k", maintain_order=True).agg(
        pl.col("a").slice(1, 2).reverse().sort_by(pl.col("b").slice(1, 2))
    )
    assert out["a"].to_list() == [[12, 11], [22, 21]]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (pl.col("v").reverse(), [[10], [30]]),
        (pl.col("v").sort(), [[20], [30]]),
        (pl.col("v").cum_sum(), [[30], [30]]),
    ],
)
def test_sort_by_head_after_group_op_30551(
    expr: pl.Expr, expected: list[list[int]]
) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2], "o": [2, 1, 3], "v": [10, 20, 30]})
    out = lf.group_by("g", maintain_order=True).agg(expr.sort_by("o").head(1))
    assert_frame_equal(out.collect(), pl.DataFrame({"g": [1, 2], "v": expected}))


def test_sort_by_empty_list_eval_25433() -> None:
    some_list = [2, 1, 3]
    df = pl.DataFrame({"a": [some_list, []]})
    out = df.select(pl.col.a.list.eval(pl.element().sort_by(pl.element())))
    expected = pl.DataFrame({"a": [sorted(some_list), []]})
    assert_frame_equal(out, expected)


def test_sort_by_empty_list_eval_multiple_by_25433() -> None:
    some_list = [2, 1, 3]
    df = pl.DataFrame({"a": [some_list, []]})
    out = df.select(
        pl.col.a.list.eval(pl.element().sort_by(pl.element(), pl.element() * 2))
    )
    expected = pl.DataFrame({"a": [sorted(some_list), []]})
    assert_frame_equal(out, expected)


def test_sort_by_empty_group_multiple_by_25433() -> None:
    df = pl.DataFrame(
        {
            "k": [0, 0, 1, 1],
            "a": [11, 10, 20, 21],
            "b": [1, 1, None, None],
        }
    )
    out = df.group_by("k", maintain_order=True).agg(
        pl.col("a")
        .filter(pl.col("b").is_not_null())
        .sort_by(
            pl.col("b").filter(pl.col("b").is_not_null()),
            pl.col("a").filter(pl.col("b").is_not_null()),
        )
    )
    assert out["a"].to_list() == [[10, 11], []]


def test_sort_already_sorted_no_rechunk_25733() -> None:
    df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
    df2 = pl.DataFrame({"a": [3, 4], "b": [5, 6]})
    df = pl.concat([df1, df2], rechunk=False).with_columns(pl.col("a").set_sorted())
    assert df.n_chunks() == 2

    result = df.sort("a")
    assert result.n_chunks() == 2  # No rechunk happened


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_sort_maintain_order_all_nulls_27514(
    descending: bool, nulls_last: bool
) -> None:
    df = pl.DataFrame(
        {"a": [None, None, None, None]}, schema={"a": pl.Int32}
    ).with_row_index()
    result = (
        df.lazy()
        .sort("a", descending=descending, nulls_last=nulls_last, maintain_order=True)
        .collect()
    )
    assert_frame_equal(result, df)


def test_sort_by_multiple_length_mismatch_27759() -> None:
    df = pl.DataFrame(
        {
            "a": [0, 0],
            "b": ["foo", "blah"],
            "c": [False, True],
            "d": [0, 0],
            "e": [0, 0],
        }
    )
    with pytest.raises(pl.exceptions.ShapeError):
        df.group_by("a").agg(pl.col("b").filter("c").sort_by(["d", "e"]))


def test_sort_reverse_head_returns_top_values_not_nulls_27917() -> None:
    df = pl.DataFrame({"x": [10, None, 30, 20, None, 40]})

    assert df.select(pl.col("x").sort().reverse().head(3))["x"].to_list() == [
        40,
        30,
        20,
    ]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_sort_reverse_preserves_null_placement_27917(
    descending: bool, nulls_last: bool
) -> None:
    df = pl.DataFrame({"x": [10, None, 30, 20, None, 40]})
    expr = pl.col("x").sort(descending=descending, nulls_last=nulls_last).reverse()

    assert_frame_equal(
        df.lazy().select(expr).collect(),
        df.lazy().select(expr).collect(optimizations=pl.QueryOptFlags.none()),
    )


@pytest.mark.parametrize(
    "descending", [[False, False], [True, False], [False, True], [True, True]]
)
@pytest.mark.parametrize(
    "nulls_last", [[False, False], [True, False], [False, True], [True, True]]
)
def test_sort_by_reverse_preserves_null_placement_27917(
    descending: list[bool], nulls_last: list[bool]
) -> None:
    df = pl.DataFrame(
        {
            "v": [10, 20, 30, 40, 50],
            "a": [1, 1, 2, 2, 1],
            "b": [None, 2, None, 3, 1],
        }
    )
    expr = (
        pl.col("v")
        .sort_by(["a", "b"], descending=descending, nulls_last=nulls_last)
        .reverse()
    )

    assert_frame_equal(
        df.lazy().select(expr).collect(),
        df.lazy().select(expr).collect(optimizations=pl.QueryOptFlags.none()),
    )


@pytest.mark.parametrize("descending", [False, True])
def test_sort_by_reverse_preserves_tie_order_with_maintain_order_28386(
    descending: bool,
) -> None:
    df = pl.DataFrame({"k": [1, 1, 1], "v": [10, 20, 30]})
    expr = (
        pl.col("v").sort_by("k", descending=descending, maintain_order=True).reverse()
    )

    assert_frame_equal(
        df.lazy().select(expr).collect(),
        df.lazy().select(expr).collect(optimizations=pl.QueryOptFlags.none()),
    )


def test_sort_scalar_broadcast_in_memory_28387() -> None:
    lf = (
        pl.DataFrame({"a": [1, 2, 3]})
        .lazy()
        .select(pl.col("a"), pl.lit(9).cast(pl.Int64).sort().alias("s"))
    )
    expected = pl.DataFrame({"a": [1, 2, 3], "s": [9, 9, 9]})
    assert_frame_equal(lf.collect(), expected)


@pytest.mark.parametrize(
    "key",
    [
        pl.Series([[i % 2] for i in range(100)], dtype=pl.List(pl.Int64)),
        pl.Series([[i % 2, 0] for i in range(100)], dtype=pl.Array(pl.Int64, 2)),
        pl.Series([{"a": i % 2} for i in range(100)], dtype=pl.Struct({"a": pl.Int64})),
    ],
)
def test_sort_maintain_order_nested_keys_28586(key: pl.Series) -> None:
    df = pl.DataFrame({"k": key, "r": range(key.len())})
    assert_frame_equal(df.sort("k", maintain_order=True), df.sort(["k", "r"]))


@pytest.mark.parametrize(
    "key",
    [
        pl.Series("k", [[2], [1], [1]], dtype=pl.List(pl.Int64)),
        pl.Series("k", [[2, 0], [1, 0], [1, 0]], dtype=pl.Array(pl.Int64, 2)),
        pl.Series("k", [{"a": 2}, {"a": 1}, {"a": 1}]),
    ],
)
def test_sort_by_multiple_nested_keys(key: pl.Series) -> None:
    # Nested keys have no row-by-row ordering, so `sort_by` has to take the row-encoded
    # path that `DataFrame.sort` takes, rather than erroring or panicking.
    df = pl.DataFrame({"k": key, "x": [1, 2, 3], "y": [3, 4, 2]})

    assert df.sort("k", "y")["x"].to_list() == [3, 2, 1]
    assert df.select(pl.col("x").sort_by("k", "y"))["x"].to_list() == [3, 2, 1]
    assert df.select(pl.col("x").sort_by("y", "k"))["x"].to_list() == [3, 1, 2]
    assert df.select(pl.col("x").sort_by("k", "y", descending=[True, False]))[
        "x"
    ].to_list() == [1, 3, 2]

    grouped = df.with_columns(g=1).group_by("g").agg(pl.col("x").sort_by("k", "y"))
    assert grouped["x"].to_list() == [[3, 2, 1]]


NESTED_CATS = pl.Categories("test_sort_by_nested_categorical_keys")


@pytest.mark.parametrize(
    "key",
    [
        pl.Series(
            "k", [["b"], ["a"], ["a"]], dtype=pl.List(pl.Categorical(NESTED_CATS))
        ),
        pl.Series(
            "k",
            [["b", "z"], ["a", "z"], ["a", "z"]],
            dtype=pl.Array(pl.Categorical(NESTED_CATS), 2),
        ),
        pl.Series(
            "k",
            [{"a": "b"}, {"a": "a"}, {"a": "a"}],
            dtype=pl.Struct({"a": pl.Categorical(NESTED_CATS)}),
        ),
    ],
)
def test_sort_by_nested_categorical_keys(key: pl.Series) -> None:
    # Ensure that categories are sorted by their values, not by their codes.
    df = pl.DataFrame({"k": key, "x": [1, 2, 3], "y": [3, 4, 2]})

    assert df.sort("k", "y")["x"].to_list() == [3, 2, 1]
    assert df.select(pl.col("x").sort_by("k", "y"))["x"].to_list() == [3, 2, 1]
    assert df.select(pl.col("x").sort_by("k", "y", descending=[True, False]))[
        "x"
    ].to_list() == [1, 3, 2]

    grouped = df.with_columns(g=1).group_by("g").agg(pl.col("x").sort_by("k", "y"))
    assert grouped["x"].to_list() == [[3, 2, 1]]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sort_multiple_keys_maintain_order_reversed_input(engine: EngineType) -> None:
    lf = pl.LazyFrame({"a": [3, 2, 1, 1], "b": [6, 5, 4, 4]})
    assert_frame_equal(
        lf.sort("a", "b", maintain_order=True).collect(engine=engine),
        pl.DataFrame({"a": [1, 1, 2, 3], "b": [4, 4, 5, 6]}),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_sort_by_first_last_to_min_max_by(
    engine: EngineType, descending: bool, nulls_last: bool
) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3],
            "x": [1, 2, 3, 4, 5, 6],
            "a": [2, None, 2, 1, 1, None],
            "b": ["q", "p", "o", "s", "r", "t"],
        }
    )
    e = pl.col("x").sort_by("a", "b", descending=descending, nulls_last=nulls_last)
    expected = (
        df.group_by("g")
        .agg(e)
        .select("g", first=pl.col("x").list.first(), last=pl.col("x").list.last())
    )

    q = df.lazy().group_by("g").agg(first=e.first(), last=e.last())
    plan = q.explain()
    assert "min_by" in plan
    assert "max_by" in plan
    assert "sort_by" not in plan
    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "in-memory-map" not in dot
    assert_frame_equal(q.collect(engine=engine), expected, check_row_order=False)

    q = df.lazy().select(first=e.first(), last=e.last())
    sorted_x = df.select(e)["x"]
    assert_frame_equal(
        q.collect(engine=engine),
        pl.DataFrame({"first": sorted_x[0], "last": sorted_x[-1]}),
    )

    q = df.lazy().select(first=e.first().over("g"), last=e.last().over("g"))
    assert_frame_equal(
        q.collect(engine=engine),
        df.select("g").join(expected, on="g", maintain_order="left").drop("g"),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sort_by_first_maintain_order(engine: EngineType) -> None:
    df = pl.DataFrame(
        {"g": [1, 1, 1, 2, 2], "x": [1, 2, 3, 4, 5], "a": [1, 0, 0, None, None]}
    )
    for by in [["a"], ["a", "g"]]:
        e = pl.col("x").sort_by(by, maintain_order=True)
        q = df.lazy().group_by("g").agg(first=e.first(), last=e.last())
        assert "min_by" not in q.explain()
        assert_frame_equal(
            q.collect(engine=engine),
            pl.DataFrame({"g": [1, 2], "first": [2, 4], "last": [1, 5]}),
            check_row_order=False,
        )
        assert df.lazy().select(e.first()).collect(engine=engine).item() == 4


def test_sort_by_first_last_head_with_cse() -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "a": [2, None, 1], "b": [1.0, 2.0, 3.0]})
    e = pl.col("x").sort_by("a", "b")

    q = df.lazy().select(first=e.first(), last=e.last())
    assert "sort_by" not in q.explain(engine="in-memory")
    assert q.collect(engine="in-memory").row(0) == (2, 1)

    q = df.lazy().select(h2=e.head(2).sum(), h3=e.head(3).sum())
    plan = q.explain(engine="in-memory")
    assert "limit: Some(2)" in plan
    assert "limit: Some(3)" in plan
    assert "limit: None" not in plan
    assert q.collect(engine="in-memory").row(0) == (5, 6)

    # Other uses still need the full sort, so it is shared.
    q = df.lazy().select(c=e.cum_sum().last(), m=e.cum_max().last(), f=e.first())
    assert "__POLARS_CSER" in q.explain(engine="in-memory")
    assert q.collect(engine="in-memory").row(0) == (6, 3, 2)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sort_limit_shared_by_cse(engine: EngineType) -> None:
    lf = pl.LazyFrame({"x": [3, 1, 2, 5, 4]})
    h = pl.col("x").sort().head(3)
    expected = pl.DataFrame({"x": [3, 1, 2, 5, 4], "s": [6] * 5, "m": [3] * 5})

    q = lf.select("x", s=h.sum(), m=h.max())
    plan = q.explain(engine="in-memory")
    assert "sort(asc, limit=3)" in plan
    assert "__POLARS_CSER" in plan
    assert_frame_equal(q.collect(engine=engine), expected)
    q = lf.with_columns(s=h.sum(), m=h.max())
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("dtype", [pl.Null, pl.Int64])
def test_sort_by_first_last_null_key(engine: EngineType, dtype: PolarsDataType) -> None:
    lf = pl.LazyFrame(
        {"g": [1, 1], "x": [7, 7], "k": pl.Series([None, None], dtype=dtype)}
    )
    e = pl.col("x").sort_by("k")
    q = lf.select(first=e.first(), last=e.last())
    assert q.collect(engine=engine).row(0) == (7, 7)
    q = lf.group_by("g").agg(first=e.first(), last=e.last())
    assert q.collect(engine=engine).row(0) == (1, 7, 7)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sort_by_last_nan_under_null(engine: EngineType) -> None:
    # Row 0 is null, but the value stored under it is NaN.
    values = pa.array([float("nan"), 2.0, float("nan")]).buffers()[1]
    k = pa.Array.from_buffers(pa.float64(), 3, [pa.py_buffer(b"\x06"), values])
    lf = pl.LazyFrame({"x": [10, 20, 30], "k": pl.from_arrow(k)})
    q = lf.select(pl.col("x").sort_by("k").last())
    assert q.collect(engine=engine).item() == 30


def _key_frame(dtype: PolarsDataType) -> pl.DataFrame:
    # The codes -2, -3 and -4 are NaN, -inf and inf. Equal keys have the same `x`, so
    # it does not matter which row of equal keys is picked.
    is_float = dtype in (pl.Float32, pl.Float64)
    if dtype == pl.Boolean:
        g = [1, 1, 2, 2, 3, 4]
        codes: list[int | None] = [1, 0, None, 1, None, 0]
    else:
        g = [1, 1, 1, 2, 2, 2, 3, 4, 4]
        codes = [3, 1, 2, 2, None, 1, None, 5, 5]
    if is_float:
        g += [5, 5, 5, 6, 6, 7, 7, 8, 9, 10, 10, 10]
        codes += [1, -2, None, -2, -2, -2, None, -3, -4, None, -3, -4]

    def key(c: int) -> Any:
        if dtype == pl.Boolean:
            return bool(c)
        if is_float:
            return {-2: float("nan"), -3: float("-inf"), -4: float("inf")}.get(
                c, float(c)
            )
        if dtype == pl.Date:
            return date(2020, 1, c)
        if dtype == pl.Decimal(10, 2):
            return Decimal(c)
        if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
            return f"s{c}"
        return c

    keys = [None if c is None else key(c) for c in codes]
    x = [-1 if c is None else c for c in codes]
    return pl.DataFrame(
        {"g": g, "x": x, "k": pl.Series(keys, dtype=dtype, strict=False)}
    )


@pytest.mark.slow
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int64,
        pl.Float32,
        pl.Float64,
        pl.String,
        pl.Boolean,
        pl.Date,
        pl.Decimal(10, 2),
        pl.Categorical,
        pl.Enum(["s5", "s3", "s2", "s1"]),
    ],
)
def test_sort_first_last_to_total_min_max(
    engine: EngineType, dtype: PolarsDataType, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
    lf = _key_frame(dtype).lazy()
    exprs = []
    for descending in [False, True]:
        for nulls_last in [False, True]:
            opts = {"descending": descending, "nulls_last": nulls_last}
            sort_by = pl.col("x").sort_by("k", **opts)
            sort = pl.col("k").sort(**opts)
            # The filter leaves group 4 empty.
            sort_filtered = pl.col("k").filter(pl.col("g") != 4).sort(**opts)
            name = f"{descending}_{nulls_last}"
            exprs += [
                sort_by.first().alias(f"by_first_{name}"),
                sort_by.last().alias(f"by_last_{name}"),
                sort.first().alias(f"first_{name}"),
                sort.last().alias(f"last_{name}"),
                sort_filtered.first().alias(f"filtered_first_{name}"),
                sort_filtered.last().alias(f"filtered_last_{name}"),
            ]
    no_rewrite = pl.QueryOptFlags(simplify_expression=False)

    q = lf.group_by("g").agg(exprs)
    plan = q.explain()
    assert "min_by" in plan
    assert "max_by" in plan
    assert "sort" not in plan
    assert_frame_equal(
        q.collect(engine=engine),
        q.collect(engine=engine, optimizations=no_rewrite),
        check_row_order=False,
    )

    q = lf.select(exprs)
    assert "sort" not in q.explain()
    assert_frame_equal(
        q.collect(engine=engine), q.collect(engine=engine, optimizations=no_rewrite)
    )

    q = lf.select(e.over("g") for e in exprs)
    assert_frame_equal(
        q.collect(engine=engine), q.collect(engine=engine, optimizations=no_rewrite)
    )

    q = lf.with_row_index("t").rolling("t", period="3i").agg(exprs)
    assert_frame_equal(
        q.collect(engine=engine), q.collect(engine=engine, optimizations=no_rewrite)
    )


@pytest.mark.parametrize("by", [["a"], ["a", "b"]])
def test_sort_by_first_last_streaming_evictions(
    by: list[str], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "2")
    n = 100
    # `x` is a function of `a`, so it does not matter which row of equal keys is picked.
    a = [None if i % 7 == 0 else (i * 31) % 101 for i in range(n)]
    df = pl.DataFrame(
        {
            "g": [i % 5 for i in range(n)],
            "x": [-1 if v is None else v for v in a],
            "a": a,
            "b": [i % 3 for i in range(n)],
        }
    )
    exprs = [
        pl.col("x").min_by("a").alias("min_by"),
        pl.col("x").max_by("a").alias("max_by"),
    ]
    for nulls_last in [False, True]:
        e = pl.col("x").sort_by(by, nulls_last=nulls_last)
        exprs += [
            e.first().alias(f"first_{nulls_last}"),
            e.last().alias(f"last_{nulls_last}"),
        ]
    q = df.lazy().group_by("g").agg(exprs)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize("evict", [False, True])
def test_sort_by_first_last_shared_by_streaming(
    evict: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    if evict:
        plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
        plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
        plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "2")
    n = 100
    # The keys are unique per group, so every engine picks the same row. Long strings
    # are longer than the keys stored inline.
    df = pl.DataFrame(
        {
            "g": [i % 5 for i in range(n)],
            "k": [None if i % 9 == 0 else (i * 31) % 101 % 7 for i in range(n)],
            "o": list(range(n)),
            "s": [None if i % 4 == 0 else "x" * (i % 40) for i in range(n)],
            "st": [None if i % 6 == 0 else {"a": i, "b": str(i)} for i in range(n)],
            "l": [[i] * (i % 3) for i in range(n)],
        }
    )
    long_by = pl.format("{}{}", pl.lit("y" * 40), pl.col("o"))
    exprs = []
    bys: list[list[str | pl.Expr]] = [["k", "o"], [long_by]]
    for desc in [False, True]:
        for by in bys:
            e = pl.all().exclude("g").sort_by(by, descending=desc)
            sfx = f"_{desc}_{len(by)}"
            exprs += [
                e.first().name.suffix(f"_first{sfx}"),
                e.last().name.suffix(f"_last{sfx}"),
            ]
    exprs += [
        pl.col("o", "s", "st").min_by(long_by).name.suffix("_min_by"),
        pl.col("o", "s", "st").max_by(long_by).name.suffix("_max_by"),
        pl.col("st").first().alias("st_first"),
        pl.col("st").last().alias("st_last"),
    ]
    q = df.lazy().group_by("g").agg(exprs)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_struct_item_streaming() -> None:
    df = pl.DataFrame({"g": [1, 2, 2], "st": [{"a": 1}, None, {"a": 3}]})
    q = df.lazy().group_by("g").agg(pl.col("st").item(allow_empty=True))
    with pytest.raises(pl.exceptions.ComputeError):
        q.collect(engine="streaming")
    q = df.lazy().filter(pl.col("g") == 1).group_by("g").agg(pl.col("st").item())
    assert q.collect(engine="streaming").to_dict(as_series=False) == {
        "g": [1],
        "st": [{"a": 1}],
    }


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("maintain_order", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
@pytest.mark.parametrize(
    ("offset", "length"), [(0, 0), (0, 1), (0, 3), (2, 2), (0, 20)]
)
def test_sort_head_uses_limit(
    engine: EngineType,
    maintain_order: bool,
    nulls_last: bool,
    offset: int,
    length: int,
) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 1, 1, 2, 2, 2],
            "x": [1, 2, 3, 4, 5, 6, 7, 8],
            "a": [None, 2, None, 2, 1, None, None, 3],
            "b": [5, 1, 3, 2, 4, 0, 6, 7],
        }
    )
    exprs = [
        pl.col("a").sort(nulls_last=nulls_last),
        pl.col("x").sort_by(
            "a", "b", nulls_last=nulls_last, maintain_order=maintain_order
        ),
    ]
    if maintain_order:
        # Without a tie breaker, only a stable sort gives a known result.
        exprs.append(
            pl.col("x").sort_by("a", nulls_last=nulls_last, maintain_order=True)
        )

    for e in exprs:
        q = df.lazy().select(e.slice(offset, length))
        expected = df.select(e).slice(offset, length)
        assert_frame_equal(q.collect(engine=engine), expected)

        q = df.lazy().group_by("g").agg(e.slice(offset, length))
        expected = df.group_by("g").agg(e.implode().list.slice(offset, length))
        assert_frame_equal(q.collect(engine=engine), expected, check_row_order=False)

        if offset == 0 and length == 1:
            q = df.lazy().group_by("g").agg(e.first())
            expected = df.group_by("g").agg(e.implode().list.first())
            assert_frame_equal(
                q.collect(engine=engine), expected, check_row_order=False
            )


def test_sort_head_streaming_top_k() -> None:
    lf = pl.LazyFrame({"x": [3, 1, 2], "a": [1, 2, 3], "b": [3, 2, 1]})
    for q in [
        lf.select(pl.col("x").sort().head(2)),
        lf.select(pl.col("x").sort_by("a", "b").head(2)),
        lf.select(pl.col("x").sort_by("a", maintain_order=True).first()),
    ]:
        dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
        assert "top-k" in dot or "bottom-k" in dot


@pytest.mark.slow
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").sum(),
        pl.col("x").max(),
        pl.col("s").min(),
        pl.col("x").filter(pl.col("x") > 3).sum(),
        pl.len(),
        pl.lit(1),
    ],
)
def test_sort_scalar_in_group_30325(expr: pl.Expr, engine: EngineType) -> None:
    # Unsorted keys give index groups, which the sort used to gather from.
    lf = pl.LazyFrame(
        {"g": [2, 1, 2, 3, 1, 2], "x": [3, 1, None, None, 4, 6], "s": list("cabedf")}
    )

    def queries(e: pl.Expr) -> list[pl.LazyFrame]:
        return [
            lf.group_by("g", maintain_order=True).agg(e.alias("r")),
            lf.group_by("g", maintain_order=True).agg(
                pl.when(pl.col("x") > 2).then(e).alias("r")
            ),
            lf.select(e.over("g").alias("r")),
            lf.select(e.over("g", mapping_strategy="explode").alias("r")),
        ]

    for opts in (pl.QueryOptFlags(), pl.QueryOptFlags.none()):
        for sorted_expr in (expr.sort(), expr.sort(descending=True, nulls_last=True)):
            for q, expected in zip(queries(sorted_expr), queries(expr), strict=True):
                assert_frame_equal(
                    q.collect(engine=engine, optimizations=opts),
                    expected.collect(engine=engine, optimizations=opts),
                )


@pytest.mark.parametrize(
    "keys",
    [
        # Keys that only differ in length or after their first 16 bytes.
        ["", "\0", "\0\0", "a", "a\0", "x" * 20, "x" * 20 + "\0", "x" * 20 + "a"],
        # The same, but all keys start with the same bytes.
        ["x" * 20, "x" * 20 + "\0", "x" * 20 + "\0\0", "x" * 20 + "a"],
        ["a"],
    ],
)
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("maintain_order", [False, True])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sort_row_encoded_shared_prefix(
    keys: list[str], descending: bool, maintain_order: bool, engine: EngineType
) -> None:
    rows = [(k, i) for i in (2, 1, 2) for k in keys[::2] + keys[1::2]]
    df = pl.DataFrame(rows, schema=["k", "i"], orient="row").with_row_index()

    by = ["k", "i"]
    q = df.lazy().sort(by, descending=descending, maintain_order=maintain_order)
    if not maintain_order:
        q = q.select(by)

    # Python's sort is stable, also when reversed.
    expected = pl.DataFrame(
        sorted(df.rows(), key=lambda r: r[1:], reverse=descending),
        schema=df.schema,
        orient="row",
    )
    result = q.collect(engine=engine)
    assert_frame_equal(result, expected.select(result.columns))
