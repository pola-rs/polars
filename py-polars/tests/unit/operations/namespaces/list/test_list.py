from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    OutOfBoundsError,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.conftest import time_func

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType, PolarsDataType


def test_list_arr_get() -> None:
    a = pl.Series("a", [[1, 2, 3], [4, 5], [6, 7, 8, 9]])
    out = a.list.get(0, null_on_oob=False)
    expected = pl.Series("a", [1, 4, 6])
    assert_series_equal(out, expected)
    out = a.list[0]
    expected = pl.Series("a", [1, 4, 6])
    assert_series_equal(out, expected)
    out = a.list.first()
    assert_series_equal(out, expected)
    out = pl.select(pl.lit(a).list.first()).to_series()
    assert_series_equal(out, expected)

    out = a.list.get(-1, null_on_oob=False)
    expected = pl.Series("a", [3, 5, 9])
    assert_series_equal(out, expected)
    out = a.list.last()
    assert_series_equal(out, expected)
    out = pl.select(pl.lit(a).list.last()).to_series()
    assert_series_equal(out, expected)

    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        a.list.get(3, null_on_oob=False)

    # Null index.
    out_df = a.to_frame().select(pl.col.a.list.get(pl.lit(None), null_on_oob=False))
    expected_df = pl.Series("a", [None, None, None], dtype=pl.Int64).to_frame()
    assert_frame_equal(out_df, expected_df)

    # item()
    a = pl.Series("a", [[1], [4], [6]])
    expected = pl.Series("a", [1, 4, 6])
    out = a.list.item()
    assert_series_equal(out, expected)

    a = pl.Series("a", [[1, 2, 3], [4, 5], [6, 7, 8, 9]])

    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        a.list.get(-3, null_on_oob=False)

    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        pl.DataFrame(
            {"a": [[1], [2], [3], [4, 5, 6], [7, 8, 9], [None, 11]]}
        ).with_columns(
            pl.col("a").list.get(i, null_on_oob=False).alias(f"get_{i}")
            for i in range(4)
        )

    # get by indexes where some are out of bounds
    df = pl.DataFrame({"cars": [[1, 2, 3], [2, 3], [4], []], "indexes": [-2, 1, -3, 0]})

    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        df.select([pl.col("cars").list.get("indexes", null_on_oob=False)]).to_dict(
            as_series=False
        )

    # exact on oob boundary
    df = pl.DataFrame(
        {
            "index": [3, 3, 3],
            "lists": [[3, 4, 5], [4, 5, 6], [7, 8, 9, 4]],
        }
    )

    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        df.select(pl.col("lists").list.get(3, null_on_oob=False))

    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        df.select(pl.col("lists").list.get(pl.col("index"), null_on_oob=False))


def test_list_arr_get_null_on_oob() -> None:
    a = pl.Series("a", [[1, 2, 3], [4, 5], [6, 7, 8, 9]])
    out = a.list.get(0, null_on_oob=True)
    expected = pl.Series("a", [1, 4, 6])
    assert_series_equal(out, expected)
    out = a.list[0]
    expected = pl.Series("a", [1, 4, 6])
    assert_series_equal(out, expected)
    out = a.list.first()
    assert_series_equal(out, expected)
    out = pl.select(pl.lit(a).list.first()).to_series()
    assert_series_equal(out, expected)

    out = a.list.get(-1, null_on_oob=True)
    expected = pl.Series("a", [3, 5, 9])
    assert_series_equal(out, expected)
    out = a.list.last()
    assert_series_equal(out, expected)
    out = pl.select(pl.lit(a).list.last()).to_series()
    assert_series_equal(out, expected)

    # Out of bounds index.
    out = a.list.get(3, null_on_oob=True)
    expected = pl.Series("a", [None, None, 9])
    assert_series_equal(out, expected)

    # Null index.
    out_df = a.to_frame().select(pl.col.a.list.get(pl.lit(None), null_on_oob=True))
    expected_df = pl.Series("a", [None, None, None], dtype=pl.Int64).to_frame()
    assert_frame_equal(out_df, expected_df)

    a = pl.Series("a", [[1, 2, 3], [4, 5], [6, 7, 8, 9]])
    out = a.list.get(-3, null_on_oob=True)
    expected = pl.Series("a", [1, None, 7])
    assert_series_equal(out, expected)

    assert pl.DataFrame(
        {"a": [[1], [2], [3], [4, 5, 6], [7, 8, 9], [None, 11]]}
    ).with_columns(
        pl.col("a").list.get(i, null_on_oob=True).alias(f"get_{i}") for i in range(4)
    ).to_dict(as_series=False) == {
        "a": [[1], [2], [3], [4, 5, 6], [7, 8, 9], [None, 11]],
        "get_0": [1, 2, 3, 4, 7, None],
        "get_1": [None, None, None, 5, 8, 11],
        "get_2": [None, None, None, 6, 9, None],
        "get_3": [None, None, None, None, None, None],
    }

    # get by indexes where some are out of bounds
    df = pl.DataFrame({"cars": [[1, 2, 3], [2, 3], [4], []], "indexes": [-2, 1, -3, 0]})

    assert df.select([pl.col("cars").list.get("indexes", null_on_oob=True)]).to_dict(
        as_series=False
    ) == {"cars": [2, 3, None, None]}
    # exact on oob boundary
    df = pl.DataFrame(
        {
            "index": [3, 3, 3],
            "lists": [[3, 4, 5], [4, 5, 6], [7, 8, 9, 4]],
        }
    )

    assert df.select(pl.col("lists").list.get(3, null_on_oob=True)).to_dict(
        as_series=False
    ) == {"lists": [None, None, 4]}
    assert df.select(
        pl.col("lists").list.get(pl.col("index"), null_on_oob=True)
    ).to_dict(as_series=False) == {"lists": [None, None, 4]}


def test_list_categorical_get() -> None:
    df = pl.DataFrame(
        {
            "actions": pl.Series(
                [["a", "b"], ["c"], [None], None], dtype=pl.List(pl.Categorical)
            ),
        }
    )
    expected = pl.Series("actions", ["a", "c", None, None], dtype=pl.Categorical)
    assert_series_equal(
        df["actions"].list.get(0, null_on_oob=True), expected, categorical_as_str=True
    )


def test_list_gather_wrong_indices_list_type() -> None:
    a = pl.Series("a", [[1, 2, 3], [4, 5], [6, 7, 8, 9]])
    expected = pl.Series("a", [[1, 2], [4], [6, 9]])

    # int8
    indices_series = pl.Series("indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.Int8))
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # int16
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.Int16)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # int32
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.Int32)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # int64
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.Int64)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # uint8
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.UInt8)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # uint16
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.UInt16)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # uint32
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.UInt32)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    # uint64
    indices_series = pl.Series(
        "indices", [[0, 1], [0], [0, 3]], dtype=pl.List(pl.UInt64)
    )
    result = a.list.gather(indices=indices_series)
    assert_series_equal(result, expected)

    df = pl.DataFrame(
        {
            "index": [["2"], ["2"], ["2"]],
            "lists": [[3, 4, 5], [4, 5, 6], [7, 8, 9, 4]],
        }
    )
    with pytest.raises(
        InvalidOperationError,
        match=re.escape(
            "list.gather operation not supported for dtypes `list[i64]` and `list[str]`"
        ),
    ):
        df.select(pl.col("lists").list.gather(pl.col("index")))


def test_contains() -> None:
    a = pl.Series("a", [[1, 2, 3], [2, 5], [6, 7, 8, 9]])
    out = a.list.contains(2)
    expected = pl.Series("a", [True, True, False])
    assert_series_equal(out, expected)

    out = pl.select(pl.lit(a).list.contains(2)).to_series()
    assert_series_equal(out, expected)


def test_list_contains_invalid_datatype() -> None:
    df = pl.DataFrame({"a": [[1, 2], [3, 4]]}, schema={"a": pl.Array(pl.Int8, shape=2)})
    with pytest.raises(
        InvalidOperationError,
        match=r"expected List data type for list operation, got: Array\(Int8, 2\)",
    ):
        df.select(pl.col("a").list.contains(2))


def test_list_contains_wildcard_expansion() -> None:
    # Test that wildcard expansions occurs correctly in list.contains
    # https://github.com/pola-rs/polars/issues/18968
    df = pl.DataFrame({"a": [[1, 2]], "b": [[3, 4]]})
    assert df.select(pl.all().list.contains(3)).to_dict(as_series=False) == {
        "a": [False],
        "b": [True],
    }


def test_list_concat() -> None:
    df = pl.DataFrame({"a": [[1, 2], [1], [1, 2, 3]]})

    out = df.select([pl.col("a").list.concat(pl.Series([[1, 2]]))])
    assert out["a"][0].to_list() == [1, 2, 1, 2]

    out = df.select([pl.col("a").list.concat([1, 4])])
    assert out["a"][0].to_list() == [1, 2, 1, 4]

    out_s = df["a"].list.concat([4, 1])
    assert out_s[0].to_list() == [1, 2, 4, 1]


def test_list_join() -> None:
    df = pl.DataFrame(
        {
            "a": [["ab", "c", "d"], ["e", "f"], ["g"], [], None],
            "separator": ["&", None, "*", "_", "*"],
        }
    )
    out = df.select(pl.col("a").list.join("-"))
    assert out.to_dict(as_series=False) == {"a": ["ab-c-d", "e-f", "g", "", None]}
    out = df.select(pl.col("a").list.join(pl.col("separator")))
    assert out.to_dict(as_series=False) == {"a": ["ab&c&d", None, "g", "", None]}

    # test ignore_nulls argument
    df = pl.DataFrame(
        {
            "a": [["a", None, "b", None], None, [None, None], ["c", "d"], []],
            "separator": ["-", "&", " ", "@", "/"],
        }
    )
    # ignore nulls
    out = df.select(pl.col("a").list.join("-", ignore_nulls=True))
    assert out.to_dict(as_series=False) == {"a": ["a-b", None, "", "c-d", ""]}
    out = df.select(pl.col("a").list.join(pl.col("separator"), ignore_nulls=True))
    assert out.to_dict(as_series=False) == {"a": ["a-b", None, "", "c@d", ""]}
    # propagate nulls
    out = df.select(pl.col("a").list.join("-", ignore_nulls=False))
    assert out.to_dict(as_series=False) == {"a": [None, None, None, "c-d", ""]}
    out = df.select(pl.col("a").list.join(pl.col("separator"), ignore_nulls=False))
    assert out.to_dict(as_series=False) == {"a": [None, None, None, "c@d", ""]}


def test_list_arr_empty() -> None:
    df = pl.DataFrame({"cars": [[1, 2, 3], [2, 3], [4], []]})

    out = df.select(
        pl.col("cars").list.first().alias("cars_first"),
        pl.when(pl.col("cars").list.first() == 2)
        .then(1)
        .when(pl.col("cars").list.contains(2))
        .then(2)
        .otherwise(3)
        .alias("cars_literal"),
    )
    expected = pl.DataFrame(
        {"cars_first": [1, 2, 4, None], "cars_literal": [2, 1, 3, 3]},
        schema_overrides={"cars_literal": pl.Int32},  # Literals default to Int32
    )
    assert_frame_equal(out, expected)


def test_list_argminmax() -> None:
    s = pl.Series("a", [[1, 2], [3, 2, 1]])
    expected = pl.Series("a", [0, 2], dtype=pl.get_index_type())
    assert_series_equal(s.list.arg_min(), expected)
    expected = pl.Series("a", [1, 0], dtype=pl.get_index_type())
    assert_series_equal(s.list.arg_max(), expected)


def test_list_shift() -> None:
    s = pl.Series("a", [[1, 2], [3, 2, 1]])
    expected = pl.Series("a", [[None, 1], [None, 3, 2]])
    assert s.list.shift().to_list() == expected.to_list()

    df = pl.DataFrame(
        {
            "values": [
                [1, 2, None],
                [1, 2, 3],
                [None, 1, 2],
                [None, None, None],
                [1, 2],
            ],
            "shift": [1, -2, 3, 2, None],
        }
    )
    df = df.select(pl.col("values").list.shift(pl.col("shift")))
    expected_df = pl.DataFrame(
        {
            "values": [
                [None, 1, 2],
                [3, None, None],
                [None, None, None],
                [None, None, None],
                None,
            ]
        }
    )
    assert_frame_equal(df, expected_df)


def test_list_drop_nulls_eager() -> None:
    s = pl.Series("values", [[1, None, 2, None], [None, None], [1, 2], None])
    expected = pl.Series("values", [[1, 2], [], [1, 2], None])
    assert_series_equal(s.list.drop_nulls(), expected)

    df = pl.DataFrame({"values": [[None, 1, None, 2], [None], [3, 4]]})
    df = df.select(pl.col("values").list.drop_nulls())
    expected_df = pl.DataFrame({"values": [[1, 2], [], [3, 4]]})
    assert_frame_equal(df, expected_df)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    "data",
    [
        [None, ["value"]],
        [None, ["value", None]],
        [None, [None, "value", None]],
    ],
)
def test_list_drop_nulls_lazy(engine: EngineType, data: list[Any]) -> None:
    res = (
        pl.LazyFrame({"foo": data})
        .with_columns(pl.col("foo").list.drop_nulls())
        .collect(engine=engine)
    )
    expected = pl.DataFrame({"foo": [None, ["value"]]})
    assert_frame_equal(res, expected)


def test_list_sample() -> None:
    s = pl.Series("values", [[1, 2, 3, None], [None, None], [1, 2], None])

    expected_sample_n = pl.Series("values", [[3, None], [None], [2], None])
    result_n = s.list.sample(n=pl.Series([2, 1, 1, 1]), shuffle=False, seed=1)
    assert_series_equal(result_n, expected_sample_n)

    expected_sample_frac = pl.Series("values", [[3, None], [None], [1, 2], None])
    result_frac = s.list.sample(
        fraction=pl.Series([0.5, 0.5, 1.0, 0.3]), shuffle=False, seed=1
    )
    assert_series_equal(result_frac, expected_sample_frac)

    df = pl.DataFrame(
        {
            "values": [[1, 2, 3, None], [None, None], [3, 4]],
            "n": [2, 1, 2],
            "frac": [0.5, 0.5, 1.0],
        }
    )
    df = df.select(
        sample_n=pl.col("values").list.sample(n=pl.col("n"), shuffle=False, seed=1),
        sample_frac=pl.col("values").list.sample(
            fraction=pl.col("frac"), shuffle=False, seed=1
        ),
    )
    expected_df = pl.DataFrame(
        {
            "sample_n": [[3, None], [None], [3, 4]],
            "sample_frac": [[3, None], [None], [3, 4]],
        }
    )
    assert_frame_equal(df, expected_df)


def test_list_diff() -> None:
    s = pl.Series("a", [[1, 2], [10, 2, 1]])
    expected = pl.Series("a", [[None, 1], [None, -8, -1]])
    assert s.list.diff().to_list() == expected.to_list()


def test_slice() -> None:
    vals = [[1, 2, 3, 4], [10, 2, 1]]
    s = pl.Series("a", vals)
    assert s.list.head(2).to_list() == [[1, 2], [10, 2]]
    assert s.list.tail(2).to_list() == [[3, 4], [2, 1]]
    assert s.list.tail(200).to_list() == vals
    assert s.list.head(200).to_list() == vals
    assert s.list.slice(1, 2).to_list() == [[2, 3], [2, 1]]
    assert s.list.slice(-5, 2).to_list() == [[1], []]


def test_list_ternary_concat() -> None:
    df = pl.DataFrame(
        {
            "list1": [["123", "456"], None],
            "list2": [["789"], ["zzz"]],
        }
    )

    assert df.with_columns(
        pl.when(pl.col("list1").is_null())
        .then(pl.col("list1").list.concat(pl.col("list2")))
        .otherwise(pl.col("list2"))
        .alias("result")
    ).to_dict(as_series=False) == {
        "list1": [["123", "456"], None],
        "list2": [["789"], ["zzz"]],
        "result": [["789"], None],
    }

    assert df.with_columns(
        pl.when(pl.col("list1").is_null())
        .then(pl.col("list2"))
        .otherwise(pl.col("list1").list.concat(pl.col("list2")))
        .alias("result")
    ).to_dict(as_series=False) == {
        "list1": [["123", "456"], None],
        "list2": [["789"], ["zzz"]],
        "result": [["123", "456", "789"], ["zzz"]],
    }


def test_arr_contains_categorical() -> None:
    df = pl.DataFrame(
        {"str": ["A", "B", "A", "B", "C"], "group": [1, 1, 2, 1, 2]}
    ).lazy()
    df = df.with_columns(pl.col("str").cast(pl.Categorical))
    df_groups = df.group_by("group").agg([pl.col("str").alias("str_list")])

    result = df_groups.filter(pl.col("str_list").list.contains("C")).collect()
    expected = {"group": [2], "str_list": [["A", "C"]]}
    assert result.to_dict(as_series=False) == expected


def test_list_slice() -> None:
    df = pl.DataFrame(
        {
            "lst": [[1, 2, 3, 4], [10, 2, 1]],
            "offset": [1, 2],
            "len": [3, 2],
        }
    )

    assert df.select([pl.col("lst").list.slice("offset", "len")]).to_dict(
        as_series=False
    ) == {"lst": [[2, 3, 4], [1]]}
    assert df.select([pl.col("lst").list.slice("offset", 1)]).to_dict(
        as_series=False
    ) == {"lst": [[2], [1]]}
    assert df.select([pl.col("lst").list.slice(-2, "len")]).to_dict(
        as_series=False
    ) == {"lst": [[3, 4], [2, 1]]}


def test_list_sliced_get_5186() -> None:
    # https://github.com/pola-rs/polars/issues/5186
    n = 30
    df = pl.from_dict(
        {
            "ind": pl.arange(0, n, eager=True),
            "inds": pl.Series(
                np.stack([np.arange(n), -np.arange(n)], axis=-1), dtype=pl.List
            ),
        }
    )

    exprs = [
        "ind",
        pl.col("inds").list.first().alias("first_element"),
        pl.col("inds").list.last().alias("last_element"),
    ]
    out1 = df.select(exprs)[10:20]
    out2 = df[10:20].select(exprs)
    assert_frame_equal(out1, out2)


def test_list_amortized_apply_explode_5812() -> None:
    s = pl.Series([None, [1, 3], [0, -3], [1, 2, 2]])
    assert s.list.sum().to_list() == [None, 4, -3, 5]
    assert s.list.min().to_list() == [None, 1, -3, 1]
    assert s.list.max().to_list() == [None, 3, 0, 2]
    assert s.list.arg_min().to_list() == [None, 0, 1, 0]
    assert s.list.arg_max().to_list() == [None, 1, 0, 1]


def test_list_slice_5866() -> None:
    vals = [[1, 2, 3, 4], [10, 2, 1]]
    s = pl.Series("a", vals)
    assert s.list.slice(1).to_list() == [[2, 3, 4], [2, 1]]


def test_list_gather() -> None:
    s = pl.Series("a", [[1, 2, 3], [4, 5], [6, 7, 8]])
    # mypy: we make it work, but idiomatic is `arr.get`.
    assert s.list.gather([0, 1]).to_list() == [[1, 2], [4, 5], [6, 7]]
    assert s.list.gather([-1, 1]).to_list() == [[3, 2], [5, 5], [8, 7]]

    msg = "`list.gather` indices must be a list of integers, not a flat dyn int. Use `implode` to wrap the flat value into a list."
    with pytest.raises(InvalidOperationError, match=re.escape(msg)):
        s.list.gather(0)  # type: ignore[arg-type]

    # use another list to make sure negative indices are respected
    gatherer = pl.Series([[-1, 1], [-1, 1], [-1, -2]])
    assert s.list.gather(gatherer).to_list() == [[3, 2], [5, 5], [8, 7]]
    with pytest.raises(OutOfBoundsError, match=r"gather indices are out of bounds"):
        s.list.gather([1, 2])
    s = pl.Series(
        [["A", "B", "C"], ["A"], ["B"], ["1", "2"], ["e"]],
    )

    assert s.list.gather([0, 2], null_on_oob=True).to_list() == [
        ["A", "C"],
        ["A", None],
        ["B", None],
        ["1", None],
        ["e", None],
    ]
    assert s.list.gather([0, 1, 2], null_on_oob=True).to_list() == [
        ["A", "B", "C"],
        ["A", None, None],
        ["B", None, None],
        ["1", "2", None],
        ["e", None, None],
    ]
    s = pl.Series([[42, 1, 2], [5, 6, 7]])

    with pytest.raises(OutOfBoundsError, match=r"gather indices are out of bounds"):
        s.list.gather(pl.Series([[0, 1, 2, 3], [0, 1, 2, 3]]))

    assert s.list.gather([0, 1, 2, 3], null_on_oob=True).to_list() == [
        [42, 1, 2, None],
        [5, 6, 7, None],
    ]


def test_list_gather_column_name() -> None:
    df = pl.DataFrame({"a": [[10, 20, 30]], "idx": [[0, 2]]})
    assert df.select(pl.col("a").list.gather("idx")).item().to_list() == [10, 30]


@pytest.mark.parametrize("maintain_order", [False, True])
def test_list_function_group_awareness(maintain_order: bool) -> None:
    df = pl.DataFrame(
        {
            "a": [100, 103, 105, 106, 105, 104, 103, 106, 100, 102],
            "group": [0, 0, 1, 1, 1, 1, 1, 1, 2, 2],
        }
    )

    assert_frame_equal(
        df.group_by("group", maintain_order=maintain_order).agg(
            [
                pl.col("a").get(0).alias("get_scalar"),
                pl.col("a").gather([0]).alias("take_no_implode"),
                pl.col("a").implode().list.get(0).alias("implode_get"),
                pl.col("a").implode().list.gather([0]).alias("implode_take"),
                pl.col("a").implode().list.slice(0, 3).alias("implode_slice"),
            ]
        ),
        pl.DataFrame(
            {
                "group": [0, 1, 2],
                "get_scalar": [100, 105, 100],
                "take_no_implode": [[100], [105], [100]],
                "implode_get": [100, 105, 100],
                "implode_take": [[100], [105], [100]],
                "implode_slice": [[100, 103], [105, 106, 105], [100, 102]],
            }
        ),
        check_row_order=maintain_order,
    )


def test_list_get_logical_types() -> None:
    df = pl.DataFrame(
        {
            "date_col": [[datetime(2023, 2, 1).date(), datetime(2023, 2, 2).date()]],
            "datetime_col": [[datetime(2023, 2, 1), datetime(2023, 2, 2)]],
        }
    )

    assert df.select(pl.all().list.get(1).name.suffix("_element_1")).to_dict(
        as_series=False
    ) == {
        "date_col_element_1": [date(2023, 2, 2)],
        "datetime_col_element_1": [datetime(2023, 2, 2, 0, 0)],
    }


def test_list_gather_logical_type() -> None:
    def chunk(name: str, value: float) -> pl.DataFrame:
        return pl.DataFrame(
            {"foo": [[name, name, "bar"]], "bar": [[value, 10.0, 12.0]]}
        ).with_columns(pl.col("foo").cast(pl.List(pl.Categorical)))

    # The two rows have to differ: concatenating chunks that hold the same single value
    # keeps them as one scalar column.
    df = pl.concat([chunk("foo", 5.0), chunk("baz", 6.0)], rechunk=False)
    assert df.n_chunks() == 2
    assert df.select(pl.all().gather([0, 1])).to_dict(as_series=False) == {
        "foo": [["foo", "foo", "bar"], ["baz", "baz", "bar"]],
        "bar": [[5.0, 10.0, 12.0], [6.0, 10.0, 12.0]],
    }


def test_list_unique() -> None:
    s = pl.Series([[1, 1, 2, 2, 3], [3, 3, 3, 2, 1, 2]])
    result = s.list.unique(maintain_order=True)
    expected = pl.Series([[1, 2, 3], [3, 2, 1]])
    assert_series_equal(result, expected)


def test_list_unique2() -> None:
    s = pl.Series("a", [[2, 1], [1, 2, 2]])
    result = s.list.unique()
    assert len(result) == 2
    assert sorted(result[0]) == [1, 2]
    assert sorted(result[1]) == [1, 2]


def test_list_to_struct() -> None:
    df = pl.DataFrame({"n": [[0, 1, 2], [0, 1]]})

    assert df.select(
        pl.col("n").list.to_struct(["field_0", "field_1", "field_2"])
    ).rows(named=True) == [
        {"n": {"field_0": 0, "field_1": 1, "field_2": 2}},
        {"n": {"field_0": 0, "field_1": 1, "field_2": None}},
    ]

    assert df.select(pl.col("n").list.to_struct(["n0", "n1", "n2"])).rows(
        named=True
    ) == [
        {"n": {"n0": 0, "n1": 1, "n2": 2}},
        {"n": {"n0": 0, "n1": 1, "n2": None}},
    ]

    assert df.select(pl.col("n").list.to_struct(["one", "two", "three"])).rows(
        named=True
    ) == [
        {"n": {"one": 0, "two": 1, "three": 2}},
        {"n": {"one": 0, "two": 1, "three": None}},
    ]

    q = df.lazy().select(pl.col("n").list.to_struct(["a", "b"]).struct.field("a"))
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [0, 0]}))


def test_list_to_struct_all_null_12119() -> None:
    s = pl.Series([None], dtype=pl.List(pl.Int64))
    result = s.list.to_struct(["a", "b", "c"]).to_list()
    assert result == [None]


def test_select_from_list_to_struct_11143() -> None:
    ldf = pl.LazyFrame({"some_col": [[1.0, 2.0], [1.5, 3.0]]})
    ldf = ldf.select(pl.col("some_col").list.to_struct(["a", "b"]))
    df = ldf.select(pl.col("some_col").struct.field("a")).collect()
    assert df.equals(pl.DataFrame({"a": [1.0, 1.5]}))


def test_list_arr_get_8810() -> None:
    assert pl.DataFrame(pl.Series("a", [None], pl.List(pl.Int64))).select(
        pl.col("a").list.get(0, null_on_oob=True)
    ).to_dict(as_series=False) == {"a": [None]}


def test_list_tail_underflow_9087() -> None:
    assert pl.Series([["a", "b", "c"]]).list.tail(pl.lit(1, pl.UInt32)).to_list() == [
        ["c"]
    ]


def test_list_count_match_boolean_nulls_9141() -> None:
    a = pl.DataFrame({"a": [[True, None, False]]})
    assert a.select(pl.col("a").list.count_matches(True))["a"].to_list() == [1]


def test_list_count_match_categorical() -> None:
    df = pl.DataFrame(
        {"list": [["0"], ["1"], ["1", "2", "3", "2"], ["1", "2", "1"], ["4", "4"]]},
        schema={"list": pl.List(pl.Categorical)},
    )
    assert df.select(pl.col("list").list.count_matches("2").alias("number_of_twos"))[
        "number_of_twos"
    ].to_list() == [0, 0, 2, 1, 0]


def test_list_count_matches_boolean_nulls_9141() -> None:
    a = pl.DataFrame({"a": [[True, None, False]]})

    assert a.select(pl.col("a").list.count_matches(True))["a"].to_list() == [1]


def test_list_count_matches_wildcard_expansion() -> None:
    # Test that wildcard expansions occurs correctly in list.count_match
    # https://github.com/pola-rs/polars/issues/18968
    df = pl.DataFrame({"a": [[1, 2]], "b": [[3, 4]]})
    assert df.select(pl.all().list.count_matches(3)).to_dict(as_series=False) == {
        "a": [0],
        "b": [1],
    }


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_list_count_matches_scalar_element(engine: EngineType) -> None:
    # More rows than threads, so that a streaming morsel holds several rows.
    df = pl.DataFrame({"l": [[1, 2, 1]] * 300, "x": [1] * 300})
    out = (
        df.lazy()
        .select(pl.col("l").list.count_matches(pl.col("x").first()))
        .collect(engine=engine)
    )
    assert out.to_series().to_list() == [2] * 300


@pytest.mark.parametrize("height", [1, 3])
def test_list_count_matches_element_per_row_raises(height: int) -> None:
    df = pl.DataFrame({"l": [[1, 2, 1]] * height, "x": [1] * height})
    with pytest.raises(ShapeError, match="'element' must be a scalar value"):
        df.select(pl.col("l").list.count_matches(pl.col("x")))


def test_list_gather_oob_10079() -> None:
    df = pl.DataFrame(
        {
            "a": [[1, 2, 3], [], [None, 3], [5, 6, 7]],
            "b": [["2"], ["3"], [None], ["3", "Hi"]],
        }
    )
    with pytest.raises(OutOfBoundsError, match="gather indices are out of bounds"):
        df.select(pl.col("a").gather(999))


@pytest.mark.parametrize(
    "a",
    [
        pl.Series("a", [], pl.List(pl.Int64)),
        pl.Series("a", [None, None], pl.List(pl.Int64)),
    ],
)
def test_list_gather_keeps_dtype(a: pl.Series) -> None:
    idx = pl.Series("i", [[0]] * len(a), pl.List(pl.UInt32))
    out = pl.DataFrame([a, idx]).select(pl.col("a").list.gather(pl.col("i")))
    assert_series_equal(
        out.to_series(), pl.Series("a", [None] * len(a), pl.List(pl.Int64))
    )


def test_list_gather_after_eval() -> None:
    lf = (
        pl.LazyFrame({"d": [1, 1, 2], "t": [3, 1, 2]})
        .group_by("d")
        .agg(pl.col("t").implode(maintain_order=False))
        .with_columns(i=pl.col("t").list.eval(pl.element().arg_sort()))
        .select("d", pl.col("t").list.gather(pl.col("i")))
    )
    expected = pl.DataFrame({"d": [1, 2], "t": [[1, 3], [2]]})
    assert_frame_equal(lf.collect(), expected, check_row_order=False)


def test_utf8_empty_series_arg_min_max_10703() -> None:
    res = pl.select(pl.lit(pl.Series("list", [["a"], []]))).with_columns(
        pl.all(),
        pl.all().list.arg_min().alias("arg_min"),
        pl.all().list.arg_max().alias("arg_max"),
    )
    assert res.to_dict(as_series=False) == {
        "list": [["a"], []],
        "arg_min": [0, None],
        "arg_max": [0, None],
    }


def test_list_to_array() -> None:
    data = [[1.0, 2.0], [3.0, 4.0]]
    s = pl.Series(data, dtype=pl.List(pl.Float32))

    result = s.list.to_array(2)
    result_slice = s[1:].list.to_array(2)

    expected = pl.Series(data, dtype=pl.Array(pl.Float32, 2))
    assert_series_equal(result, expected)

    expected_slice = pl.Series([data[1]], dtype=pl.Array(pl.Float32, 2))
    assert_series_equal(result_slice, expected_slice)

    # test logical type
    df = pl.DataFrame(
        data={"duration": [[1000, 2000], None]},
        schema={
            "duration": pl.List(pl.Datetime),
        },
    ).with_columns(pl.col("duration").list.to_array(2))

    expected_df = pl.DataFrame(
        data={"duration": [[1000, 2000], None]},
        schema={
            "duration": pl.Array(pl.Datetime, 2),
        },
    )
    assert_frame_equal(df, expected_df)


def test_list_to_array_wrong_lengths() -> None:
    s = pl.Series([[1.0, 2.0], [3.0, 4.0]], dtype=pl.List(pl.Float32))
    with pytest.raises(ComputeError, match="not all elements have the specified width"):
        s.list.to_array(3)


def test_list_to_array_wrong_dtype() -> None:
    s = pl.Series([1.0, 2.0])
    with pytest.raises(
        InvalidOperationError,
        match="expected List data type for list operation, got: Float64",
    ):
        s.list.to_array(2)


def test_list_lengths() -> None:
    s = pl.Series([[1, 2, None], [5]])
    result = s.list.len()
    expected = pl.Series([3, 1], dtype=pl.get_index_type())
    assert_series_equal(result, expected)

    s = pl.Series("a", [[1, 2], [1, 2, 3]])
    assert_series_equal(s.list.len(), pl.Series("a", [2, 3], dtype=pl.get_index_type()))
    df = pl.DataFrame([s])
    assert_series_equal(
        df.select(pl.col("a").list.len())["a"],
        pl.Series("a", [2, 3], dtype=pl.get_index_type()),
    )

    assert_series_equal(
        pl.select(
            pl.when(pl.Series([True, False]))
            .then(pl.Series([[1, 1], [1, 1]]))
            .list.len()
        ).to_series(),
        pl.Series([2, None], dtype=pl.get_index_type()),
    )

    assert_series_equal(
        pl.select(
            pl.when(pl.Series([False, False]))
            .then(pl.Series([[1, 1], [1, 1]]))
            .list.len()
        ).to_series(),
        pl.Series([None, None], dtype=pl.get_index_type()),
    )


def test_list_arithmetic() -> None:
    s = pl.Series("a", [[1, 2], [1, 2, 3]])
    assert_series_equal(s.list.sum(), pl.Series("a", [3, 6]))
    assert_series_equal(s.list.mean(), pl.Series("a", [1.5, 2.0]))
    assert_series_equal(s.list.max(), pl.Series("a", [2, 3]))
    assert_series_equal(s.list.min(), pl.Series("a", [1, 1]))


def test_list_ordering() -> None:
    s = pl.Series("a", [[2, 1], [1, 3, 2]])
    assert_series_equal(s.list.sort(), pl.Series("a", [[1, 2], [1, 2, 3]]))
    assert_series_equal(s.list.reverse(), pl.Series("a", [[1, 2], [2, 3, 1]]))

    # test nulls_last
    s = pl.Series([[None, 1, 2], [-1, None, 9]])
    assert_series_equal(
        s.list.sort(nulls_last=True), pl.Series([[1, 2, None], [-1, 9, None]])
    )
    assert_series_equal(
        s.list.sort(nulls_last=False), pl.Series([[None, 1, 2], [None, -1, 9]])
    )


def test_list_get_logical_type() -> None:
    s = pl.Series(
        "a",
        [
            [date(1999, 1, 1), date(2000, 1, 1)],
            [date(2001, 10, 1), None],
        ],
        dtype=pl.List(pl.Date),
    )

    out = s.list.get(0)
    expected = pl.Series(
        "a",
        [date(1999, 1, 1), date(2001, 10, 1)],
        dtype=pl.Date,
    )
    assert_series_equal(out, expected)

    out = s.list.get(pl.Series([1, -2]))
    expected = pl.Series(
        "a",
        [date(2000, 1, 1), date(2001, 10, 1)],
        dtype=pl.Date,
    )
    assert_series_equal(out, expected)


def test_list_gather_every() -> None:
    df = pl.DataFrame(
        {
            "lst": [[1, 2, 3], [], [4, 5], None, [6, 7, 8], [9, 10, 11, 12]],
            "n": [2, 2, 1, 3, None, 2],
            "offset": [None, 1, 0, 1, 2, 2],
        }
    )

    out = df.select(
        n_expr=pl.col("lst").list.gather_every(pl.col("n"), 0),
        offset_expr=pl.col("lst").list.gather_every(2, pl.col("offset")),
        all_expr=pl.col("lst").list.gather_every(pl.col("n"), pl.col("offset")),
        all_lit=pl.col("lst").list.gather_every(2, 0),
    )

    expected = pl.DataFrame(
        {
            "n_expr": [[1, 3], [], [4, 5], None, None, [9, 11]],
            "offset_expr": [None, [], [4], None, [8], [11]],
            "all_expr": [None, [], [4, 5], None, None, [11]],
            "all_lit": [[1, 3], [], [4], None, [6, 8], [9, 11]],
        }
    )

    assert_frame_equal(out, expected)


def test_list_n_unique() -> None:
    df = pl.DataFrame(
        {
            "a": [[1, 1, 2], [3, 3], [None], None, []],
        }
    )

    out = df.select(n_unique=pl.col("a").list.n_unique())
    expected = pl.DataFrame(
        {"n_unique": [2, 1, 1, None, 0]}, schema={"n_unique": pl.get_index_type()}
    )
    assert_frame_equal(out, expected)


def test_list_get_null_list_broadcast() -> None:
    df = pl.DataFrame({"i": [0, 1]})
    out = df.select(pl.lit(None, dtype=pl.List(pl.String)).list.get(pl.col("i")))
    assert out.to_series().to_list() == [None, None]


@pytest.mark.parametrize("index", [-(2**63), 2**63 - 1])
def test_list_get_extreme_index(index: int) -> None:
    df = pl.DataFrame({"a": [[1], None, [], [1, 2]]})
    out = df.select(
        scalar=pl.col("a").list.get(index, null_on_oob=True),
        column=pl.col("a").list.get(pl.repeat(index, 4), null_on_oob=True),
    )
    assert out.to_dict(as_series=False) == {
        "scalar": [None] * 4,
        "column": [None] * 4,
    }
    gets: list[int | pl.Expr] = [index, pl.repeat(index, 4)]
    for get in gets:
        with pytest.raises(OutOfBoundsError, match="out of bounds"):
            df.select(pl.col("a").list.get(get))


def test_list_get_with_null() -> None:
    df = pl.DataFrame({"a": [None, [1, 2]], "b": [False, True]})

    # We allow two layouts of null in ListArray:
    # 1. null element are stored as arbitrary values in `value` array.
    # 2. null element are not stored in `value` array.
    out = df.select(
        # For performance reasons, when-then-otherwise produces the list with layout-1.
        layout1=pl.when(pl.col("b")).then([1, 2]).list.get(0, null_on_oob=True),
        layout2=pl.col("a").list.get(0, null_on_oob=True),
    )

    expected = pl.DataFrame(
        {
            "layout1": [None, 1],
            "layout2": [None, 1],
        }
    )

    assert_frame_equal(out, expected)


def test_list_sum_bool_schema() -> None:
    q = pl.LazyFrame({"x": [[True, True, False]]})
    assert q.select(pl.col("x").list.sum()).collect_schema()["x"] == pl.get_index_type()


def test_list_sum_decimal_schema() -> None:
    # like `sum()`, the sum takes the full precision
    q = pl.LazyFrame({"x": [[1, 2]]}, schema={"x": pl.List(pl.Decimal(10, 2))})
    q = q.select(pl.col("x").list.sum())
    assert q.collect_schema()["x"] == pl.Decimal(38, 2)
    assert q.collect().schema == q.collect_schema()


def test_list_concat_struct_19279() -> None:
    df = pl.select(
        pl.struct(
            s=pl.lit("abcd").str.split("").explode(empty_as_null=True),
            i=pl.int_range(0, 4),
        )
    )
    df = pl.concat([df[:2], df[-2:]])
    assert df.select(pl.concat_list("s")).to_dict(as_series=False) == {
        "s": [
            [{"s": "a", "i": 0}],
            [{"s": "b", "i": 1}],
            [{"s": "c", "i": 2}],
            [{"s": "d", "i": 3}],
        ]
    }


def test_list_eval_element_schema_19345() -> None:
    assert_frame_equal(
        (
            pl.LazyFrame({"a": [[{"a": 1}]]})
            .select(pl.col("a").list.eval(pl.element().struct.field("a")))
            .collect()
        ),
        pl.DataFrame({"a": [[1]]}),
    )


@pytest.mark.parametrize(
    ("agg", "inner_dtype", "expected_dtype"),
    [
        ("sum", pl.Int8, pl.Int64),
        ("max", pl.Int8, pl.Int8),
        ("sum", pl.Duration("us"), pl.Duration("us")),
        ("min", pl.Duration("ms"), pl.Duration("ms")),
        ("min", pl.String, pl.String),
        ("max", pl.String, pl.String),
    ],
)
def test_list_agg_all_null(
    agg: str, inner_dtype: PolarsDataType, expected_dtype: PolarsDataType
) -> None:
    s = pl.Series([None, None], dtype=pl.List(inner_dtype))
    assert getattr(s.list, agg)().dtype == expected_dtype


@pytest.mark.parametrize(
    ("inner_dtype", "expected_inner_dtype"),
    [
        (pl.Datetime("us"), pl.Duration("us")),
        (pl.Date(), pl.Duration("us")),
        (pl.Time(), pl.Duration("ns")),
        (pl.UInt64(), pl.Int64()),
        (pl.UInt32(), pl.Int64()),
        (pl.UInt8(), pl.Int16()),
        (pl.Int8(), pl.Int8()),
        (pl.Float32(), pl.Float32()),
    ],
)
def test_list_diff_schema(
    inner_dtype: PolarsDataType, expected_inner_dtype: PolarsDataType
) -> None:
    lf = (
        pl.LazyFrame({"a": [[1, 2]]})
        .cast(pl.List(inner_dtype))
        .select(pl.col("a").list.diff(1))
    )
    expected = {"a": pl.List(expected_inner_dtype)}
    assert lf.collect_schema() == expected
    assert lf.collect().schema == expected


def test_gather_every_nzero_22027() -> None:
    df = pl.DataFrame(
        [
            pl.Series(
                "a",
                [
                    ["a"],
                    ["eb", "d"],
                ],
                pl.List(pl.String),
            ),
        ]
    )
    with pytest.raises(pl.exceptions.ComputeError):
        df.select(pl.col.a.list.gather_every(pl.Series([0, 0])))


def test_list_sample_n_unequal_lengths_22018() -> None:
    with pytest.raises(pl.exceptions.ShapeError):
        pl.Series("a", [[1, 2], [1, 2]]).list.sample(pl.Series([1, 2, 1]))


def test_list_sample_fraction_unequal_lengths_22018() -> None:
    with pytest.raises(pl.exceptions.ShapeError):
        pl.Series("a", [[1, 2], [1, 2]]).list.sample(
            fraction=pl.Series([0.5, 0.2, 0.4])
        )


def test_list_sample_scalar_column_draws_per_row() -> None:
    # A literal that `with_columns` broadcasts is stored as one repeated value.
    df = pl.DataFrame({"a": range(500)}).with_columns(x=pl.lit(list(range(1000))))
    draws = pl.col("x").list.sample(n=1).list.first().n_unique()
    assert df.select(draws).item() > 100
    assert df.lazy().select(draws).collect().item() > 100

    series = pl.Series("x", [list(range(1000))])
    one_row = pl.LazyFrame([series])
    crossed = one_row.join(pl.LazyFrame({"a": range(500)}), how="cross")
    assert crossed.select(draws).collect().item() > 100


def test_list_sample_seeded_scalar_column_evaluated_once() -> None:
    values = list(range(1000))
    df = pl.DataFrame({"a": range(500)}).with_columns(x=pl.lit(values))
    out = df.select(pl.col("x").list.sample(fraction=1.0, seed=7))
    # Equal lists get the same draw, so the result is one list that is repeated.
    assert out.estimated_size() == pl.Series([values]).estimated_size()
    assert out.height == 500
    assert out.n_unique() == 1


def test_list_sample_scalar_column_row_arguments() -> None:
    df = pl.DataFrame({"a": range(6)}).with_columns(
        x=pl.lit([1, 2, 3, 4]), null=pl.lit(None, dtype=pl.List(pl.Int64))
    )
    n = pl.when(pl.col("a") != 5).then(pl.col("a") % 3)
    out = df.select(
        n=pl.col("x").list.sample(n=n).list.len(),
        fraction=pl.col("x").list.sample(fraction=pl.col("a") % 3 / 2).list.len(),
        null_list=pl.col("null").list.sample(n=1),
        null_n=pl.col("x").list.sample(n=pl.lit(None, dtype=pl.UInt32)),
    )
    expected = pl.DataFrame(
        {
            "n": [0, 1, 2, 0, 1, None],
            "fraction": [0, 2, 4, 0, 2, 4],
            "null_list": [None] * 6,
            "null_n": [None] * 6,
        },
        schema={
            "n": pl.get_index_type(),
            "fraction": pl.get_index_type(),
            "null_list": pl.List(pl.Int64),
            "null_n": pl.List(pl.Int64),
        },
    )
    assert_frame_equal(out, expected)

    with pytest.raises(pl.exceptions.ShapeError):
        df.select(pl.col("x").list.sample(n=pl.Series([1, 2, 3])))


def test_list_sample_scalar_arguments() -> None:
    # `pl.repeat` gives a constant of the frame's height.
    df = pl.DataFrame({"a": [[1, 2, 3], [4, 5, 6, 7], None]})
    n = pl.repeat(2, pl.len())
    fraction = pl.repeat(0.5, pl.len())
    null = pl.repeat(None, pl.len(), dtype=pl.UInt32)
    out = df.select(
        n=pl.col("a").list.sample(n=n).list.len(),
        fraction=pl.col("a").list.sample(fraction=fraction).list.len(),
        lit_n=pl.lit([1, 2, 3]).list.sample(n=n).list.len(),
        lit_fraction=pl.lit([1, 2, 3, 4]).list.sample(fraction=fraction).list.len(),
        null_n=pl.col("a").list.sample(n=null).list.len(),
        lit_null_n=pl.lit([1, 2, 3]).list.sample(n=null).list.len(),
    )
    expected = pl.DataFrame(
        {
            "n": [2, 2, None],
            "fraction": [1, 2, None],
            "lit_n": [2, 2, 2],
            "lit_fraction": [2, 2, 2],
            "null_n": [None, None, None],
            "lit_null_n": [None, None, None],
        },
        schema_overrides=dict.fromkeys(
            ["n", "fraction", "lit_n", "lit_fraction", "null_n", "lit_null_n"],
            pl.get_index_type(),
        ),
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (Decimal("1.23"), pl.Decimal(9, 2)),
        ("a", pl.Enum(["a", "b"])),
        ("a", pl.Categorical),
    ],
)
def test_list_sample_single_list_keeps_logical_dtype(
    value: Any, dtype: pl.DataType
) -> None:
    single = pl.lit([value], dtype=pl.List(dtype))
    df = pl.DataFrame({"n": [1, 1, 1]}).with_columns(x=single)
    out = df.select(
        scalar_n=pl.col("x").list.sample(n=1),
        scalar_fraction=pl.col("x").list.sample(fraction=1.0),
        literal_n=single.list.sample(n=pl.col("n")),
        literal_fraction=single.list.sample(fraction=pl.col("n").cast(pl.Float64)),
    )
    expected = pl.Series([[value]] * 3, dtype=pl.List(dtype))
    for name in out.columns:
        assert_series_equal(out[name], expected.alias(name))


pl.register_extension_type("testing.list_sample", pl.Extension)


@pytest.mark.parametrize(
    ("value", "storage"),
    [("a", pl.String), (b"a", pl.Binary), (True, pl.Boolean)],
)
def test_list_sample_single_list_extension(value: Any, storage: pl.DataType) -> None:
    dtype = pl.Extension("testing.list_sample", storage)
    single = pl.Series("x", [value], dtype=storage).ext.to(dtype).implode()
    expected = pl.concat([single] * 3)
    assert_series_equal(single.list.sample(n=pl.Series([1, 1, 1])), expected)
    fraction = pl.Series([1.0, 1.0, 1.0])
    assert_series_equal(single.list.sample(fraction=fraction), expected)


def test_list_sample_n_self_broadcast() -> None:
    result = pl.Series("a", [[1, 2, 3, 4]]).list.sample(pl.Series([1, 2, 3]), seed=0)
    assert result.len() == 3
    assert [len(row) for row in result] == [1, 2, 3]


def test_list_sample_fraction_self_broadcast() -> None:
    result = pl.Series("a", [[1, 2, 3, 4]]).list.sample(
        fraction=pl.Series([0.25, 0.5, 1.0]), seed=0
    )
    assert result.len() == 3
    assert [len(row) for row in result] == [1, 2, 4]


def test_list_shift_unequal_lengths_22018() -> None:
    with pytest.raises(pl.exceptions.ShapeError):
        pl.Series("a", [[1, 2], [1, 2]]).list.shift(pl.Series([1, 2, 3]))


def test_list_shift_self_broadcast() -> None:
    assert_series_equal(
        pl.Series("a", [[1, 2]]).list.shift(pl.Series([-5, -1, 0, 1, 5, None])),
        pl.Series(
            "a",
            [
                [None, None],
                [2, None],
                [1, 2],
                [None, 1],
                [None, None],
                None,
            ],
        ),
    )


def test_list_filter_simple() -> None:
    assert_series_equal(
        pl.Series(
            [
                [1, 2, 3, 4, 5],
                [1, 3, 7, 8],
                [6, 1, 4, 5],
            ]
        ).list.filter(pl.element() < 5),
        pl.Series(
            [
                [1, 2, 3, 4],
                [1, 3],
                [1, 4],
            ]
        ),
    )


def test_list_filter_result_empty() -> None:
    assert pl.Series(
        [
            ["a"],
            ["b", "c"],
        ]
    ).list.filter(pl.element() == "d").to_list() == [
        [],
        [],
    ]


def test_list_filter_null() -> None:
    assert pl.Series(
        [
            [None, 1, 2],
            [None, None],
            [1, 2],
        ]
    ).list.filter(pl.element().is_not_null()).to_list() == [
        [1, 2],
        [],
        [1, 2],
    ]


@pytest.mark.may_fail_cloud  # reason: time check
@pytest.mark.slow
def test_list_struct_field_perf() -> None:
    # The values have to differ: concatenating chunks that hold the same single value
    # keeps them as one scalar column, which `list.eval` expands on every execution.
    base_df = pl.DataFrame({"a": [[{"fld": i}] for i in range(100)]}).rechunk()
    df = base_df

    q = df.lazy().select(pl.col("a").list.eval(pl.element().struct.field("fld")))

    t0 = time_func(q.collect, iterations=5)

    # Note: Rechunk is important here to force single threaded
    df = pl.concat(10_000 * [base_df]).rechunk()

    q = df.lazy().select(pl.col("a").list.eval(pl.element().struct.field("fld")))

    t1 = time_func(q.collect, iterations=5)

    slowdown = t1 / t0

    # Timings (Apple M3 Pro 11-core)
    # * Debug build w/ elementwise: 1x
    # * Release pypi 1.29.0: 80x
    threshold = 30

    if slowdown > threshold:
        msg = f"slowdown ({slowdown}) > {threshold}x ({t0 = }, {t1 = })"
        raise ValueError(msg)


def test_list_elementwise_eval_logical_output_type() -> None:
    out = pl.DataFrame({"a": [["2025-01-01"], ["2025-01-01"]]}).select(
        pl.col("a").list.eval(pl.element().str.strptime(pl.Datetime, format="%Y-%m-%d"))
    )

    assert_series_equal(
        out.to_series(),
        pl.Series(
            "a",
            [[datetime(2025, 1, 1)], [datetime(2025, 1, 1)]],
            dtype=pl.List(pl.Datetime),
        ),
    )


def test_list_elementwise_eval_fallible_masked_sliced() -> None:
    # Baseline - fails on invalid data
    with pytest.raises(
        InvalidOperationError, match=r"conversion from `str` to `datetime\[μs\]` failed"
    ):
        pl.DataFrame({"a": [["AAA"], ["2025-01-01"]]}).select(
            pl.col("a").list.eval(
                pl.element().str.strptime(pl.Datetime, format="%Y-%m-%d")
            )
        )

    # Ensure fallible expressions do not cause failures on masked-out data.
    out = (
        pl.DataFrame({"a": [["AAA"], ["2025-01-01"]]})
        .with_columns(pl.when(pl.Series([False, True])).then(pl.col("a")).alias("a"))
        .select(
            pl.col("a").list.eval(
                pl.element().str.strptime(pl.Datetime, format="%Y-%m-%d")
            )
        )
    )

    assert_series_equal(
        out.to_series(),
        pl.Series("a", [None, [datetime(2025, 1, 1)]], dtype=pl.List(pl.Datetime)),
    )

    out = (
        pl.DataFrame({"a": [["AAA"], ["2025-01-01"], ["2025-01-01"]]})
        .slice(1)
        .select(
            pl.col("a").list.eval(
                pl.element().str.strptime(pl.Datetime, format="%Y-%m-%d")
            )
        )
    )

    assert_series_equal(
        out.to_series(),
        pl.Series(
            "a",
            [[datetime(2025, 1, 1)], [datetime(2025, 1, 1)]],
            dtype=pl.List(pl.Datetime),
        ),
    )


def test_list_contains() -> None:
    s = pl.Series([[1, 2, None], [None], None])

    assert_series_equal(
        s.list.contains(None, nulls_equal=False),
        pl.Series([None, None, None], dtype=pl.Boolean),
    )
    assert_series_equal(
        s.list.contains(None, nulls_equal=True),
        pl.Series([True, True, None], dtype=pl.Boolean),
    )
    assert_series_equal(
        s.list.contains(1, nulls_equal=False),
        pl.Series([True, False, None], dtype=pl.Boolean),
    )
    assert_series_equal(
        s.list.contains(1, nulls_equal=True),
        pl.Series([True, False, None], dtype=pl.Boolean),
    )


def test_list_contains_multiple_sliced_chunks() -> None:
    base = pl.DataFrame(
        {
            "n": pl.Series([9, 1, 2], dtype=pl.Int8),
            "h": pl.Series([[9], [1], [2]], dtype=pl.List(pl.Int8)),
        }
    )
    df = pl.concat([base.slice(1, 1), base.slice(2, 1)], rechunk=False)
    assert df["h"].n_chunks() == 2

    assert_series_equal(
        df.select(pl.col("h").list.contains(pl.col("n"))).to_series(),
        pl.Series("h", [True, True]),
    )
    assert_series_equal(
        df.select(pl.col("h").list.contains(2)).to_series(),
        pl.Series("h", [False, True]),
    )


def test_list_diff_invalid_type() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.Series([1, 2, 3]).list.diff()


def test_list_df_invalid_type_in_planner() -> None:
    df = pl.DataFrame({"a": [1, 1], "b": [0, 1]})
    q = df.lazy().group_by("a").agg(pl.col("b").list.drop_nulls())

    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect_schema()


def test_list_slice_invalid_length_type_22025() -> None:
    df = pl.DataFrame([pl.Series("a", [["a"], ["eb", "d"]], pl.List(pl.String))])

    with pytest.raises(
        TypeError, match="'length' must be an integer, string, or expression"
    ):
        df.select(pl.col.a.list.slice(0, [0, 0]))  # type: ignore[arg-type]

    with pytest.raises(
        TypeError, match="'offset' must be an integer, string, or expression"
    ):
        df.select(pl.col.a.list.slice([0, 0], 1))  # type: ignore[arg-type]

    with pytest.raises(
        TypeError, match="'offset' must be an integer, string, or expression"
    ):
        df.select(pl.col.a.list.slice((0, 0), 1))  # type: ignore[arg-type]

    with pytest.raises(
        TypeError, match="'length' must be an integer, string, or expression"
    ):
        df.select(pl.col.a.list.slice(0, {0, 1}))  # type: ignore[arg-type]


def test_list_get_decimal_25830() -> None:
    df = pl.DataFrame(
        {
            "data": [
                [
                    Decimal("3170.047636167534520980"),
                    Decimal("3203.912032898265107424"),
                ],
                [
                    Decimal("3170.047636167534520981"),
                    Decimal("3203.912032898265107425"),
                ],
            ]
        }
    )

    out = df.select(pl.col("data").list.get(pl.lit(pl.Series([0, 1]))))
    expected = pl.DataFrame(
        {
            "data": [
                Decimal("3170.047636167534520980"),
                Decimal("3203.912032898265107425"),
            ]
        }
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    "fraction",
    [
        1.2,
        -0.1,
        pl.Series([0.5, 1.5]),
        pl.Series([0.5, -0.1]),
    ],
)
def test_list_sample_fraction_out_of_range_22024(fraction: Any) -> None:
    s = pl.Series("a", [["a"], ["eb", "d"]], pl.List(pl.String))
    with pytest.raises(ComputeError, match=r"fraction must be between 0.0 and 1.0"):
        s.list.sample(fraction=fraction)


def test_list_sample_fraction_boundary_values_22024() -> None:
    s = pl.Series("a", [["a"], ["eb", "d"]], pl.List(pl.String))

    s.list.sample(fraction=0.0)
    s.list.sample(fraction=1.0)
    s.list.sample(fraction=pl.Series([0.0, 1.0]))


def test_list_sample_fraction_with_replacement_27344() -> None:
    df = pl.DataFrame({"x": [[1]]})

    result = df.select(pl.col("x").list.sample(fraction=2, with_replacement=True))
    assert result["x"][0].to_list() == [1, 1]


# shuffle=True and shuffle=None both rely on rand::seq::index::sample's
# unspecified order, so they produce the same behavior here
@pytest.mark.parametrize("shuffle", [False, None, True])
def test_list_sample_reworked_shuffle_23557(shuffle: bool | None) -> None:
    df = pl.DataFrame({"x": [[1, 2, 3, 4]]})

    result = df.select(pl.col("x").list.sample(n=2, shuffle=shuffle, seed=0))["x"][
        0
    ].to_list()

    if shuffle is False:
        assert result == [1, 2]
    else:
        assert len(result) == 2
        assert set(result).issubset({1, 2, 3, 4})


def test_list_eval_exceed_idx_size() -> None:
    s = pl.Series([None])
    s = s.new_from_index(0, 2**31)
    assert (
        pl.Series("a", [s, s.head(-1), s.head(-2)])
        .to_frame()
        .select(
            count=pl.col("a").list.eval(pl.element().count()),
            len=pl.col("a").list.eval(pl.element().len()),
            unique=pl.col("a").list.eval(pl.element().unique()),
        )
    ).to_dict(as_series=False) == {
        "count": [[0], [0], [0]],
        "len": [[2147483648], [2147483647], [2147483646]],
        "unique": [[None], [None], [None]],
    }


@pytest.mark.parametrize(
    ("offset", "length"),
    [
        (0, pl.lit(pl.Series([1, 2, 3]))),
        (pl.lit(pl.Series([0, 1, 2])), 2),
        (pl.lit(pl.Series([0, 1, 2])), pl.lit(pl.Series([3, 2, 1]))),
    ],
)
def test_list_slice_broadcast_27480(offset: Any, length: Any) -> None:
    result = pl.select(pl.lit([0, 1, 2]).list.slice(offset, length).alias("broadcast"))
    expected = pl.select(
        pl.repeat(pl.lit([0, 1, 2]), 3).list.slice(offset, length).alias("broadcast")
    )

    assert_frame_equal(result, expected)


def test_list_slice_null_scalar_offset_29925() -> None:
    df = pl.DataFrame({"a": [[1, 2]], "b": [1]})

    assert_frame_equal(
        df.select(
            pl.when(True).then(None).otherwise(pl.col("a").list.slice(pl.col("b"), 1))
        ),
        pl.DataFrame({"literal": [None]}, schema={"literal": pl.List(pl.Int64)}),
    )

    df = pl.DataFrame({"a": [[1, 2], [3]], "b": [1, 2]})
    assert df.select(
        slice=pl.col("a").list.slice(pl.lit(None, pl.Int64), 1),
        slice_lengths=pl.col("a").list.slice(pl.lit(None, pl.Int64), pl.col("b")),
    ).to_dict(as_series=False) == {
        "slice": [None, None],
        "slice_lengths": [None, None],
    }


@pytest.mark.parametrize(
    ("offset", "length"),
    [
        (0, pl.col("n")),
        (pl.col("n"), 1),
        (pl.col("n"), pl.col("n")),
    ],
)
def test_list_slice_all_null_dtype_29926(offset: Any, length: Any) -> None:
    lf = pl.LazyFrame(
        {"a": [None, None], "n": [0, 0]},
        schema={"a": pl.List(pl.String), "n": pl.Int64},
    ).select(pl.col("a").list.slice(offset, length))
    expected = pl.DataFrame({"a": [None, None]}, schema={"a": pl.List(pl.String)})
    assert lf.collect_schema() == expected.schema
    assert_frame_equal(lf.collect(engine="in-memory"), expected)
    assert_frame_equal(lf.collect(engine="streaming"), expected)


@pytest.mark.parametrize(
    ("offset", "length", "expected"),
    [
        (pl.lit(None), 1, [None, None, None]),
        (pl.lit(None), pl.col("l"), [None, None, None]),
        (pl.col("o"), 1, [None, None, [6]]),
        (pl.col("o"), pl.lit(None), [None, None, [6]]),
        (pl.col("o"), pl.col("l"), [None, None, [6]]),
        (1, pl.lit(None), [None, [2, 3], [5, 6]]),
        (1, pl.col("l"), [None, [2, 3], [5]]),
        (pl.lit(1), pl.lit(None, pl.Int64), [None, [2, 3], [5, 6]]),
    ],
)
def test_list_slice_nulls(offset: Any, length: Any, expected: list[Any]) -> None:
    df = pl.DataFrame(
        {"a": [None, [1, 2, 3], [4, 5, 6]], "o": [1, None, -1], "l": [1, None, 1]}
    )
    result = df.select(pl.col("a").list.slice(offset, length))
    assert_series_equal(
        result.to_series(), pl.Series("a", expected, dtype=pl.List(pl.Int64))
    )


def test_list_slice_broadcast_nulls() -> None:
    df = pl.DataFrame({"o": [1, None, -1], "l": [1, None, 1]})
    a = pl.lit(pl.Series([[1, 2, 3]]))
    result = df.select(
        o=a.list.slice(pl.col("o"), 1),
        l=a.list.slice(1, pl.col("l")),
        ol=a.list.slice(pl.col("o"), pl.col("l")),
    )
    expected = pl.DataFrame(
        {"o": [[2], None, [3]], "l": [[2], [2, 3], [2]], "ol": [[2], None, [3]]}
    )
    assert_frame_equal(result, expected)


def test_list_to_struct_raises_on_str_input() -> None:
    with pytest.raises(TypeError):
        pl.col("x").list.to_struct("A")

    with pytest.raises(TypeError):
        pl.Series(dtype=pl.List(pl.Int8)).list.to_struct("A")

    with pytest.raises(TypeError):
        pl.col("x").arr.to_struct("A")

    with pytest.raises(TypeError):
        pl.Series(dtype=pl.Array(pl.Int8, 1)).arr.to_struct("A")


def test_list_to_struct_outer_nulls_28210() -> None:
    df = pl.DataFrame(
        {
            "list": [[0], [], [None], None],
            "arr": [[0], [0], [None], None],
            "arr0": [[], [], None, None],
        },
        schema={
            "list": pl.List(pl.Int8),
            "arr": pl.Array(pl.Int8, 1),
            "arr0": pl.Array(pl.Int8, 0),
        },
    )

    out = df.select(
        pl.col("list").list.to_struct([""]),
        pl.col("arr").arr.to_struct([""]),
        pl.col("arr0").arr.to_struct([]),
    )

    assert_frame_equal(
        out,
        pl.DataFrame(
            {
                "list": [{"": 0}, {"": None}, {"": None}, None],
                "arr": [{"": 0}, {"": 0}, {"": None}, None],
                "arr0": [{}, {}, None, None],
            },
            schema={
                "list": pl.Struct({"": pl.Int8}),
                "arr": pl.Struct({"": pl.Int8}),
                "arr0": pl.Struct({}),
            },
        ),
    )


def _with_inner_null(s: pl.Series, dtype: PolarsDataType) -> pl.Series:
    return pl.concat([s, pl.Series([[None, None]], dtype=pl.List(dtype))])


@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt8, pl.Float64, pl.Float32])
@pytest.mark.parametrize("op", ["arg_min", "arg_max"])
def test_list_arg_min_max_flat(dtype: PolarsDataType, op: str) -> None:
    rows: list[list[Any] | None] = [[3, 1, 2, 1], [], None, [5], [2, 2, 9, 9], [7, 0]]
    if dtype.is_float():
        rows += [[float("nan"), 1.0, 2.0], [1.0, float("nan"), 0.5, float("nan")]]
        rows += [[float("nan")], [float("nan"), float("nan")]]
    s = pl.Series(rows, dtype=pl.List(dtype))
    expected = getattr(_with_inner_null(s, dtype).list, op)()[: s.len()]
    assert_series_equal(getattr(s.list, op)(), expected)
    assert_series_equal(getattr(s.slice(1, 4).list, op)(), expected.slice(1, 4))
    chunked = pl.concat([s.slice(0, 3), s.slice(3)], rechunk=False)
    assert_series_equal(getattr(chunked.list, op)(), expected)


@pytest.mark.parametrize("op", ["min", "max"])
def test_list_min_max_temporal_flat(op: str) -> None:
    cases: list[tuple[PolarsDataType, Callable[[int], Any]]] = [
        (pl.Date, lambda i: date(2020, 1, 1 + i)),
        (pl.Datetime("ms", "UTC"), lambda i: datetime(2020, 1, 1, i, tzinfo=UTC)),
        (pl.Duration("us"), lambda i: timedelta(seconds=i)),
        (pl.Time, lambda i: time(i, 0)),
    ]
    for dtype, f in cases:
        rows: list[list[Any] | None] = [[f(3), f(1), f(2)], [], None, [f(5)]]
        s = pl.Series(rows, dtype=pl.List(dtype))
        expected = [(min(r) if op == "min" else max(r)) if r else None for r in rows]
        out = getattr(s.list, op)()
        assert out.dtype == dtype
        assert out.to_list() == expected
        assert getattr(s.slice(1).list, op)().to_list() == expected[1:]


def test_list_drop_nulls_no_inner_nulls() -> None:
    s = pl.Series([[1, 2], [], None, [3]])
    assert s.list.drop_nulls().to_list() == [[1, 2], [], None, [3]]
    s = pl.Series([[1, None], [], None, [None, 3]])
    assert s.list.drop_nulls().to_list() == [[1], [], None, [3]]
    assert s.slice(1).list.drop_nulls().to_list() == [[], None, [3]]


def test_concat_list_all_null_list_eval_scalar_31086() -> None:
    df = pl.DataFrame(
        {
            "a": [[1], [2]],
            "b": pl.Series([None, None], dtype=pl.List(pl.Int64)),
        }
    )
    out = df.select(
        pl.concat_list("a", pl.col("b").list.eval(pl.element()))
    ).to_series()
    assert_series_equal(out, pl.Series("a", [None, None], dtype=pl.List(pl.Int64)))


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pl.Int8, [1, -2, 3]),
        (pl.Int64, [1, -2, 3]),
        (pl.UInt32, [1, 2, 3]),
        (pl.Int128, [1, -(2**100), 3]),
        (pl.Float32, [1.5, -2.5, 3.5]),
        (pl.Float64, [1.5, float("nan"), 3.5]),
        (pl.Boolean, [True, False, True]),
        (pl.Decimal(10, 2), [Decimal("1.23"), Decimal("-4.56"), Decimal("7.89")]),
        (pl.Date, [date(2020, 1, 1), date(1970, 1, 2), date(2030, 12, 31)]),
        (pl.Datetime("us", "UTC"), [datetime(2020, 1, 1, tzinfo=UTC)] * 3),
        (pl.Duration("ms"), [timedelta(seconds=1), timedelta(0), timedelta(days=-1)]),
        (pl.Time, [time(1), time(2, 30), time(23, 59)]),
        (pl.Categorical, ["a", "b", "a"]),
        (pl.Enum(["x", "y", "z"]), ["z", "x", "y"]),
        (pl.String, ["", "a string longer than twelve bytes", "short"]),
        (pl.Binary, [b"", b"bytes longer than twelve bytes", b"short"]),
        (pl.Null, [None, None, None]),
        (pl.List(pl.Int64), [[1, None], [], None]),
        (pl.List(pl.String), [["x"], [None, "a string longer than twelve"], []]),
        (pl.Array(pl.Int64, 2), [[1, 2], [None, 4], [5, 6]]),
        (pl.Array(pl.Int64, 0), [[], [], []]),
        (
            pl.Struct({"a": pl.Int64, "b": pl.String, "c": pl.Categorical}),
            [
                {"a": 1, "b": "a string longer than twelve", "c": "p"},
                {"a": None, "b": None, "c": None},
                {"a": 3, "b": "s", "c": "q"},
            ],
        ),
        (
            pl.Struct({"l": pl.List(pl.Boolean)}),
            [{"l": [True]}, {"l": None}, {"l": []}],
        ),
    ],
)
def test_list_apply_children(dtype: PolarsDataType, values: list[Any]) -> None:
    a, b, c = values
    # Null and empty rows before, between and after the first two non-empty lists.
    rows: list[list[Any] | None] = [None, [], [a, None, b], [], None, [c], None]
    s = pl.Series("x", rows, dtype=pl.List(dtype))

    assert_series_equal(s.list.gather_every(1), s)
    assert_series_equal(s.list.shift(0), s)
    expected = pl.Series(
        "x", [None, [], [a, b], [], None, [c], None], dtype=pl.List(dtype)
    )
    assert_series_equal(s.list.gather_every(2), expected)


@pytest.mark.parametrize(
    "rows",
    [
        [None, None],
        [[], None, []],
        [None, [], [1, 2], [], None],
        [[1], [2, 3], [4, 5, 6]],
        [],
    ],
)
def test_list_apply_children_edge_cases(rows: list[list[int] | None]) -> None:
    s = pl.Series("x", rows, dtype=pl.List(pl.Int64))
    assert_series_equal(s.list.gather_every(1), s)
    assert_series_equal(s.list.shift(0), s)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pl.Int64, [1, 2, 3]),
        (pl.Boolean, [True, False, True]),
        (pl.List(pl.Int64), [[1, 2], [], [3]]),
    ],
)
def test_list_apply_single_non_empty_child_is_not_copied(
    dtype: PolarsDataType, values: list[Any]
) -> None:
    s = pl.Series([None, [], values, [], None], dtype=pl.List(dtype))
    out = s.list.shift(0)
    assert_series_equal(out, s)

    def leaf_values(s: pl.Series) -> Any:
        arr: Any = s.to_arrow(compat_level=pl.CompatLevel.newest())
        while arr.type.num_fields == 1:
            arr = arr.values
        return arr

    # Both arrays stay alive, so that an address cannot be reused.
    src, dst = leaf_values(s), leaf_values(out)
    assert src.buffers()[1].address == dst.buffers()[1].address


def test_list_sample_error_in_later_row() -> None:
    s = pl.Series([[1, 2, 3], [4, 5, 6], [7]])
    with pytest.raises(ShapeError, match="cannot take a larger sample"):
        s.list.sample(n=2)


def _leaf(s: pl.Series, path: list[str]) -> Any:
    """Follow `path` ("[]" for list values, else a field) in the Arrow export."""
    arr: Any = s.to_arrow(compat_level=pl.CompatLevel.newest())
    for step in path:
        arr = arr.values if step == "[]" else arr.field(step)
    return arr


def test_list_apply_single_non_empty_nested_values_not_copied() -> None:
    s = pl.Series([[[0], []], [[1], [10, 11, 12]]], dtype=pl.List(pl.List(pl.Int64)))
    out = s.list.gather_every(1, offset=1)
    assert_series_equal(out, pl.Series([[[]], [[10, 11, 12]]], dtype=s.dtype))

    # Both arrays stay alive, so that an address cannot be reused.
    src, dst = _leaf(s, ["[]", "[]"]), _leaf(out, ["[]", "[]"])
    src_address = src.buffers()[1].address + 8 * src.offset
    dst_address = dst.buffers()[1].address + 8 * dst.offset
    # The selected values start two integers into the input's.
    assert dst_address == src_address + 2 * 8


@pytest.mark.parametrize(
    ("rows", "dtype", "shared"),
    [
        # Empty spans before and after the only non-empty one.
        (
            [[[0], [], []], [[1], [], [10, 11]], [[2], []], None, [[3]]],
            pl.List(pl.List(pl.Int64)),
            {("[]", "[]"): True},
        ),
        # The only non-empty span comes first.
        (
            [[[0], [10, 11]], [[1], []], [[2], []]],
            pl.List(pl.List(pl.Int64)),
            {("[]", "[]"): True},
        ),
        # Several non-empty spans, separated by empty and null rows.
        (
            [[[0], [10]], [[1], []], None, [[2], [None]], [[3], [11]]],
            pl.List(pl.List(pl.Int64)),
            {("[]", "[]"): False},
        ),
        # All inner lists empty.
        ([[[0], []], [[1], []]], pl.List(pl.List(pl.Int64)), {}),
        # Null integers in the shared span.
        (
            [[[0], []], [[1], [None, 10, None]]],
            pl.List(pl.List(pl.Int64)),
            {("[]", "[]"): True},
        ),
        # Three levels of lists.
        (
            [[[[0]], [[]]], [[[1]], [[], [10, 11]]]],
            pl.List(pl.List(pl.List(pl.Int64))),
            {("[]", "[]", "[]"): True},
        ),
        # A whole intermediate list, offsets included, with a null list in it.
        (
            [[[[0]], []], [[[1]], [[10, 11], None, [], [None, 12]]]],
            pl.List(pl.List(pl.List(pl.Int64))),
            {("[]", "[]"): True, ("[]", "[]", "[]"): True},
        ),
        # A list in a struct, next to a list field that has two non-empty spans.
        (
            [
                [{"l": [0], "m": [0]}, {"l": [], "m": [20]}],
                [{"l": [1], "m": [1]}, {"l": [10, 11], "m": [21]}],
            ],
            pl.List(pl.Struct({"l": pl.List(pl.Int64), "m": pl.List(pl.Int64)})),
            {("[]", "l", "[]"): True, ("[]", "m", "[]"): False},
        ),
        # A list in a fixed-size array.
        (
            [[[[0], [0]], [[], []]], [[[1], [1]], [[10, 11], []]]],
            pl.List(pl.Array(pl.List(pl.Int64), 2)),
            {("[]", "[]", "[]"): True},
        ),
        # Lists behind a struct, a list and a fixed-size array.
        (
            [
                [{"id": 0, "data": [[[0], [0]]]}, {"id": 1, "data": [[[], []]]}],
                [{"id": 2, "data": [[[1], [1]]]}, {"id": 3, "data": [[[10, 11], []]]}],
            ],
            pl.List(
                pl.Struct(
                    {"id": pl.Int64, "data": pl.List(pl.Array(pl.List(pl.Int64), 2))}
                )
            ),
            {("[]", "id"): False, ("[]", "data", "[]", "[]", "[]"): True},
        ),
        # Boolean values.
        (
            [[[True], []], [[False], [True, False, True]]],
            pl.List(pl.List(pl.Boolean)),
            {("[]", "[]"): True},
        ),
    ],
)
@pytest.mark.parametrize("sliced", [False, True])
def test_list_apply_nested_values_shared(
    rows: list[Any],
    dtype: PolarsDataType,
    shared: dict[tuple[str, ...], bool],
    sliced: bool,
) -> None:
    s = pl.Series(rows, dtype=dtype)
    if sliced:
        # Non-zero offsets at every level.
        s = pl.Series([rows[0], *rows], dtype=dtype).slice(1)
    out = s.list.gather_every(1, offset=1)
    expected = pl.Series([None if r is None else r[1:] for r in rows], dtype=dtype)
    assert_series_equal(out, expected)

    for path, is_shared in shared.items():
        src, dst = _leaf(s, list(path)), _leaf(out, list(path))
        src_buf, dst_buf = src.buffers()[1], dst.buffers()[1]
        in_src = src_buf.address <= dst_buf.address < src_buf.address + src_buf.size
        assert in_src == is_shared, path
