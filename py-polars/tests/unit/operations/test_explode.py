from __future__ import annotations

import io
import os
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pytest
from hypothesis import given

import polars as pl
import polars.selectors as cs
from polars.exceptions import ShapeError
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import series

if TYPE_CHECKING:
    from tests.conftest import PlMonkeyPatch


def test_explode_multiple() -> None:
    df = pl.DataFrame({"a": [[1, 2], [3, 4]], "b": [[5, 6], [7, 8]]})

    expected = pl.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    assert_frame_equal(df.explode(cs.all()), expected)
    assert_frame_equal(df.explode(["a", "b"]), expected)
    assert_frame_equal(df.explode("a", "b"), expected)


def test_group_by_flatten_list() -> None:
    df = pl.DataFrame({"group": ["a", "b", "b"], "values": [[1, 2], [2, 3], [4]]})
    result = df.group_by("group", maintain_order=True).agg(
        pl.col("values").list.explode(keep_nulls=False)
    )

    expected = pl.DataFrame({"group": ["a", "b"], "values": [[1, 2], [2, 3, 4]]})
    assert_frame_equal(result, expected)


def test_explode_empty_df_3402() -> None:
    df = pl.DataFrame({"a": pa.array([], type=pa.large_list(pa.int32()))})
    assert df.explode("a", empty_as_null=True).dtypes == [pl.Int32]


def test_explode_empty_df_3460() -> None:
    df = pl.DataFrame({"a": pa.array([[]], type=pa.large_list(pa.int32()))})
    assert df.explode("a", empty_as_null=True).dtypes == [pl.Int32]


def test_explode_empty_df_3902() -> None:
    df = pl.DataFrame(
        {
            "first": [1, 2, 3, 4, 5],
            "second": [["a"], [], ["b", "c"], [], ["d", "f", "g"]],
        }
    )
    expected = pl.DataFrame(
        {
            "first": [1, 2, 3, 3, 4, 5, 5, 5],
            "second": ["a", None, "b", "c", None, "d", "f", "g"],
        }
    )
    assert_frame_equal(df.explode("second", empty_as_null=True), expected)


def test_explode_empty_list_4003() -> None:
    df = pl.DataFrame(
        [
            {"id": 1, "nested": []},
            {"id": 2, "nested": [1]},
            {"id": 3, "nested": [2]},
        ]
    )
    assert df.explode("nested", empty_as_null=True).to_dict(as_series=False) == {
        "id": [1, 2, 3],
        "nested": [None, 1, 2],
    }


def test_explode_empty_list_4107() -> None:
    df = pl.DataFrame({"b": [[1], [2], []] * 2}).with_row_index()

    assert_frame_equal(
        df.explode(["b"], empty_as_null=True),
        df.explode(["b"], empty_as_null=True).drop("index").with_row_index(),
    )


def test_explode_correct_for_slice() -> None:
    df = pl.DataFrame({"b": [[1, 1], [2, 2], [3, 3], [4, 4]]})
    assert df.slice(2, 2).explode(["b"])["b"].to_list() == [3, 3, 4, 4]

    df = (
        (
            pl.DataFrame({"group": pl.arange(0, 5, eager=True)}).join(
                pl.DataFrame(
                    {
                        "b": [[1, 2, 3], [2, 3], [4], [1, 2, 3], [0]],
                    }
                ),
                how="cross",
            )
        )
        .sort("group", maintain_order=True)
        .with_row_index()
    )
    expected = pl.DataFrame(
        {
            "index": [0, 0, 0, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 6, 7, 8, 8, 8, 9],
            "group": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "b": [1, 2, 3, 2, 3, 4, 1, 2, 3, 0, 1, 2, 3, 2, 3, 4, 1, 2, 3, 0],
        },
        schema_overrides={"index": pl.get_index_type()},
    )
    assert_frame_equal(df.slice(0, 10).explode(["b"]), expected)


def test_sliced_null_explode() -> None:
    s = pl.Series("", [[1], [2], [3], [4], [], [6]])
    assert s.slice(2, 4).list.explode(empty_as_null=True).to_list() == [3, 4, None, 6]
    assert s.slice(2, 2).list.explode(empty_as_null=True).to_list() == [3, 4]
    assert pl.Series("", [[1], [2], None, [4], [], [6]]).slice(2, 4).list.explode(
        empty_as_null=True
    ).to_list() == [None, 4, None, 6]

    s = pl.Series("", [["a"], ["b"], ["c"], ["d"], [], ["e"]])
    assert s.slice(2, 4).list.explode(empty_as_null=True).to_list() == [
        "c",
        "d",
        None,
        "e",
    ]
    assert s.slice(2, 2).list.explode(empty_as_null=True).to_list() == ["c", "d"]
    assert pl.Series("", [["a"], ["b"], None, ["d"], [], ["e"]]).slice(
        2, 4
    ).list.explode(empty_as_null=True).to_list() == [None, "d", None, "e"]

    s = pl.Series("", [[False], [False], [True], [False], [], [True]])
    assert s.slice(2, 2).list.explode(empty_as_null=True).to_list() == [True, False]
    assert s.slice(2, 4).list.explode(empty_as_null=True).to_list() == [
        True,
        False,
        None,
        True,
    ]


@pytest.mark.parametrize("maintain_order", [False, True])
def test_explode_in_agg_context(maintain_order: bool) -> None:
    df = pl.DataFrame(
        {"idxs": [[0], [1], [0, 2]], "array": [[0.0, 3.5], [4.6, 0.0], [0.0, 7.8, 0.0]]}
    )

    assert_frame_equal(
        df.with_row_index()
        .explode("idxs")
        .group_by("index", maintain_order=maintain_order)
        .agg(pl.col("array").list.explode(keep_nulls=False)),
        pl.DataFrame(
            {
                "index": [0, 1, 2],
                "array": [[0.0, 3.5], [4.6, 0.0], [0.0, 7.8, 0.0, 0.0, 7.8, 0.0]],
            },
            schema_overrides={"index": pl.get_index_type()},
        ),
        check_row_order=maintain_order,
    )


def test_explode_inner_lists_3985() -> None:
    df = pl.DataFrame(
        data={"id": [1, 1, 1], "categories": [["a"], ["b"], ["a", "c"]]}
    ).lazy()

    assert (
        df.group_by("id")
        .agg(pl.col("categories"))
        .with_columns(
            pl.col("categories").list.eval(
                pl.element().list.explode(empty_as_null=False)
            )
        )
    ).collect().to_dict(as_series=False) == {
        "id": [1],
        "categories": [["a", "b", "a", "c"]],
    }


def test_list_struct_explode_6905() -> None:
    assert pl.DataFrame(
        {
            "group": [
                [],
                [
                    {"params": [1]},
                    {"params": []},
                ],
            ]
        },
        schema={"group": pl.List(pl.Struct([pl.Field("params", pl.List(pl.Int32))]))},
    )["group"].list.explode(empty_as_null=True).to_list() == [
        None,
        {"params": [1]},
        {"params": []},
    ]


def test_explode_binary() -> None:
    assert pl.Series([[1, 2], [3]]).cast(pl.List(pl.Binary)).list.explode(
        empty_as_null=False
    ).to_list() == [
        b"1",
        b"2",
        b"3",
    ]


def test_explode_null_list() -> None:
    assert pl.Series([["a"], None], dtype=pl.List(pl.String))[
        1:2
    ].list.min().to_list() == [None]


def test_explode_invalid_element_count() -> None:
    df = pl.DataFrame(
        {
            "col1": [["X", "Y", "Z"], ["F", "G"], ["P"]],
            "col2": [["A", "B", "C"], ["C"], ["D", "E"]],
        }
    ).with_row_index()
    with pytest.raises(
        ShapeError, match=r"exploded columns must have matching element counts"
    ):
        df.explode(["col1", "col2"])


def test_logical_explode() -> None:
    out = (
        pl.DataFrame(
            {"cats": ["Value1", "Value2", "Value1"]},
            schema_overrides={"cats": pl.Categorical},
        )
        .group_by(1)
        .agg(pl.struct("cats"))
        .explode("cats")
        .unnest("cats")
    )
    assert out["cats"].dtype == pl.Categorical
    assert out["cats"].to_list() == ["Value1", "Value2", "Value1"]


def test_explode_inner_null() -> None:
    expected = pl.DataFrame({"A": [None, None]}, schema={"A": pl.Null})
    out = pl.DataFrame({"A": [[], []]}, schema={"A": pl.List(pl.Null)}).explode(
        "A", empty_as_null=True
    )
    assert_frame_equal(out, expected)


def test_explode_array() -> None:
    df = pl.LazyFrame(
        {"a": [[1, 2], [2, 3]], "b": [1, 2]},
        schema_overrides={"a": pl.Array(pl.Int64, 2)},
    )
    expected = pl.DataFrame({"a": [1, 2, 2, 3], "b": [1, 1, 2, 2]})
    for ex in ("a", ~cs.integer()):
        out = df.explode(ex).collect()
        assert_frame_equal(out, expected)


def test_string_list_agg_explode() -> None:
    df = pl.DataFrame({"a": [[None], ["b"]]})

    df = df.select(
        pl.col("a").list.eval(pl.element().filter(pl.element().is_not_null()))
    )
    assert not df["a"].flags["FAST_EXPLODE"]

    df2 = pl.DataFrame({"a": [[], ["b"]]})

    assert_frame_equal(df, df2)
    assert_frame_equal(
        df.explode("a", empty_as_null=True), df2.explode("a", empty_as_null=True)
    )


def test_explode_null_struct() -> None:
    df = [
        {"col1": None},
        {
            "col1": [
                {"field1": None, "field2": None, "field3": None},
                {"field1": None, "field2": "some", "field3": "value"},
            ]
        },
    ]

    assert pl.DataFrame(df).explode("col1", empty_as_null=True).to_dict(
        as_series=False
    ) == {
        "col1": [
            None,
            {"field1": None, "field2": None, "field3": None},
            {"field1": None, "field2": "some", "field3": "value"},
        ]
    }


def test_df_explode_with_array() -> None:
    df = pl.DataFrame(
        {
            "arr": [["a", "b"], ["c", None], None, ["d", "e"]],
            "list": [[1, 2], [3], [4, None], None],
            "val": ["x", "y", "z", "q"],
        },
        schema={
            "arr": pl.Array(pl.String, 2),
            "list": pl.List(pl.Int64),
            "val": pl.String,
        },
    )

    expected_by_arr = pl.DataFrame(
        {
            "arr": ["a", "b", "c", None, None, "d", "e"],
            "list": [[1, 2], [1, 2], [3], [3], [4, None], None, None],
            "val": ["x", "x", "y", "y", "z", "q", "q"],
        }
    )
    assert_frame_equal(df.explode("arr", empty_as_null=True), expected_by_arr)

    expected_by_list = pl.DataFrame(
        {
            "arr": [["a", "b"], ["a", "b"], ["c", None], None, None, ["d", "e"]],
            "list": [1, 2, 3, 4, None, None],
            "val": ["x", "x", "y", "z", "z", "q"],
        },
        schema={
            "arr": pl.Array(pl.String, 2),
            "list": pl.Int64,
            "val": pl.String,
        },
    )
    assert_frame_equal(df.explode("list", empty_as_null=True), expected_by_list)

    df = pl.DataFrame(
        {
            "arr": [["a", "b"], ["c", None], None, ["d", "e"]],
            "list": [[1, 2], [3, 4], None, [5, None]],
            "val": [None, 1, 2, None],
        },
        schema={
            "arr": pl.Array(pl.String, 2),
            "list": pl.List(pl.Int64),
            "val": pl.Int64,
        },
    )
    expected_by_arr_and_list = pl.DataFrame(
        {
            "arr": ["a", "b", "c", None, None, "d", "e"],
            "list": [1, 2, 3, 4, None, 5, None],
            "val": [None, None, 1, 1, 2, None, None],
        },
        schema={
            "arr": pl.String,
            "list": pl.Int64,
            "val": pl.Int64,
        },
    )
    assert_frame_equal(
        df.explode("arr", "list", empty_as_null=True), expected_by_arr_and_list
    )


def test_explode_nullable_list() -> None:
    df = pl.DataFrame({"layout1": [None, [1, 2]], "b": [False, True]}).with_columns(
        layout2=pl.when(pl.col("b")).then([1, 2]),
    )

    explode_df = df.explode("layout1", "layout2", empty_as_null=True)
    expected_df = pl.DataFrame(
        {
            "layout1": [None, 1, 2],
            "b": [False, True, True],
            "layout2": [None, 1, 2],
        }
    )
    assert_frame_equal(explode_df, expected_df)

    explode_expr = df.select(
        pl.col("layout1").explode(empty_as_null=True),
        pl.col("layout2").explode(empty_as_null=True),
    )
    expected_df = pl.DataFrame(
        {
            "layout1": [None, 1, 2],
            "layout2": [None, 1, 2],
        }
    )
    assert_frame_equal(explode_expr, expected_df)


def test_group_by_flatten_string() -> None:
    df = pl.DataFrame({"group": ["a", "b", "b"], "values": ["foo", "bar", "baz"]})

    result = df.group_by("group", maintain_order=True).agg(
        pl.col("values").str.split("").explode(empty_as_null=False)
    )

    expected = pl.DataFrame(
        {
            "group": ["a", "b"],
            "values": [["f", "o", "o"], ["b", "a", "r", "b", "a", "z"]],
        }
    )
    assert_frame_equal(result, expected)


def test_fast_explode_merge_right_16923() -> None:
    df = pl.concat(
        [
            pl.DataFrame({"foo": [["a", "b"], ["c"]]}),
            pl.DataFrame({"foo": [None]}, schema={"foo": pl.List(pl.Utf8)}),
        ],
        how="diagonal",
        rechunk=True,
    ).explode("foo", empty_as_null=True)

    assert df.height == 4


def test_fast_explode_merge_left_16923() -> None:
    df = pl.concat(
        [
            pl.DataFrame({"foo": [None]}, schema={"foo": pl.List(pl.Utf8)}),
            pl.DataFrame({"foo": [["a", "b"], ["c"]]}),
        ],
        how="diagonal",
        rechunk=True,
    ).explode("foo", empty_as_null=True)

    assert df.height == 4


def test_undefined_col_15852() -> None:
    lf = pl.LazyFrame({"foo": [1]})

    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        lf.explode("bar").join(lf, on="foo").collect()


def test_explode_17648() -> None:
    df = pl.DataFrame({"a": [[1, 3], [2, 6, 7], [3, 9, 2], [4], [5, 1, 2, 3, 4]]})
    assert (
        df.slice(1, 2)
        .with_columns(pl.int_ranges(pl.col("a").list.len()).alias("count"))
        .explode("a", "count")
    ).to_dict(as_series=False) == {"a": [2, 6, 7, 3, 9, 2], "count": [0, 1, 2, 0, 1, 2]}


def test_explode_struct_nulls() -> None:
    df = pl.DataFrame({"A": [[{"B": 1}], [None], []]})
    assert df.explode("A", empty_as_null=True).to_dict(as_series=False) == {
        "A": [{"B": 1}, None, None]
    }


def test_explode_basic() -> None:
    s = pl.Series

    assert_series_equal(
        s([[1, 2, 3]]).explode(empty_as_null=True), pl.Series([1, 2, 3])
    )
    assert_series_equal(
        s([[1, 2, 3], None]).explode(empty_as_null=True), pl.Series([1, 2, 3, None])
    )
    assert_series_equal(
        s([[1, 2, 3], []]).explode(empty_as_null=True), pl.Series([1, 2, 3, None])
    )
    masked = (
        s([[1, 2, 3], [1, 2], [1, 2]])
        .to_frame()
        .select(pl.when(pl.Series([True, False, True])).then(pl.col("")))
        .to_series()
    )
    assert_series_equal(
        masked.explode(empty_as_null=True), pl.Series([1, 2, 3, None, 1, 2])
    )
    masked = (
        s([[1, 2, 3], [], [1, 2]])
        .to_frame()
        .select(pl.when(pl.Series([True, False, True])).then(pl.col("")))
        .to_series()
    )
    assert_series_equal(
        masked.explode(empty_as_null=True), pl.Series([1, 2, 3, None, 1, 2])
    )

    assert_series_equal(
        s([[1, 2, 3]]).explode(empty_as_null=False, keep_nulls=False),
        pl.Series([1, 2, 3]),
    )

    assert_series_equal(
        s([[1, 2, 3], None]).explode(empty_as_null=True), pl.Series([1, 2, 3, None])
    )
    assert_series_equal(
        s([[1, 2, 3], None]).explode(keep_nulls=False, empty_as_null=True),
        pl.Series([1, 2, 3]),
    )
    assert_series_equal(
        s([[1, 2, 3], [None]]).explode(keep_nulls=False, empty_as_null=True),
        pl.Series([1, 2, 3, None]),
    )

    assert_series_equal(
        s([[1, 2, 3], []]).explode(empty_as_null=True), pl.Series([1, 2, 3, None])
    )
    assert_series_equal(
        s([[1, 2, 3], []]).explode(empty_as_null=False), pl.Series([1, 2, 3])
    )
    assert_series_equal(
        s([[1, 2, 3], [None]]).explode(empty_as_null=False), pl.Series([1, 2, 3, None])
    )


@pytest.mark.slow
@given(s=series(min_size=1))
@pytest.mark.parametrize("empty_as_null", [False, True])
@pytest.mark.parametrize("keep_nulls", [False, True])
def test_explode_parametric(
    s: pl.Series, empty_as_null: bool, keep_nulls: bool
) -> None:
    a = {"empty_as_null": empty_as_null, "keep_nulls": keep_nulls}
    si = s.implode()

    empty_list_item = s.clear(1) if empty_as_null else s.clear()
    null_list_item = s.clear(1) if keep_nulls else s.clear()

    assert_series_equal(si.explode(**a), s)
    assert_series_equal(s.clear().implode().explode(**a), empty_list_item)
    assert_series_equal(si.clear(1).explode(**a), null_list_item)

    assert_series_equal(
        pl.concat([si, s.clear().implode(), si]).explode(**a),
        pl.concat([s, empty_list_item, s]),
    )
    assert_series_equal(
        pl.concat([si, si.clear(1), si]).explode(**a), pl.concat([s, null_list_item, s])
    )

    for mask in [
        (False, False, False),
        (True, False, True),
        (False, False, True),
        (True, False, False),
        (False, True, False),
    ]:
        masked = (
            pl.concat([si, si, si])
            .to_frame()
            .select(pl.when(pl.Series(mask)).then(pl.col(s.name)).alias(s.name))
            .to_series()
        )
        assert_series_equal(
            masked.explode(**a), pl.concat([s if m else null_list_item for m in mask])
        )

    for size in [2, 3, 7, 15]:
        assert_series_equal(pl.concat([si] * size).explode(**a), pl.concat([s] * size))

        assert_series_equal(
            pl.concat([s.clear().implode()] + [si] * size).explode(**a),
            pl.concat([empty_list_item] + [s] * size),
        )
        assert_series_equal(
            pl.concat([si] * size + [s.clear().implode()]).explode(**a),
            pl.concat([s] * size + [empty_list_item]),
        )

        assert_series_equal(
            pl.concat([si.clear(1)] + [si] * size).explode(**a),
            pl.concat([null_list_item] + [s] * size),
        )
        assert_series_equal(
            pl.concat([si] * size + [si.clear(1)]).explode(**a),
            pl.concat([s] * size + [null_list_item]),
        )


def test_explode_array_parameters() -> None:
    s = pl.Series("a", [[1, 2, 3], [4, 5, 6], [7, 8, 9]], pl.Array(pl.Int64, 3))
    assert_series_equal(
        s.explode(empty_as_null=True), pl.Series("a", list(range(1, 10)), pl.Int64)
    )

    s = pl.Series("a", [[1, 2, 3], [4, 5, 6], None], pl.Array(pl.Int64, 3))
    assert_series_equal(
        s.explode(empty_as_null=True),
        pl.Series("a", list(range(1, 7)) + [None], pl.Int64),
    )
    assert_series_equal(
        s.explode(keep_nulls=False, empty_as_null=True),
        pl.Series("a", list(range(1, 7)), pl.Int64),
    )

    s = pl.Series("a", [[], [], None], pl.Array(pl.Int64, 0))
    assert_series_equal(
        s.explode(empty_as_null=True), pl.Series("a", [None] * 3, pl.Int64)
    )
    assert_series_equal(
        s.explode(keep_nulls=False, empty_as_null=True),
        pl.Series("a", [None] * 2, pl.Int64),
    )
    assert_series_equal(
        s.explode(empty_as_null=False), pl.Series("a", [None], pl.Int64)
    )
    assert_series_equal(
        s.explode(empty_as_null=False, keep_nulls=False), pl.Series("a", [], pl.Int64)
    )


def test_explode_params() -> None:
    df = pl.DataFrame({"a": [[1, 2, 3], None, [4, 5, 6], []], "b": [1, 2, 3, 4]})

    assert_frame_equal(
        df.explode("a", empty_as_null=True),
        pl.DataFrame(
            {"a": [1, 2, 3, None, 4, 5, 6, None], "b": [1, 1, 1, 2, 3, 3, 3, 4]}
        ),
    )
    assert_frame_equal(
        df.explode("a", empty_as_null=False),
        pl.DataFrame({"a": [1, 2, 3, None, 4, 5, 6], "b": [1, 1, 1, 2, 3, 3, 3]}),
    )
    assert_frame_equal(
        df.explode("a", empty_as_null=True, keep_nulls=False),
        pl.DataFrame({"a": [1, 2, 3, 4, 5, 6, None], "b": [1, 1, 1, 3, 3, 3, 4]}),
    )
    assert_frame_equal(
        df.explode("a", empty_as_null=False, keep_nulls=False),
        pl.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [1, 1, 1, 3, 3, 3]}),
    )


def _explode_rows(
    rows: list[Any], *, empty_as_null: bool, keep_nulls: bool
) -> list[Any]:
    out: list[Any] = []
    for r in rows:
        if r is None:
            out += [None] if keep_nulls else []
        elif len(r) == 0:
            out += [None] if empty_as_null else []
        else:
            out += list(r)
    return out


EXPLODE_AGG_DATA = [
    ([[1, None], None, [], [2, 3], None, [4], [], [5, 6]], pl.List(pl.Int64)),
    ([["a"], None, [], ["b", None], None, ["c"], [], ["d", "e"]], pl.List(pl.String)),
    (
        [[[1]], None, [], [[2], None], None, [[]], [], [[3, 4]]],
        pl.List(pl.List(pl.Int64)),
    ),
    (
        [[1, 2], None, [3, None], [4, 5], None, [6, 7], [8, 9], [0, 0]],
        pl.Array(pl.Int64, 2),
    ),
    # Logical inner dtypes must keep their physical representation.
    (
        [["x"], None, [], ["y", None], None, ["x"], [], ["z", "y"]],
        pl.List(pl.Categorical),
    ),
    (
        [["x"], None, [], ["y", None], None, ["x"], [], ["z", "y"]],
        pl.List(pl.Enum(["x", "y", "z"])),
    ),
    (
        [
            [datetime(2020, 1, 1)],
            None,
            [],
            [datetime(2021, 2, 3), None],
            None,
            [datetime(1999, 12, 31)],
            [],
            [datetime(2000, 1, 1)],
        ],
        pl.List(pl.Datetime("us")),
    ),
    (
        [
            [Decimal("1.25")],
            None,
            [],
            [Decimal("-2.50"), None],
            None,
            [Decimal("0.01")],
            [],
            [Decimal("3.00")],
        ],
        pl.List(pl.Decimal(10, 2)),
    ),
    (
        [[{"x": 1}], None, [], [{"x": None}, None], None, [{"x": 2}], [], [{"x": 3}]],
        pl.List(pl.Struct({"x": pl.Int64})),
    ),
]
EXPLODE_AGG_KEYS = [0, 1, 0, 2, 1, 0, 2, 3]


@pytest.mark.parametrize("empty_as_null", [False, True])
@pytest.mark.parametrize("keep_nulls", [False, True])
@pytest.mark.parametrize("sort_first", [False, True])
@pytest.mark.parametrize(("data", "dtype"), EXPLODE_AGG_DATA)
def test_explode_agg_29993(
    data: list[Any],
    dtype: pl.DataType,
    empty_as_null: bool,
    keep_nulls: bool,
    sort_first: bool,
) -> None:
    opts = {"empty_as_null": empty_as_null, "keep_nulls": keep_nulls}
    df = pl.DataFrame({"k": EXPLODE_AGG_KEYS, "a": pl.Series(data, dtype=dtype)})
    if sort_first:
        # Sorted keys give slice groups.
        df = df.sort("k", maintain_order=True)

    groups: dict[int, list[Any]] = {}
    for k, d in zip(EXPLODE_AGG_KEYS, data, strict=True):
        groups.setdefault(k, []).append(d)
    keys = sorted(groups)

    out = (
        df.group_by("k")
        .agg(
            plain=pl.col("a").explode(**opts),
            first=pl.col("a").first().explode(**opts),
            empty=pl.col("a").filter(pl.col("k") < 0).explode(**opts),
        )
        .sort("k")
    )
    assert out["plain"].to_list() == [_explode_rows(groups[k], **opts) for k in keys]
    assert out["first"].to_list() == [
        _explode_rows(groups[k][:1], **opts) for k in keys
    ]
    assert out["empty"].to_list() == [[] for _ in keys]

    # Overlapping groups.
    out = (
        df.with_row_index()
        .rolling("index", period="3i")
        .agg(pl.col("a").explode(**opts))
    )
    rows = df["a"].to_list()
    assert out["a"].to_list() == [
        _explode_rows(rows[max(0, i - 2) : i + 1], **opts) for i in range(len(rows))
    ]


def test_explode_agg_literal_29993() -> None:
    df = pl.DataFrame({"k": [1, 2, 1]})
    out = df.group_by("k").agg(pl.lit([1, 2]).explode()).sort("k")
    assert out["literal"].to_list() == [[1, 2], [1, 2]]


def test_explode_agg_chained_29993() -> None:
    df = pl.DataFrame(
        {
            "k": [0, 1, 0, 1, 0],
            "a": [["x", None], ["y"], None, [], ["x", "z"]],
        }
    )
    out = (
        df.group_by("k")
        .agg(pl.col("a").explode().drop_nulls().unique().sort())
        .sort("k")
    )
    assert out["a"].to_list() == [["x", "z"], ["y"]]


def test_list_agg_explode_30023() -> None:
    s = pl.Series([[[]], [[1, 2]], [None, [3]]], dtype=pl.List(pl.List(pl.Int64)))
    expected = [[], [1, 2], [None, 3]]
    assert s.list.agg(pl.element().explode()).to_list() == expected
    assert s.list.eval(pl.element().explode()).to_list() == expected


def _via_arrow_table(s: pl.Series) -> pl.Series:
    # Builds the list from Arrow arrays, as a Parquet read does.
    df = pl.from_arrow(pa.table({s.name: s.to_arrow()}))
    assert isinstance(df, pl.DataFrame)
    return df.to_series()


@pytest.mark.parametrize("empty_as_null", [False, True])
@pytest.mark.parametrize("keep_nulls", [False, True])
@pytest.mark.parametrize(
    ("rows", "dtype"),
    [
        ([[1, 2], [3], [4, 5, 6]], pl.List(pl.Int64)),
        ([[1, 2], [], [3]], pl.List(pl.Int64)),
        ([[1, 2], None, [3]], pl.List(pl.Int64)),
        (
            [[{"x": 1}, {"x": 2}], [{"x": 3}], [{"x": None}]],
            pl.List(pl.Struct({"x": pl.Int64})),
        ),
        (
            [[{"x": 1}], [], None, [{"x": 2}]],
            pl.List(pl.Struct({"x": pl.Int64})),
        ),
        ([[[1], [2, 3]], [[4]], [[]]], pl.List(pl.List(pl.Int64))),
    ],
)
def test_explode_list_from_arrow_30175(
    rows: list[Any], dtype: pl.DataType, *, empty_as_null: bool, keep_nulls: bool
) -> None:
    s = _via_arrow_table(pl.Series("a", rows, dtype=dtype))
    opts = {"empty_as_null": empty_as_null, "keep_nulls": keep_nulls}
    for offset in range(len(rows)):
        out = s.slice(offset).explode(**opts)
        assert out.to_list() == _explode_rows(rows[offset:], **opts)


@pytest.mark.parametrize("keep_nulls", [False, True])
def test_explode_list_from_arrow_masked_null_row_30175(*, keep_nulls: bool) -> None:
    # The null row still covers the value 3, which must not be exploded.
    arr = pa.LargeListArray.from_arrays(
        pa.array([0, 2, 3, 4], pa.int64()),
        pa.array([1, 2, 3, 4], pa.int64()),
        mask=pa.array([False, True, False]),
    )
    s = _via_arrow_table(pl.Series("a", arr))
    expected = _explode_rows(
        [[1, 2], None, [4]], empty_as_null=True, keep_nulls=keep_nulls
    )
    assert s.explode(keep_nulls=keep_nulls).to_list() == expected


def test_explode_list_columns_from_memory_and_arrow_30175() -> None:
    rows = [[{"x": 1}], [{"x": 2}, {"x": 3}], [{"x": 4}]]
    a = pl.Series("a", rows, dtype=pl.List(pl.Struct({"x": pl.Int64})))
    df = pl.DataFrame([a, _via_arrow_table(a).alias("b")]).slice(1)
    expected = pl.DataFrame(
        {"a": [{"x": 2}, {"x": 3}, {"x": 4}], "b": [{"x": 2}, {"x": 3}, {"x": 4}]}
    )
    assert_frame_equal(df.explode("a", "b"), expected)


def test_explode_list_read_from_parquet_30175() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2],
            "a": [[{"x": 1, "l": [1, 2]}, {"x": 2, "l": []}], [{"x": 3, "l": [3]}]],
        }
    )
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f).explode("a"), df.explode("a"))


def test_explode_sliced_list_with_nulls_memory() -> None:
    # Exploding a slice of a list with nulls used to reserve room for every value
    # before the slice.
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import polars as pl

big = pl.repeat(None, 100_000_000, dtype=pl.Null, eager=True).implode()
s = pl.concat([big, pl.Series([None, [None]], dtype=pl.List(pl.Null))], rechunk=True)
assert s.slice(1).explode().to_list() == [None, None]
print("OK", end="")
""",
        ],
        env={**os.environ, "POLARS_OOMKILL_THRESHOLD_MB": "100"},
    )

    assert out == b"OK"


@pytest.mark.parametrize(
    ("offsets", "values"),
    [
        ([0, 2, 2, 3, 5], [1, 2, 3, 4, 5]),
        # The null row covers 99.
        ([0, 2, 3, 4, 6], [1, 2, 99, 3, 4, 5]),
    ],
)
def test_explode_drop_nulls_null_rows(offsets: list[int], values: list[int]) -> None:
    arr = pa.LargeListArray.from_arrays(
        pa.array(offsets, pa.int64()),
        pa.array(values),
        mask=pa.array([False, True, False, False]),
    )
    df = pl.DataFrame({"x": pl.Series(arr), "y": [10, 20, 30, 40]})
    opts = {"keep_nulls": False, "empty_as_null": False}
    assert df["x"].explode(**opts).to_list() == [1, 2, 3, 4, 5]
    assert df["x"].slice(1).explode(**opts).to_list() == [3, 4, 5]
    assert df.explode("x", **opts).to_dict(as_series=False) == {
        "x": [1, 2, 3, 4, 5],
        "y": [10, 10, 30, 40, 40],
    }


@pytest.mark.parametrize("height", [0, 2])
@pytest.mark.parametrize("dtype", [pl.Null, pl.Int64])
def test_explode_non_list_is_noop(
    plmonkeypatch: PlMonkeyPatch, height: int, dtype: pl.DataType
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1")
    lf = pl.LazyFrame(
        {"a": [None] * height, "b": [1] * height, "x": [[1, 2]] * height},
        schema_overrides={"a": dtype, "x": pl.List(pl.Int64)},
    )
    assert_frame_equal(lf.explode("a").collect(), lf.collect())
    assert_frame_equal(lf.explode("a", "x").collect(), lf.explode("x").collect())
