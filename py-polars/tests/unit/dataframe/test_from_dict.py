from __future__ import annotations

from collections import UserDict
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import ComputeError, SchemaError
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import PolarsDataType


def test_from_dict_with_column_order() -> None:
    # expect schema/columns order to take precedence
    schema = {"a": pl.UInt8, "b": pl.UInt32}
    data = {"b": [3, 4], "a": [1, 2]}
    for df in (
        pl.DataFrame(data, schema=schema),
        pl.DataFrame(data, schema=["a", "b"], schema_overrides=schema),
    ):
        # ┌─────┬─────┐
        # │ a   ┆ b   │
        # │ --- ┆ --- │
        # │ u8  ┆ u32 │
        # ╞═════╪═════╡
        # │ 1   ┆ 3   │
        # │ 2   ┆ 4   │
        # └─────┴─────┘
        assert df.columns == ["a", "b"]
        assert df.schema == {"a": pl.UInt8, "b": pl.UInt32}
        assert df.rows() == [(1, 3), (2, 4)]

        # expect an error
        mismatched_schema = {"x": pl.UInt8, "b": pl.UInt32}
        with pytest.raises(ValueError):
            pl.DataFrame({"b": [3, 4], "a": [1, 2]}, schema=mismatched_schema)


def test_from_dict_with_scalars() -> None:
    # one or more valid arrays, with some scalars (inc. None)
    df1 = pl.DataFrame(
        {"key": ["aa", "bb", "cc"], "misc": "xyz", "other": None, "value": 0}
    )
    assert df1.to_dict(as_series=False) == {
        "key": ["aa", "bb", "cc"],
        "misc": ["xyz", "xyz", "xyz"],
        "other": [None, None, None],
        "value": [0, 0, 0],
    }

    # edge-case: all scalars
    df2 = pl.DataFrame({"key": "aa", "misc": "xyz", "other": None, "value": 0})
    assert df2.to_dict(as_series=False) == {
        "key": ["aa"],
        "misc": ["xyz"],
        "other": [None],
        "value": [0],
    }

    # edge-case: single unsized generator
    df3 = pl.DataFrame({"vals": map(float, [1, 2, 3])})
    assert df3.to_dict(as_series=False) == {"vals": [1.0, 2.0, 3.0]}

    # ensure we don't accidentally consume or expand map/range/generator
    # cols, and can properly apply schema dtype/ordering directives
    df4 = pl.DataFrame(
        {
            "key": range(1, 4),
            "misc": (x for x in [4, 5, 6]),
            "other": map(float, [7, 8, 9]),
            "value": {0: "x", 1: "y", 2: "z"}.values(),
        },
        schema={
            "value": pl.String,
            "other": pl.Float32,
            "misc": pl.Int32,
            "key": pl.Int8,
        },
    )
    assert df4.columns == ["value", "other", "misc", "key"]
    assert df4.to_dict(as_series=False) == {
        "value": ["x", "y", "z"],
        "other": [7.0, 8.0, 9.0],
        "misc": [4, 5, 6],
        "key": [1, 2, 3],
    }
    assert df4.schema == {
        "value": pl.String,
        "other": pl.Float32,
        "misc": pl.Int32,
        "key": pl.Int8,
    }

    # mixed with struct cols
    for df5 in (
        pl.from_dict(
            {"x": {"b": [1, 3], "c": [2, 4]}, "y": [5, 6], "z": "x"},
            schema_overrides={"y": pl.Int8},
        ),
        pl.from_dict(
            {"x": {"b": [1, 3], "c": [2, 4]}, "y": [5, 6], "z": "x"},
            schema=["x", ("y", pl.Int8), "z"],
        ),
    ):
        assert df5.rows() == [({"b": 1, "c": 2}, 5, "x"), ({"b": 3, "c": 4}, 6, "x")]
        assert df5.schema == {
            "x": pl.Struct([pl.Field("b", pl.Int64), pl.Field("c", pl.Int64)]),
            "y": pl.Int8,
            "z": pl.String,
        }

    # mixed with numpy cols...
    df6 = pl.DataFrame(
        {"x": np.ones(3), "y": np.zeros(3), "z": 1.0},
    )
    assert df6.rows() == [(1.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 0.0, 1.0)]

    # ...and trigger multithreaded load codepath
    df7 = pl.DataFrame(
        {
            "w": np.zeros(1001, dtype=np.uint8),
            "x": np.ones(1001, dtype=np.uint8),
            "y": np.zeros(1001, dtype=np.uint8),
            "z": 1,
        },
        schema_overrides={"z": pl.UInt8},
    )
    assert df7[999:].rows() == [(0, 1, 0, 1), (0, 1, 0, 1)]
    assert df7.schema == {
        "w": pl.UInt8,
        "x": pl.UInt8,
        "y": pl.UInt8,
        "z": pl.UInt8,
    }

    # misc generators/iterables
    df9 = pl.DataFrame(
        {
            "a": iter([0, 1, 2]),
            "b": (2, 1, 0).__iter__(),
            "c": (v for v in (0, 0, 0)),
            "d": "x",
        }
    )
    assert df9.rows() == [(0, 2, 0, "x"), (1, 1, 0, "x"), (2, 0, 0, "x")]


@pytest.mark.slow
def test_from_dict_with_values_mixed() -> None:
    # a bit of everything
    mixed_dtype_data: dict[str, Any] = {
        "a": 0,
        "b": 8,
        "c": 9.5,
        "d": None,
        "e": True,
        "f": False,
        "g": time(0, 1, 2),
        "h": date(2023, 3, 14),
        "i": timedelta(seconds=3601),
        "j": datetime(2111, 11, 11, 11, 11, 11, 11),
        "k": "「趣味でヒーローをやっている者だ」",
    }
    # note: deliberately set this value large; if all dtypes are
    # on the fast-path it'll only take ~0.03secs. if it becomes
    # even remotely noticeable that will indicate a regression.
    n_range = 1_000_000
    index_and_data: dict[str, Any] = {"idx": range(n_range)}
    index_and_data.update(mixed_dtype_data.items())
    df = pl.DataFrame(
        data=index_and_data,
        schema={
            "idx": pl.Int32,
            "a": pl.UInt16,
            "b": pl.UInt32,
            "c": pl.Float64,
            "d": pl.Float32,
            "e": pl.Boolean,
            "f": pl.Boolean,
            "g": pl.Time,
            "h": pl.Date,
            "i": pl.Duration,
            "j": pl.Datetime,
            "k": pl.String,
        },
    )
    dfx = df.select(pl.exclude("idx"))

    assert df.height == n_range
    assert dfx[:5].rows() == dfx[5:10].rows()
    assert dfx[-10:-5].rows() == dfx[-5:].rows()
    assert dfx.row(n_range // 2, named=True) == mixed_dtype_data


def test_from_dict_expand_nested_struct() -> None:
    # confirm consistent init of nested struct from dict data
    dt = date(2077, 10, 10)
    expected = pl.DataFrame(
        [
            pl.Series("x", [dt]),
            pl.Series("nested", [{"y": -1, "z": 1}]),
        ]
    )
    for df in (
        pl.DataFrame({"x": dt, "nested": {"y": -1, "z": 1}}),
        pl.DataFrame({"x": dt, "nested": [{"y": -1, "z": 1}]}),
        pl.DataFrame({"x": [dt], "nested": {"y": -1, "z": 1}}),
        pl.DataFrame({"x": [dt], "nested": [{"y": -1, "z": 1}]}),
    ):
        assert_frame_equal(expected, df)

    # confirm expansion to 'n' nested values
    nested_values = [{"y": -1, "z": 1}, {"y": -1, "z": 1}, {"y": -1, "z": 1}]
    expected = pl.DataFrame(
        [
            pl.Series("x", [0, 1, 2]),
            pl.Series("nested", nested_values),
        ]
    )
    for df in (
        pl.DataFrame({"x": range(3), "nested": {"y": -1, "z": 1}}),
        pl.DataFrame({"x": [0, 1, 2], "nested": {"y": -1, "z": 1}}),
    ):
        assert_frame_equal(expected, df)


def test_from_dict_duration_subseconds() -> None:
    d = {"duration": [timedelta(seconds=1, microseconds=1000)]}
    result = pl.from_dict(d)
    expected = pl.select(duration=pl.duration(seconds=1, microseconds=1000))
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("dtype", "data"),
    [
        (pl.Date, date(2099, 12, 31)),
        (pl.Datetime("ms"), datetime(1998, 10, 1, 10, 30)),
        (pl.Duration("us"), timedelta(days=1)),
        (pl.Time, time(2, 30, 10)),
    ],
)
def test_from_dict_cast_logical_type(dtype: pl.DataType, data: Any) -> None:
    schema = {"data": dtype}
    df = pl.DataFrame({"data": [data]}, schema=schema)
    physical_dict = df.cast(pl.Int64).to_dict()

    df_from_dicts = pl.from_dicts(
        [
            {
                "data": physical_dict["data"][0],
            }
        ],
        schema=schema,
    )

    assert_frame_equal(df_from_dicts, df)


def test_from_dicts_mixed_mappings() -> None:
    result = pl.from_dicts([{"a": 1}, UserDict({"a": 2, "b": 3}), {"b": 4}])
    expected = pl.DataFrame({"a": [1, 2, None], "b": [None, 3, 4]})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("data", "schema", "infer_schema_length", "value"),
    [
        ([{"x": 1}], None, 0, "1 of type: i64"),
        ([{"x": 1}] * 3 + [{"x": "a"}], None, 3, '"a" of type: str'),
        ([{"x": 1}, {"x": 1000}], {"x": pl.Int8}, 100, "1000 of type: i64"),
    ],
)
def test_from_dicts_rejected_value(
    data: list[dict[str, Any]],
    schema: dict[str, pl.DataType] | None,
    infer_schema_length: int,
    value: str,
) -> None:
    with pytest.raises(ComputeError, match=f"could not append value: {value}"):
        pl.from_dicts(data, schema=schema, infer_schema_length=infer_schema_length)


# nested values convert in batches of 1024 rows
@pytest.mark.parametrize("n_rows", [1023, 1024, 2049])
@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (pl.List(pl.Int64), lambda i: [i, None]),
        (pl.Array(pl.Int64, 2), lambda i: [i, i + 1]),
        (pl.Struct({"x": pl.Int64, "y": pl.String}), lambda i: {"x": i, "y": str(i)}),
        (pl.Struct({}), lambda _: {}),
        (pl.List(pl.Struct({"x": pl.Int64})), lambda i: [{"x": i}] * (i % 3)),
        (pl.List(pl.List(pl.Int64)), lambda i: [[i], []]),
        (pl.List(pl.Array(pl.Int64, 2)), lambda i: [[i, i + 1]]),
        (pl.List(pl.Categorical), lambda i: [str(i % 7)]),
        (pl.List(pl.Enum(["a", "b", "c"])), lambda i: ["abc"[i % 3]]),
    ],
)
def test_from_dicts_nested_across_batches(
    n_rows: int, dtype: pl.DataType, value: Callable[[int], Any]
) -> None:
    rows = [{"id": i, "value": None if i % 5 == 0 else value(i)} for i in range(n_rows)]
    result = pl.from_dicts(rows, schema={"id": pl.Int64, "value": dtype})
    assert result.dtypes == [pl.Int64, dtype]
    assert result.n_chunks("all") == [1, 1]
    assert result.rows(named=True) == rows


@pytest.mark.parametrize("n_rows", [1023, 1024, 2049])
def test_from_dicts_nested_fast_explode(n_rows: int) -> None:
    rows: list[dict[str, Any]] = [{"x": [i]} for i in range(n_rows)]
    assert pl.from_dicts(rows)["x"].flags["FAST_EXPLODE"]
    for idx, value in ((0, []), (-1, None)):
        odd = rows.copy()
        odd[idx] = {"x": value}
        assert not pl.from_dicts(odd)["x"].flags["FAST_EXPLODE"]


def test_from_dicts_nested_cast_across_batches() -> None:
    schema: dict[str, PolarsDataType] = {
        "items": pl.List(pl.Int64),
        "details": pl.Struct({"value": pl.Int64, "label": pl.String}),
    }
    rows: list[dict[str, Any]] = [{"items": None, "details": None}] * 1024
    rows += [{"items": ["1", "bad"], "details": {"value": 1}}] * 1025
    result = pl.from_dicts(rows, schema=schema, strict=False)
    assert result.schema == schema
    assert result.row(1023) == (None, None)
    for i in (1024, -1):
        assert result.row(i) == ([1, None], {"value": 1, "label": None})


@pytest.mark.parametrize(
    ("dtype", "value", "nonstrict"),
    [
        (pl.List(pl.Int64), ["x"], [None]),
        (pl.List(pl.Int8), [1, 1000], [1, None]),
        (pl.List(pl.Int64), 1, None),
        (pl.Array(pl.Int64, 2), ["x", "y"], [None, None]),
        (pl.Array(pl.Int8, 2), [1, 1000], [1, None]),
        (pl.Struct({"x": pl.Int64}), {"x": "a"}, {"x": None}),
        (pl.Struct({"x": pl.Int8}), {"x": 1000}, {"x": None}),
        (pl.Struct({"x": pl.List(pl.Int8)}), {"x": [1000]}, {"x": [None]}),
        (
            pl.Struct({"x": pl.Struct({"y": pl.Int8})}),
            {"x": {"y": 1000}},
            {"x": {"y": None}},
        ),
        # A list or array of nested values (#31544).
        (pl.List(pl.List(pl.Int8)), [[1000]], [[None]]),
        (pl.List(pl.Array(pl.Int8, 1)), [[1000]], [[None]]),
        (pl.List(pl.Struct({"x": pl.Int8})), [{"x": 1000}], [{"x": None}]),
        (pl.List(pl.List(pl.List(pl.Int8))), [[[1000]]], [[[None]]]),
        (pl.Array(pl.List(pl.Int8), 1), [[1000]], [[None]]),
        (pl.Array(pl.Struct({"x": pl.Int8}), 1), [{"x": 1000}], [{"x": None}]),
        (pl.Struct({"x": pl.List(pl.List(pl.Int8))}), {"x": [[1000]]}, {"x": [[None]]}),
        (pl.List(pl.List(pl.Enum(["a"]))), [["b"]], [[None]]),
        (pl.List(pl.Struct({"x": pl.Int8})), [{"x": "1.5"}], [{"x": None}]),
        (pl.Array(pl.Struct({"x": pl.Int8}), 1), [{"x": "1.5"}], [{"x": None}]),
    ],
)
@pytest.mark.parametrize("n_valid", [0, 1024])
def test_from_rows_strict_nested(
    dtype: PolarsDataType, value: Any, nonstrict: Any, n_valid: int
) -> None:
    schema = {"a": dtype}
    dicts: list[dict[str, Any]] = [{"a": None}] * n_valid + [{"a": value}]
    rows = [(None,)] * n_valid + [(value,)]
    with pytest.raises(SchemaError, match="unexpected value"):
        pl.from_dicts(dicts, schema=schema)
    with pytest.raises(SchemaError, match="unexpected value"):
        pl.DataFrame(rows, schema=schema, orient="row")
    with pytest.raises(SchemaError, match="unexpected value"):
        pl.from_records(rows, schema=schema, orient="row")

    expected = pl.DataFrame(
        {"a": [None] * n_valid + [nonstrict]}, schema=schema, strict=False
    )
    assert_frame_equal(pl.from_dicts(dicts, schema=schema, strict=False), expected)
    assert_frame_equal(
        pl.DataFrame(rows, schema=schema, orient="row", strict=False), expected
    )


def test_from_rows_strict_nested_converts_like_nonstrict() -> None:
    rows: list[dict[str, Any]] = [{"a": {"x": 1}}, {"a": {"x": 1.5}}]
    expected = pl.DataFrame({"a": [{"x": 1.0}, {"x": 1.5}]})
    assert_frame_equal(pl.from_dicts(rows), expected)

    schema = {"a": pl.Struct({"x": pl.Float16, "y": pl.Int64})}
    result = pl.from_dicts([{"a": {"x": 1.5}}], schema=schema)
    expected = pl.DataFrame({"a": [{"x": 1.5, "y": None}]}, schema=schema)
    assert_frame_equal(result, expected)

    # Structs in a list may miss fields, as at the top level.
    rows = [{"a": [{"x": 1}]}, {"a": [{"x": 2, "y": "b"}]}]
    list_schema = {"a": pl.List(pl.Struct({"x": pl.Int64, "y": pl.String}))}
    expected = pl.DataFrame(
        {"a": [[{"x": 1, "y": None}], [{"x": 2, "y": "b"}]]}, schema=list_schema
    )
    assert_frame_equal(pl.from_dicts(rows), expected)
    assert_frame_equal(pl.from_dicts(rows, schema=list_schema), expected)

    # A missing or extra field doesn't change how the other fields convert.
    for dtype in (pl.List, lambda inner: pl.Array(inner, 1)):
        nested_schema = {"a": dtype(pl.Struct({"x": pl.String, "y": pl.Int64}))}
        expected = pl.DataFrame(
            {"a": [[{"x": "abc", "y": None}]]}, schema=nested_schema
        )
        for struct in ({"x": b"abc"}, {"x": b"abc", "y": None}, {"x": b"abc", "z": 1}):
            result = pl.from_dicts([{"a": [struct]}], schema=nested_schema)
            assert_frame_equal(result, expected)


def test_from_rows_nonstrict_failed_list_cast_is_one_null_row() -> None:
    rows: list[dict[str, Any]] = [{"a": [[1], [2]]}, {"a": [3]}]
    df = pl.from_dicts(rows, schema={"a": pl.List(pl.Int64)}, strict=False)
    assert df["a"].to_list() == [None, [3]]

    rows = [{"a": [True, False]}, {"a": [date(2020, 1, 1)]}]
    df = pl.from_dicts(rows, schema={"a": pl.List(pl.Date)}, strict=False)
    assert df["a"].to_list() == [None, [date(2020, 1, 1)]]


def test_from_rows_strict_map_value_struct_fields() -> None:
    wide = pl.Map(pl.String, pl.Struct({"x": pl.Int8, "y": pl.String}))
    narrow = pl.Map(pl.String, pl.Struct({"x": pl.Int64}))
    wide_row = {"a": pl.Series([{"k": {"x": 1, "y": "a"}}], dtype=wide)}
    narrow_row = {"a": pl.Series([{"k": {"x": 2}}], dtype=narrow)}
    wide_value = [{"k": {"x": 1, "y": "a"}}]

    # A field missing from a map value is null.
    expected = [wide_value, [{"k": {"x": 2, "y": None}}]]
    assert pl.from_dicts([wide_row, narrow_row])["a"].to_list() == expected
    assert pl.from_dicts([narrow_row, wide_row])["a"].to_list() == expected[::-1]

    # A value that doesn't fit a matched field still raises.
    rows = [wide_row, {"a": pl.Series([{"k": {"x": 1000}}], dtype=narrow)}]
    with pytest.raises(SchemaError, match="unexpected value"):
        pl.from_dicts(rows, infer_schema_length=1)
    result = pl.from_dicts(rows, infer_schema_length=1, strict=False)
    assert result.schema == {"a": pl.List(wide)}
    assert result["a"].to_list() == [wide_value, [{"k": {"x": None, "y": None}}]]


@pytest.mark.parametrize(
    ("dtype", "first", "last", "expected_dtype"),
    [
        (pl.List(pl.Null), [], [1], pl.List(pl.Int64)),
        (
            pl.Struct({"a": pl.Null}),
            {"a": None},
            {"a": 1},
            pl.Struct({"a": pl.Int64}),
        ),
    ],
)
def test_from_dicts_nested_null_leaf(
    dtype: pl.DataType,
    first: Any,
    last: Any,
    expected_dtype: pl.DataType,
) -> None:
    result = pl.from_dicts(
        [{"value": first}] * 1024 + [{"value": last}],
        schema={"value": dtype},
    )
    assert result.schema == {"value": expected_dtype}
    assert result.row(0) == (first,)
    assert result.row(-1) == (last,)


def test_from_dicts_nested_inference_across_batches() -> None:
    rows = [{"id": i, "nested": [{"x": i}]} for i in range(2050)]
    result = pl.from_dicts(rows, infer_schema_length=2049)
    assert result.schema == {
        "id": pl.Int64,
        "nested": pl.List(pl.Struct({"x": pl.Int64})),
    }
    assert result.rows(named=True) == rows
