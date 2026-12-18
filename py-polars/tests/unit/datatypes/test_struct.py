from __future__ import annotations

import io
import operator
import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pytest

import polars as pl
import polars.selectors as cs
from polars.exceptions import (
    ComputeError,
    DuplicateError,
    InvalidOperationError,
    SchemaError,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType, PolarsDataType, SerializationFormat


def test_struct_to_list() -> None:
    assert pl.DataFrame(
        {"int": [1, 2], "str": ["a", "b"], "bool": [True, None], "list": [[1, 2], [3]]}
    ).select([pl.struct(pl.all()).alias("my_struct")]).to_series().to_list() == [
        {"int": 1, "str": "a", "bool": True, "list": [1, 2]},
        {"int": 2, "str": "b", "bool": None, "list": [3]},
    ]


def test_apply_unnest() -> None:
    df = (
        pl.Series([None, 2, 3, 4])
        .map_elements(
            lambda x: {"a": x, "b": x * 2, "c": True, "d": [1, 2], "e": "foo"}
        )
        .struct.unnest()
    )

    expected = pl.DataFrame(
        {
            "a": [None, 2, 3, 4],
            "b": [None, 4, 6, 8],
            "c": [None, True, True, True],
            "d": [None, [1, 2], [1, 2], [1, 2]],
            "e": [None, "foo", "foo", "foo"],
        }
    )

    assert_frame_equal(df, expected)


def test_struct_equality() -> None:
    # equal struct dimensions, equal values
    s1 = pl.Series("misc", [{"x": "a", "y": 0}, {"x": "b", "y": 0}])
    s2 = pl.Series("misc", [{"x": "a", "y": 0}, {"x": "b", "y": 0}])
    assert (s1 == s2).all()
    assert (~(s1 != s2)).all()

    # equal struct dimensions, unequal values
    s3 = pl.Series("misc", [{"x": "a", "y": 0}, {"x": "c", "y": 2}])
    s4 = pl.Series("misc", [{"x": "b", "y": 1}, {"x": "d", "y": 3}])
    assert (s3 != s4).all()
    assert (~(s3 == s4)).all()

    # unequal struct dimensions, equal values (where fields overlap)
    s5 = pl.Series("misc", [{"x": "a", "y": 0}, {"x": "b", "y": 0}])
    s6 = pl.Series("misc", [{"x": "a", "y": 0, "z": 0}, {"x": "b", "y": 0, "z": 0}])
    assert (s5 != s6).all()
    assert (~(s5 == s6)).all()


def test_struct_equality_strict() -> None:
    s1 = pl.Struct(
        [
            pl.Field("a", pl.Int64),
            pl.Field("b", pl.Boolean),
            pl.Field("c", pl.List(pl.Int32)),
        ]
    )
    s2 = pl.Struct(
        [pl.Field("a", pl.Int64), pl.Field("b", pl.Boolean), pl.Field("c", pl.List)]
    )

    # strict
    assert s1.is_(s2) is False

    # permissive (default)
    assert s1 == s2
    assert s1 == s2


def test_struct_hashes() -> None:
    dtypes = (
        pl.Struct,
        pl.Struct([pl.Field("a", pl.Int64)]),
        pl.Struct([pl.Field("a", pl.Int64), pl.Field("b", pl.List(pl.Int64))]),
    )
    assert len({hash(tp) for tp in (dtypes)}) == 3


@pytest.mark.may_fail_cloud  # reason: eager construct (map_elements)
def test_struct_unnesting() -> None:
    df_base = pl.DataFrame({"a": [1, 2]})
    df = df_base.select(
        pl.all().alias("a_original"),
        pl.col("a")
        .map_elements(lambda x: {"a": x, "b": x * 2, "c": x % 2 == 0})
        .struct.rename_fields(["a", "a_squared", "mod2eq0"])
        .alias("foo"),
    )
    expected = pl.DataFrame(
        {
            "a_original": [1, 2],
            "a": [1, 2],
            "a_squared": [2, 4],
            "mod2eq0": [False, True],
        }
    )
    for cols in ("foo", cs.ends_with("oo")):
        out_eager = df.unnest(cols)
        assert_frame_equal(out_eager, expected)

        out_lazy = df.lazy().unnest(cols)
        assert_frame_equal(out_lazy, expected.lazy())

    out = df_base.select(
        pl.all().alias("a_original"),
        pl.col("a")
        .map_elements(lambda x: {"a": x, "b": x * 2, "c": x % 2 == 0})
        .struct.rename_fields(["a", "a_squared", "mod2eq0"])
        .alias("foo"),
    ).unnest("foo")
    assert_frame_equal(out, expected)


def test_struct_unnest_multiple() -> None:
    df = pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [1.0, 2.0], "d": ["a", "b"]})
    df_structs = df.select(s1=pl.struct(["a", "b"]), s2=pl.struct(["c", "d"]))

    # List input
    result = df_structs.unnest(["s1", "s2"])
    assert_frame_equal(result, df)
    assert all(tp.is_nested() for tp in df_structs.dtypes)

    # Positional input
    result = df_structs.unnest("s1", "s2")
    assert_frame_equal(result, df)


def test_struct_function_expansion() -> None:
    df = pl.DataFrame(
        {"a": [1, 2, 3, 4], "b": ["one", "two", "three", "four"], "c": [9, 8, 7, 6]}
    )
    struct_schema = {"a": pl.UInt32, "b": pl.String}
    dfs = df.with_columns(pl.struct(pl.col(["a", "b"]), schema=struct_schema))
    s = dfs["a"]

    assert isinstance(s, pl.Series)
    assert s.struct.fields == ["a", "b"]
    assert pl.Struct(struct_schema) == s.to_frame().schema["a"]

    assert_series_equal(s, pl.Series(dfs.select("a")))
    assert_frame_equal(dfs, pl.DataFrame(dfs))


def test_nested_struct() -> None:
    df = pl.DataFrame({"d": [1, 2, 3], "e": ["foo", "bar", "biz"]})
    # Nest the dataframe
    nest_l1 = df.to_struct("c").to_frame()
    # Add another column on the same level
    nest_l1 = nest_l1.with_columns(pl.col("c").is_null().alias("b"))
    # Nest the dataframe again
    nest_l2 = nest_l1.to_struct("a").to_frame()

    assert isinstance(nest_l2.dtypes[0], pl.datatypes.Struct)
    assert [f.dtype for f in nest_l2.dtypes[0].fields] == nest_l1.dtypes
    assert isinstance(nest_l1.dtypes[0], pl.datatypes.Struct)


def test_struct_to_pandas() -> None:
    pdf = pd.DataFrame([{"a": {"b": {"c": 2}}}])
    df = pl.from_pandas(pdf)

    assert isinstance(df.dtypes[0], pl.datatypes.Struct)
    assert df.to_pandas().equals(pdf)


def test_struct_logical_types_to_pandas() -> None:
    timestamp = datetime(2022, 1, 1)
    df = pd.DataFrame([{"struct": {"timestamp": timestamp}}])
    assert pl.from_pandas(df).dtypes == [pl.Struct]


def test_struct_cols() -> None:
    """Test that struct columns can be imported and work as expected."""

    def build_struct_df(data: list[dict[str, object]]) -> pl.DataFrame:
        """
        Build Polars df from list of dicts.

        Can't import directly because of issue #3145.
        """
        arrow_df = pa.Table.from_pylist(data)
        polars_df = pl.from_arrow(arrow_df)
        assert isinstance(polars_df, pl.DataFrame)
        return polars_df

    # struct column
    df = build_struct_df([{"struct_col": {"inner": 1}}])
    assert df.columns == ["struct_col"]
    assert df.schema == {"struct_col": pl.Struct({"inner": pl.Int64})}
    assert df["struct_col"].struct.field("inner").to_list() == [1]

    # struct in struct
    df = build_struct_df([{"nested_struct_col": {"struct_col": {"inner": 1}}}])
    assert df["nested_struct_col"].struct.field("struct_col").struct.field(
        "inner"
    ).to_list() == [1]

    # struct in list
    df = build_struct_df([{"list_of_struct_col": [{"inner": 1}]}])
    assert df["list_of_struct_col"][0].struct.field("inner").to_list() == [1]

    # struct in list in struct
    df = build_struct_df(
        [{"struct_list_struct_col": {"list_struct_col": [{"inner": 1}]}}]
    )
    assert df["struct_list_struct_col"].struct.field("list_struct_col")[0].struct.field(
        "inner"
    ).to_list() == [1]


def test_struct_with_validity() -> None:
    data = [{"a": {"b": 1}}, {"a": None}]
    tbl = pa.Table.from_pylist(data)
    df = pl.from_arrow(tbl)
    assert isinstance(df, pl.DataFrame)
    assert df["a"].to_list() == [{"b": 1}, None]


def test_from_dicts_struct() -> None:
    assert pl.from_dicts([{"a": 1, "b": {"a": 1, "b": 2}}]).to_series(1).to_list() == [
        {"a": 1, "b": 2}
    ]

    assert pl.from_dicts(
        [{"a": 1, "b": {"a_deep": 1, "b_deep": {"a_deeper": [1, 2, 4]}}}]
    ).to_series(1).to_list() == [{"a_deep": 1, "b_deep": {"a_deeper": [1, 2, 4]}}]

    data = [
        {"a": [{"b": 0, "c": 1}]},
        {"a": [{"b": 1, "c": 2}]},
    ]

    assert pl.from_dicts(data).to_series().to_list() == [
        [{"b": 0, "c": 1}],
        [{"b": 1, "c": 2}],
    ]


def test_list_to_struct() -> None:
    df = pl.DataFrame({"a": [[1, 2, 3], [1, 2]]})
    assert df.to_series().list.to_struct(
        ["field_0", "field_1", "field_2"]
    ).to_list() == [
        {"field_0": 1, "field_1": 2, "field_2": 3},
        {"field_0": 1, "field_1": 2, "field_2": None},
    ]

    df = pl.DataFrame({"a": [[1, 2], [1, 2, 3]]})
    assert df.to_series().list.to_struct(["col_name_0", "col_name_1"]).to_list() == [
        {"col_name_0": 1, "col_name_1": 2},
        {"col_name_0": 1, "col_name_1": 2},
    ]

    df = pl.DataFrame({"a": [[1, 2], [1, 2, 3]]})
    assert df.to_series().list.to_struct(
        ["field_0", "field_1", "field_2"]
    ).to_list() == [
        {"field_0": 1, "field_1": 2, "field_2": None},
        {"field_0": 1, "field_1": 2, "field_2": 3},
    ]


def test_sort_df_with_list_struct() -> None:
    assert pl.DataFrame([{"a": 1, "b": [{"c": 1}]}]).sort("a").to_dict(
        as_series=False
    ) == {
        "a": [1],
        "b": [[{"c": 1}]],
    }


def test_struct_list_head_tail() -> None:
    assert pl.DataFrame(
        {
            "list_of_struct": [
                [{"a": 1, "b": 4}, {"a": 3, "b": 6}],
                [{"a": 10, "b": 40}, {"a": 20, "b": 50}, {"a": 30, "b": 60}],
            ]
        }
    ).with_columns(
        pl.col("list_of_struct").list.head(1).alias("head"),
        pl.col("list_of_struct").list.tail(1).alias("tail"),
    ).to_dict(as_series=False) == {
        "list_of_struct": [
            [{"a": 1, "b": 4}, {"a": 3, "b": 6}],
            [{"a": 10, "b": 40}, {"a": 20, "b": 50}, {"a": 30, "b": 60}],
        ],
        "head": [[{"a": 1, "b": 4}], [{"a": 10, "b": 40}]],
        "tail": [[{"a": 3, "b": 6}], [{"a": 30, "b": 60}]],
    }


def test_struct_agg_all() -> None:
    df = pl.DataFrame(
        {
            "group": ["a", "a", "b", "b", "b"],
            "col1": [
                {"x": 1, "y": 100},
                {"x": 2, "y": 200},
                {"x": 3, "y": 300},
                {"x": 4, "y": 400},
                {"x": 5, "y": 500},
            ],
        }
    )

    assert df.group_by("group", maintain_order=True).all().to_dict(as_series=False) == {
        "group": ["a", "b"],
        "col1": [
            [{"x": 1, "y": 100}, {"x": 2, "y": 200}],
            [{"x": 3, "y": 300}, {"x": 4, "y": 400}, {"x": 5, "y": 500}],
        ],
    }


def test_struct_empty_list_creation() -> None:
    payload = [[], [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}], []]

    assert pl.DataFrame({"list_struct": payload}).to_dict(as_series=False) == {
        "list_struct": [[], [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}], []]
    }

    # pop first
    payload = payload[1:]
    assert pl.DataFrame({"list_struct": payload}).to_dict(as_series=False) == {
        "list_struct": [[{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}], []]
    }


def test_struct_arr_methods() -> None:
    df = pl.DataFrame(
        {
            "list_struct": [
                [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}],
                [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
                [{"a": 1, "b": 2}],
            ],
        }
    )
    assert df.select([pl.col("list_struct").list.first()]).to_dict(as_series=False) == {
        "list_struct": [{"a": 1, "b": 2}, {"a": 1, "b": 2}, {"a": 1, "b": 2}]
    }
    assert df.select([pl.col("list_struct").list.last()]).to_dict(as_series=False) == {
        "list_struct": [{"a": 5, "b": 6}, {"a": 3, "b": 4}, {"a": 1, "b": 2}]
    }
    assert df.select([pl.col("list_struct").list.get(0)]).to_dict(as_series=False) == {
        "list_struct": [{"a": 1, "b": 2}, {"a": 1, "b": 2}, {"a": 1, "b": 2}]
    }


def test_struct_concat_list() -> None:
    assert pl.DataFrame(
        {
            "list_struct1": [
                [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
                [{"a": 1, "b": 2}],
            ],
            "list_struct2": [
                [{"a": 6, "b": 7}, {"a": 8, "b": 9}],
                [{"a": 6, "b": 7}],
            ],
        }
    ).with_columns(pl.col("list_struct1").list.concat("list_struct2").alias("result"))[
        "result"
    ].to_list() == [
        [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 6, "b": 7}, {"a": 8, "b": 9}],
        [{"a": 1, "b": 2}, {"a": 6, "b": 7}],
    ]


def test_struct_arr_reverse() -> None:
    assert pl.DataFrame(
        {
            "list_struct": [
                [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}],
                [{"a": 30, "b": 40}, {"a": 10, "b": 20}, {"a": 50, "b": 60}],
            ],
        }
    ).with_columns([pl.col("list_struct").list.reverse()]).to_dict(as_series=False) == {
        "list_struct": [
            [{"a": 5, "b": 6}, {"a": 3, "b": 4}, {"a": 1, "b": 2}],
            [{"a": 50, "b": 60}, {"a": 10, "b": 20}, {"a": 30, "b": 40}],
        ]
    }


def test_struct_comparison() -> None:
    df = pl.DataFrame(
        {
            "col1": [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
            "col2": [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
        }
    )
    assert df.filter(pl.col("col1") == pl.col("col2")).rows() == [
        ({"a": 1, "b": 2}, {"a": 1, "b": 2}),
        ({"a": 3, "b": 4}, {"a": 3, "b": 4}),
    ]
    # floats w/ ints
    df = pl.DataFrame(
        {
            "col1": [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
            "col2": [{"a": 1.0, "b": 2}, {"a": 3.0, "b": 4}],
        }
    )
    assert df.filter(pl.col("col1") == pl.col("col2")).rows() == [
        ({"a": 1, "b": 2}, {"a": 1.0, "b": 2}),
        ({"a": 3, "b": 4}, {"a": 3.0, "b": 4}),
    ]

    df = pl.DataFrame(
        {
            "col1": [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
            "col2": [{"a": 2, "b": 2}, {"a": 3, "b": 4}],
        }
    )
    assert df.filter(pl.col("col1") == pl.col("col2")).to_dict(as_series=False) == {
        "col1": [{"a": 3, "b": 4}],
        "col2": [{"a": 3, "b": 4}],
    }


def test_struct_order() -> None:
    df = pl.DataFrame({"col1": [{"a": 1, "b": 2}, {"b": 4, "a": 3}]})
    expected = {"col1": [{"a": 1, "b": 2}, {"a": 3, "b": 4}]}
    assert df.to_dict(as_series=False) == expected

    # null values should not trigger this
    assert (
        pl.Series(
            values=[
                {"a": 1, "b": None},
                {"a": 2, "b": 20},
            ],
        ).to_list()
    ) == [{"a": 1, "b": None}, {"a": 2, "b": 20}]

    assert (
        pl.Series(
            values=[
                {"a": 1, "b": 10},
                {"a": 2, "b": None},
            ],
        ).to_list()
    ) == [{"a": 1, "b": 10}, {"a": 2, "b": None}]


def test_struct_values_matched_to_fields() -> None:
    # struct values are matched to the target fields positionally if they have
    # the same field names, else by name (with any missing fields set to null)
    values: list[Any] = [
        {"a": 1, "b": "x"},  # the target fields
        {"b": "y", "a": 2},  # reordered
        {"b": "w", "a": 9},  # also reordered
        {"a": 3},  # missing field
        {"b": "v", "a": 8},  # reordered
        {"a": 4, "c": True, "b": "z"},  # extra field
        {"a": None, "b": "u"},  # null value
        {},  # no fields
        None,
    ]
    expected: list[Any] = [
        {"a": 1, "b": "x"},
        {"a": 2, "b": "y"},
        {"a": 9, "b": "w"},
        {"a": 3, "b": None},
        {"a": 8, "b": "v"},
        {"a": 4, "b": "z"},
        {"a": None, "b": "u"},
        {"a": None, "b": None},
        None,
    ]
    dtype = pl.Struct({"a": pl.Int64, "b": pl.String})

    # target fields inferred from all values, which keeps the extra field
    merged_dtype = pl.Struct({"a": pl.Int64, "b": pl.String, "c": pl.Boolean})
    merged = [
        None if e is None else {**e, "c": v.get("c")}
        for v, e in zip(values, expected, strict=True)
    ]
    assert_series_equal(pl.Series(values), pl.Series(merged, dtype=merged_dtype))

    # target fields given explicitly
    df = pl.from_dicts([{"s": v} for v in values], schema={"s": dtype})
    assert df["s"].to_list() == expected

    # nested struct values
    assert_series_equal(
        pl.Series([None if v is None else {"s": v} for v in values]),
        pl.Series(
            [None if m is None else {"s": m} for m in merged],
            dtype=pl.Struct({"s": merged_dtype}),
        ),
    )

    # target fields from the supertype, which has the extra field
    s = pl.Series(values, strict=False)
    assert_frame_equal(
        s.struct.unnest(),
        pl.DataFrame(
            {
                "a": [1, 2, 9, 3, 8, 4, None, None, None],
                "b": ["x", "y", "w", None, "v", "z", "u", None, None],
                "c": [None, None, None, None, None, True, None, None, None],
            }
        ),
        check_column_order=False,
    )


def test_struct_invalid_values_are_null() -> None:
    # if not strict, values that are not structs (or lists of their fields)
    # should actually be null, rather than structs of nulls
    s = pl.Series([{"a": 1}, 5, None], strict=False)
    assert s.to_list() == [{"a": 1}, None, None]

    values = [{"a": 1}, 5, "x", [7], [7, 8], None]
    df = pl.from_dicts(
        [{"s": v} for v in values],
        schema={"s": pl.Struct({"a": pl.Int64})},
        strict=False,
    )
    assert df["s"].to_list() == [{"a": 1}, None, None, {"a": 7}, None, None]

    # also for structs without fields
    df = pl.from_dicts(
        [{"s": v} for v in [{}, 5, None]],
        schema={"s": pl.Struct({})},
        strict=False,
    )
    assert df["s"].to_list() == [{}, None, None]

    with pytest.raises(TypeError, match="unexpected value"):
        pl.Series([{"a": 1}, 5])


def test_empty_struct_strict_validation() -> None:
    s = pl.Series([{}, None], strict=True)
    assert s.dtype == pl.Struct({})
    assert s.to_list() == [{}, None]

    with pytest.raises(TypeError, match="unexpected value"):
        pl.Series([{}, 5], strict=True)


def test_struct_arr_eval() -> None:
    df = pl.DataFrame(
        {"col_struct": [[{"a": 1, "b": 11}, {"a": 2, "b": 12}, {"a": 1, "b": 11}]]}
    )
    assert df.with_columns(
        pl.col("col_struct").list.eval(pl.element().first()).alias("first")
    ).to_dict(as_series=False) == {
        "col_struct": [[{"a": 1, "b": 11}, {"a": 2, "b": 12}, {"a": 1, "b": 11}]],
        "first": [[{"a": 1, "b": 11}]],
    }


def test_list_of_struct_unique() -> None:
    df = pl.DataFrame(
        {"col_struct": [[{"a": 1, "b": 11}, {"a": 2, "b": 12}, {"a": 1, "b": 11}]]}
    )
    # the order is unpredictable
    unique = df.with_columns(pl.col("col_struct").list.unique().alias("unique"))[
        "unique"
    ].to_list()
    assert len(unique) == 1
    unique_el = unique[0]
    assert len(unique_el) == 2
    assert {"a": 2, "b": 12} in unique_el
    assert {"a": 1, "b": 11} in unique_el


@pytest.mark.parametrize("empty_as_null", [False, True])
def test_nested_explode_4026(empty_as_null: bool) -> None:
    df = pl.DataFrame(
        {
            "data": [
                [
                    {"account_id": 10, "values": [1, 2]},
                    {"account_id": 11, "values": [10, 20]},
                ]
            ],
            "day": ["monday"],
        }
    )

    assert df.explode("data", empty_as_null=empty_as_null).to_dict(as_series=False) == {
        "data": [
            {"account_id": 10, "values": [1, 2]},
            {"account_id": 11, "values": [10, 20]},
        ],
        "day": ["monday", "monday"],
    }


def test_nested_struct_sliced_append() -> None:
    s = pl.Series(
        [
            {
                "_experience": {
                    "aaid": {
                        "id": "A",
                        "namespace": {"code": "alpha"},
                    }
                }
            },
            {
                "_experience": {
                    "aaid": {
                        "id": "B",
                        "namespace": {"code": "bravo"},
                    },
                }
            },
            {
                "_experience": {
                    "aaid": {
                        "id": "D",
                        "namespace": {"code": "delta"},
                    }
                }
            },
        ]
    )
    s2 = s[1:]
    s.append(s2)

    assert s.to_list() == [
        {"_experience": {"aaid": {"id": "A", "namespace": {"code": "alpha"}}}},
        {"_experience": {"aaid": {"id": "B", "namespace": {"code": "bravo"}}}},
        {"_experience": {"aaid": {"id": "D", "namespace": {"code": "delta"}}}},
        {"_experience": {"aaid": {"id": "B", "namespace": {"code": "bravo"}}}},
        {"_experience": {"aaid": {"id": "D", "namespace": {"code": "delta"}}}},
    ]


def test_struct_group_by_field_agg_4216() -> None:
    df = pl.DataFrame([{"a": {"b": 1}, "c": 0}])

    result = df.group_by("c").agg(pl.col("a").struct.field("b").count())
    expected = {"c": [0], "b": [1]}
    assert result.to_dict(as_series=False) == expected


def test_struct_getitem() -> None:
    assert pl.Series([{"a": 1, "b": 2}]).struct["b"].name == "b"
    assert pl.Series([{"a": 1, "b": 2}]).struct[0].name == "a"
    assert pl.Series([{"a": 1, "b": 2}]).struct[1].name == "b"
    assert pl.Series([{"a": 1, "b": 2}]).struct[-1].name == "b"
    assert pl.Series([{"a": 1, "b": 2}]).to_frame().select(
        pl.col("").struct[0]
    ).to_dict(as_series=False) == {"a": [1]}


def test_struct_supertype() -> None:
    assert pl.from_dicts(
        [{"vehicle": {"auto": "car"}}, {"vehicle": {"auto": None}}]
    ).to_dict(as_series=False) == {"vehicle": [{"auto": "car"}, {"auto": None}]}


def test_struct_any_value_get_after_append() -> None:
    schema = {"a": pl.Int8, "b": pl.Int32}
    struct_def = pl.Struct(schema)

    a = pl.Series("s", [{"a": 1, "b": 2}], dtype=struct_def)
    b = pl.Series("s", [{"a": 2, "b": 3}], dtype=struct_def)
    a = a.append(b)

    assert a[0] == {"a": 1, "b": 2}
    assert a[1] == {"a": 2, "b": 3}
    assert schema == a.to_frame().unnest("s").schema


def test_struct_categorical_5843() -> None:
    df = pl.DataFrame({"foo": ["a", "b", "c", "a"]}).with_columns(
        pl.col("foo").cast(pl.Categorical)
    )
    result = df.select(pl.col("foo").value_counts(sort=True))
    assert result.to_dict(as_series=False) == {
        "foo": [
            {"foo": "a", "count": 2},
            {"foo": "b", "count": 1},
            {"foo": "c", "count": 1},
        ]
    }


def test_empty_struct() -> None:
    # List<struct>
    df = pl.DataFrame({"a": [[{}]]})
    assert df.to_dict(as_series=False) == {"a": [[{}]]}

    # Struct one not empty
    df = pl.DataFrame({"a": [[{}, {"a": 10}]]})
    assert df.to_dict(as_series=False) == {"a": [[{"a": None}, {"a": 10}]]}

    # Empty struct
    df = pl.DataFrame({"a": [{}]})
    assert df.to_dict(as_series=False) == {"a": [{}]}


@pytest.mark.parametrize(
    "dtype",
    [
        pl.List,
        pl.List(pl.Null),
        pl.List(pl.String),
        pl.Array(pl.Null, 32),
        pl.Array(pl.UInt8, 16),
        pl.Struct([pl.Field("", pl.Null)]),
        pl.Struct([pl.Field("x", pl.UInt32), pl.Field("y", pl.Float64)]),
    ],
)
def test_empty_series_nested_dtype(dtype: PolarsDataType) -> None:
    # various flavours of empty nested dtype
    s = pl.Series("nested", dtype=dtype)
    assert s.dtype.base_type() == dtype.base_type()
    assert s.to_list() == []


@pytest.mark.parametrize(
    "data",
    [
        [{}, {}],
        [{}, None],
        [None, {}],
        [None, None],
    ],
)
def test_empty_with_schema_struct(data: list[dict[str, object] | None]) -> None:
    # Empty structs, with schema
    struct_schema = {"a": pl.Date, "b": pl.Boolean, "c": pl.Float64}
    frame_schema = {"x": pl.Int8, "y": pl.Struct(struct_schema)}

    @dataclass
    class TestData:
        x: int
        y: dict[str, object] | None

    # test init from rows, dicts, and dataclasses
    dict_data = {"x": [10, 20], "y": data}
    dataclass_data = [
        TestData(10, data[0]),
        TestData(20, data[1]),
    ]
    for frame_data in (dict_data, dataclass_data):
        df = pl.DataFrame(
            data=frame_data,
            schema=frame_schema,  # type: ignore[arg-type]
        )
        assert df.schema == frame_schema
        assert df.unnest("y").columns == ["x", "a", "b", "c"]
        assert df.rows() == [
            (
                10,
                {"a": None, "b": None, "c": None} if data[0] is not None else None,
            ),
            (
                20,
                {"a": None, "b": None, "c": None} if data[1] is not None else None,
            ),
        ]


def test_struct_null_cast() -> None:
    dtype = pl.Struct(
        [
            pl.Field("a", pl.Int64),
            pl.Field("b", pl.String),
            pl.Field("c", pl.List(pl.Float64)),
        ]
    )
    assert (
        pl.DataFrame()
        .lazy()
        .select([pl.lit(None, dtype=pl.Null).cast(dtype, strict=True)])
        .collect()
    ).to_dict(as_series=False) == {"literal": [None]}


def test_nested_struct_in_lists_cast() -> None:
    assert pl.DataFrame(
        {
            "node_groups": [
                [{"nodes": [{"id": 1, "is_started": True}]}],
                [{"nodes": []}],
            ]
        }
    ).to_dict(as_series=False) == {
        "node_groups": [[{"nodes": [{"id": 1, "is_started": True}]}], [{"nodes": []}]]
    }


def test_struct_concat_self_no_rechunk() -> None:
    df = pl.DataFrame([{"A": {"a": 1}}])
    out = pl.concat([df, df], rechunk=False)
    assert out.dtypes == [pl.Struct([pl.Field("a", pl.Int64)])]
    assert out.to_dict(as_series=False) == {"A": [{"a": 1}, {"a": 1}]}


def test_sort_structs() -> None:
    df = pl.DataFrame(
        {
            "sex": ["m", "f", "f", "f", "m", "m", "f"],
            "age": [22, 38, 26, 24, 21, 46, 22],
        },
    )
    df_sorted_as_struct = df.select(pl.struct(["sex", "age"]).sort()).unnest("sex")
    df_expected = df.sort(by=["sex", "age"])

    assert_frame_equal(df_expected, df_sorted_as_struct)
    assert df_sorted_as_struct.to_dict(as_series=False) == {
        "sex": ["f", "f", "f", "f", "m", "m", "m"],
        "age": [22, 24, 26, 38, 21, 22, 46],
    }


def test_struct_applies_as_map() -> None:
    df = pl.DataFrame({"id": [1, 1, 2], "x": ["a", "b", "c"], "y": ["d", "e", "f"]})

    # the window function doesn't really make sense
    # but it runs the test: #7286
    assert df.select(
        pl.struct([pl.col("x"), pl.col("y") + pl.col("y")]).over("id")
    ).to_dict(as_series=False) == {
        "x": [{"x": "a", "y": "dd"}, {"x": "b", "y": "ee"}, {"x": "c", "y": "ff"}]
    }


def test_struct_is_in() -> None:
    # The dtype casts below test that struct is_in upcasts dtypes.
    s1 = (
        pl.DataFrame({"x": [4, 3, 4, 9], "y": [0, 4, 6, 2]})
        .select(pl.struct(schema={"x": pl.Int64, "y": pl.Int64}))
        .to_series()
    )
    s2 = (
        pl.DataFrame({"x": [4, 3, 5, 9], "y": [0, 7, 6, 2]})
        .select(pl.struct(["x", "y"]))
        .to_series()
    )
    assert s1.is_in(s2).to_list() == [True, False, False, True]


def test_nested_struct_logicals() -> None:
    # single nested
    payload1 = [[{"a": time(10)}], [{"a": time(10)}]]
    assert pl.Series(payload1).to_list() == payload1
    # double nested
    payload2 = [[[{"a": time(10)}]], [[{"a": time(10)}]]]
    assert pl.Series(payload2).to_list() == payload2


def test_struct_name_passed_in_agg_apply() -> None:
    struct_expr = pl.struct(
        [
            pl.col("A").min(),
            pl.col("B").search_sorted(pl.Series([3, 4])),
        ]
    ).alias("index")

    assert pl.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [1, 2, 2]}).group_by(
        "C"
    ).agg(struct_expr).sort("C", descending=True).to_dict(as_series=False) == {
        "C": [2, 1],
        "index": [
            [{"A": 2, "B": 0}, {"A": 2, "B": 0}],
            [{"A": 1, "B": 0}, {"A": 1, "B": 0}],
        ],
    }

    df = pl.DataFrame({"val": [-3, -2, -1, 0, 1, 2, 3], "k": [0] * 7})

    assert df.group_by("k").agg(
        pl.struct(
            pl.col("val").value_counts(sort=True).struct.field("val").alias("val"),
            pl.col("val").value_counts(sort=True).struct.field("count").alias("count"),
        )
    ).to_dict(as_series=False) == {
        "k": [0],
        "val": [
            [
                {"val": -3, "count": 1},
                {"val": -2, "count": 1},
                {"val": -1, "count": 1},
                {"val": 0, "count": 1},
                {"val": 1, "count": 1},
                {"val": 2, "count": 1},
                {"val": 3, "count": 1},
            ]
        ],
    }


def test_struct_null_count_strict_cast() -> None:
    s = pl.Series([{"a": None}]).cast(pl.Struct({"a": pl.Categorical}))
    assert s.dtype == pl.Struct([pl.Field("a", pl.Categorical)])
    assert s.to_list() == [{"a": None}]


def test_struct_get_field_by_index() -> None:
    df = pl.DataFrame({"val": [{"a": 1, "b": 2}]})
    expected = {"b": [2]}
    assert df.select(pl.all().struct[1]).to_dict(as_series=False) == expected


def test_struct_arithmetic_schema() -> None:
    q = pl.LazyFrame({"A": [1], "B": [2]})

    assert q.select(pl.struct("A") - pl.struct("B")).collect_schema()["A"] == pl.Struct(
        {"A": pl.Int64}
    )


@pytest.mark.parametrize(
    "df",
    [
        pl.DataFrame({"a": [10], "b": [20], "c": [30]}),
        pl.DataFrame({"a": [10.0], "b": [20.0], "c": [30.0]}),
    ],
)
@pytest.mark.parametrize(
    "rhs",
    [
        pl.struct("c"),
        pl.lit(7),
        pl.lit(7.0),
    ],
)
@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.floordiv,
        operator.truediv,
        operator.mod,
        operator.mul,
    ],
)
def test_struct_arithmetic_schema_match(
    df: pl.DataFrame,
    rhs: pl.Expr,
    op: Any,
) -> None:
    # 1 field on the LHS struct
    lhs = pl.struct("a")
    q = df.lazy().select(op(lhs, rhs))
    assert q.collect_schema() == q.collect().schema

    # 2 fields on the LHS struct
    df = df.with_columns(pl.struct(pl.all()).alias("ab"))
    lhs = pl.col("ab")
    q = df.lazy().select(op(lhs, rhs))
    assert q.collect_schema() == q.collect().schema


@pytest.mark.parametrize(
    ("engine", "field_order", "rhs", "op", "reverse", "float_dtype"),
    [
        ("in-memory", ("i", "f"), pl.lit(1.5), operator.add, False, pl.Float32),
        ("streaming", ("f", "i"), pl.lit(1.5), operator.add, True, pl.Float32),
        (
            "in-memory",
            ("i", "f"),
            pl.lit(1.5, dtype=pl.Float64),
            operator.add,
            False,
            pl.Float64,
        ),
        ("streaming", ("f", "i"), pl.col("x"), operator.add, False, pl.Float64),
        ("in-memory", ("i", "f"), pl.lit(1.5), operator.sub, True, pl.Float32),
    ],
)
def test_struct_arithmetic_numeric_supertype(
    engine: EngineType,
    field_order: tuple[str, str],
    rhs: pl.Expr,
    op: Callable[[Any, Any], Any],
    reverse: bool,
    float_dtype: PolarsDataType,
) -> None:
    df = pl.DataFrame(
        {
            "i": [1, None, 3],
            "f": pl.Series([2, 4, 6], dtype=pl.Float32),
            "x": [1.5, 2.5, 3.5],
        }
    ).with_columns(
        pl.when(pl.int_range(pl.len()) < 2).then(pl.struct(field_order)).alias("s")
    )
    expected_fields = [
        op(rhs, pl.col(name)).alias(name)
        if reverse
        else op(pl.col(name), rhs).alias(name)
        for name in field_order
    ]
    expected = df.select(
        pl.when(pl.col("s").is_not_null())
        .then(pl.struct(*expected_fields))
        .alias("result")
    )
    expected_dtype = pl.Struct(
        {name: pl.Float64 if name == "i" else float_dtype for name in field_order}
    )
    assert expected.schema == {"result": expected_dtype}

    expr = op(rhs, pl.col("s")) if reverse else op(pl.col("s"), rhs)
    q = df.lazy().select(expr.alias("result"))
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_struct_arithmetic_evaluates_operand_once_and_preserves_names(
    reverse: bool,
) -> None:
    df = pl.DataFrame(
        {
            "s": pl.Series(
                [{"i": 1, "f": 2.0}],
                dtype=pl.Struct({"i": pl.Int64, "f": pl.Float32}),
            ),
            "x": [1.5],
        }
    )
    calls = 0

    def count_calls(s: pl.Series) -> pl.Series:
        nonlocal calls
        calls += 1
        return s

    rhs = pl.col("x").map_batches(count_calls, return_dtype=pl.Float64)
    expr = rhs + pl.col("s") if reverse else pl.col("s") + rhs
    expected = pl.DataFrame({"x" if reverse else "s": [{"i": 2.5, "f": 3.5}]})
    assert_frame_equal(df.select(expr), expected)
    assert calls == 1


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("input_value", "reverse"),
    [(1.0, False), (1.0, True), (1, False), (None, False), (None, True)],
)
def test_struct_arithmetic_scalar_broadcast(
    engine: EngineType, input_value: float | None, reverse: bool
) -> None:
    struct_expr = (
        pl.lit({"a": input_value})
        if input_value is not None
        else pl.lit(None, dtype=pl.Struct({"a": pl.Float64}))
    )
    expr = pl.col("x") + struct_expr if reverse else struct_expr + pl.col("x")
    q = pl.DataFrame({"x": [1.5, 2.5, 3.5]}).lazy().select(expr)
    values = (
        [None] * 3
        if input_value is None
        else [{"a": value} for value in (2.5, 3.5, 4.5)]
    )
    expected = pl.Series(
        "x" if reverse else "literal",
        values,
        dtype=pl.Struct({"a": pl.Float64}),
    )
    assert q.collect_schema() == {expected.name: expected.dtype}
    assert_series_equal(q.collect(engine=engine).to_series(), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_struct_arithmetic_generated_numeric_broadcast(engine: EngineType) -> None:
    q = pl.LazyFrame(
        {"s": pl.Series([{"a": 1.0}], dtype=pl.Struct({"a": pl.Float64}))}
    ).select(pl.col("s") + pl.int_range(0, 3).cast(pl.Float64))
    expected = pl.DataFrame({"s": [{"a": 1.0}, {"a": 2.0}, {"a": 3.0}]})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_struct_arithmetic_grouped(engine: EngineType) -> None:
    q = (
        pl.DataFrame(
            {
                "g": [1, 1],
                "a": [1, 2],
                "b": pl.Series([2, 3], dtype=pl.Float32),
            }
        )
        .lazy()
        .group_by("g")
        .agg(pl.struct("a", "b") + 1.5)
    )
    expected_schema = {
        "g": pl.Int64,
        "a": pl.List(pl.Struct({"a": pl.Float64, "b": pl.Float32})),
    }
    out = q.collect(engine=engine)
    assert q.collect_schema() == out.schema == expected_schema
    assert out.to_dict(as_series=False) == {
        "g": [1],
        "a": [[{"a": 2.5, "b": 3.5}, {"a": 3.5, "b": 4.5}]],
    }


@pytest.mark.parametrize(
    ("op", "rhs", "engine"),
    [
        (operator.add, 2, "in-memory"),
        (operator.sub, 1.5, "streaming"),
        (operator.mul, 1.5, "in-memory"),
        (operator.truediv, 1.5, "streaming"),
        (operator.floordiv, 1.5, "in-memory"),
        (operator.mod, 1.5, "streaming"),
    ],
)
def test_struct_arithmetic_nested_list_array_fields(
    op: Callable[[Any, Any], Any], rhs: float, engine: EngineType
) -> None:
    df = pl.DataFrame(
        {
            "int": pl.Series([1, 3, None], dtype=pl.Int32),
            "flt": pl.Series([1.5, None, 3.5], dtype=pl.Float32),
            "lst": pl.Series([[1, 3], None, [None]], dtype=pl.List(pl.Int32)),
            "arr": pl.Series([[1, 3], None, [None, 3]], dtype=pl.Array(pl.Int32, 2)),
            "int8_lst": pl.Series([[127, 3], None, [None]], dtype=pl.List(pl.Int8)),
            "int8_arr": pl.Series(
                [[127, 3], None, [None, 3]], dtype=pl.Array(pl.Int8, 2)
            ),
            "flt32_lst": pl.Series([[0.1, 3], None, [None]], dtype=pl.List(pl.Float32)),
            "flt32_arr": pl.Series(
                [[0.1, 3], None, [None, 3]], dtype=pl.Array(pl.Float32, 2)
            ),
            "null_lst": pl.Series([[None], None, [None]], dtype=pl.List(pl.Null)),
            "null_arr": pl.Series(
                [[None, None], None, [None, None]], dtype=pl.Array(pl.Null, 2)
            ),
        }
    ).with_columns(
        pl.when(pl.int_range(pl.len()) < 2)
        .then(pl.struct("int", "flt"))
        .alias("nested")
    )
    for reverse in (False, True):
        field_names = [name for name in df.columns if name != "nested"]
        fields = [
            (op(rhs, pl.col(name)) if reverse else op(pl.col(name), rhs)).alias(name)
            for name in field_names
        ]
        nested = (
            pl.when(pl.col("_nested_valid"))
            .then(pl.struct("int", "flt"))
            .alias("nested")
        )
        struct = (
            op(rhs, pl.struct(pl.all())) if reverse else op(pl.struct(pl.all()), rhs)
        )
        expected = df.select(
            *fields, pl.col("nested").is_not_null().alias("_nested_valid")
        ).select(pl.struct(*field_names, nested).alias("st"))
        q = df.lazy().select(struct.alias("st"))
        assert q.collect_schema() == expected.schema
        assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.String,
        pl.Date,
        pl.Duration,
        *[
            container
            for leaf in (pl.Date, pl.Datetime, pl.Duration, pl.Decimal(10, 2))
            for container in (pl.List(leaf), pl.Array(leaf, 1))
        ],
        pl.List(pl.Array(pl.Int32, 1)),
        pl.Array(pl.List(pl.Int32), 1),
    ],
)
@pytest.mark.parametrize("op", [operator.add, operator.truediv])
@pytest.mark.parametrize("reverse", [False, True])
def test_struct_arithmetic_rejects_non_numeric_fields(
    dtype: PolarsDataType, op: Callable[[Any, Any], Any], reverse: bool
) -> None:
    df = pl.DataFrame(schema={"s": pl.Struct({"nested": pl.Struct({"bad": dtype})})})
    expr = op(1.5, pl.col("s")) if reverse else op(pl.col("s"), 1.5)
    q = df.lazy().select(expr)
    with pytest.raises(InvalidOperationError, match=r"non-numeric field.*bad"):
        q.collect_schema()
    for engine in ("in-memory", "streaming"):
        with pytest.raises(InvalidOperationError, match=r"non-numeric field.*bad"):
            q.collect(engine=engine)


@pytest.mark.parametrize(
    ("dtype", "value", "rhs", "op", "reverse", "expected_dtype", "result"),
    [
        (pl.Int8, 4, 1, operator.add, False, pl.Int8, 5),
        (pl.Float32, 4, 1.5, operator.truediv, True, pl.Float32, 1.5 / 4),
        (pl.Null, None, 1, operator.add, False, pl.Int32, None),
        (pl.Null, None, 1.5, operator.add, False, pl.Float64, None),
        (
            pl.Struct({"i": pl.Int64, "d": pl.Duration}),
            {"i": 4, "d": timedelta(days=1)},
            2,
            operator.mul,
            False,
            pl.Struct({"i": pl.Int64, "d": pl.Duration}),
            {"i": 8, "d": timedelta(days=2)},
        ),
        (
            pl.Struct({"i": pl.Int64, "d": pl.Duration}),
            {"i": 4, "d": timedelta(days=1)},
            1.5,
            operator.mul,
            True,
            pl.Struct({"i": pl.Float64, "d": pl.Duration}),
            {"i": 6.0, "d": timedelta(days=1.5)},
        ),
        (
            pl.Struct({"i": pl.Int64, "b": pl.Boolean}),
            {"i": 1, "b": True},
            1,
            operator.add,
            False,
            pl.Struct({"i": pl.Int64, "b": pl.Int32}),
            {"i": 2, "b": 2},
        ),
        *[
            (dtype, value, rhs, operator.add, reverse, expected_dtype, result)
            for dtype, value, rhs, expected_dtype, result in (
                (
                    pl.List(pl.UInt64),
                    [2**63],
                    -1,
                    pl.List(pl.Int128),
                    [2**63 - 1],
                ),
                (
                    pl.Array(pl.UInt64, 1),
                    [2**63],
                    -1,
                    pl.Array(pl.Int128, 1),
                    [2**63 - 1],
                ),
                (
                    pl.List(pl.Boolean),
                    [True, False],
                    1.5,
                    pl.List(pl.Float64),
                    [2.5, 1.5],
                ),
                (
                    pl.Array(pl.Boolean, 2),
                    [True, False],
                    1.5,
                    pl.Array(pl.Float64, 2),
                    [2.5, 1.5],
                ),
            )
            for reverse in (False, True)
        ],
        *[
            (
                dtype,
                value,
                rhs,
                operator.truediv,
                reverse,
                expected_dtype,
                None if value is None else (2.0 if reverse else 0.5),
            )
            for dtype, value, rhs, expected_dtype in (
                (pl.Null, None, pl.lit(2), pl.Float64),
                (pl.Boolean, True, pl.lit(2), pl.Float64),
                (pl.Boolean, True, pl.lit(2, dtype=pl.Float32), pl.Float32),
            )
            for reverse in (False, True)
        ],
    ],
)
def test_struct_arithmetic_field_dtypes(
    dtype: PolarsDataType,
    value: Any,
    rhs: Any,
    op: Callable[[Any, Any], Any],
    reverse: bool,
    expected_dtype: PolarsDataType,
    result: Any,
) -> None:
    df = pl.LazyFrame({"s": pl.Series([{"a": value}], dtype=pl.Struct({"a": dtype}))})
    expr = op(rhs, pl.col("s")) if reverse else op(pl.col("s"), rhs)
    q = df.select(expr.alias("result"))
    expected = pl.Series(
        "result", [{"a": result}], dtype=pl.Struct({"a": expected_dtype})
    )
    assert q.collect_schema() == {"result": expected.dtype}
    for engine in ("in-memory", "streaming"):
        assert_series_equal(q.collect(engine=engine).to_series(), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("reverse", [False, True])
def test_struct_arithmetic_empty(engine: EngineType, reverse: bool) -> None:
    df = pl.DataFrame({"s": pl.Series([], dtype=pl.Struct({"a": pl.Int64}))})
    expr = 1.5 + pl.col("s") if reverse else pl.col("s") + 1.5
    expected = pl.Series("result", [], dtype=pl.Struct({"a": pl.Float64}))
    q = df.lazy().select(expr.alias("result"))
    assert q.collect_schema() == {"result": expected.dtype}
    assert_series_equal(q.collect(engine=engine).to_series(), expected)


def test_struct_field() -> None:
    df = pl.DataFrame(
        {
            "item": [
                {"name": "John", "age": 30, "car": None},
                {"name": "Alice", "age": 65, "car": "Volvo"},
            ]
        }
    )

    assert df.select(
        pl.col("item").struct.with_fields(
            pl.field("name").str.to_uppercase(), pl.field("car").fill_null("Mazda")
        )
    ).to_dict(as_series=False) == {
        "item": [
            {"name": "JOHN", "age": 30, "car": "Mazda"},
            {"name": "ALICE", "age": 65, "car": "Volvo"},
        ]
    }


def test_struct_field_recognized_as_renaming_expr_16480() -> None:
    q = pl.LazyFrame(
        {
            "foo": "bar",
            "my_struct": [{"x": 1, "y": 2}],
        }
    ).select(pl.col("my_struct").struct.field("x"))

    q = q.select("x")
    assert q.collect().to_dict(as_series=False) == {"x": [1]}


def test_struct_filter_chunked_16498() -> None:
    N = 5
    df_orig1 = pl.DataFrame({"cat_a": ["remove"] * N, "cat_b": ["b"] * N})

    df_orig2 = pl.DataFrame({"cat_a": ["a"] * N, "cat_b": ["b"] * N})

    df = pl.concat([df_orig1, df_orig2], rechunk=False).cast(pl.Categorical)
    df = df.select(pl.struct(pl.all()).alias("s"))
    df = df.filter(pl.col("s").struct.field("cat_a") != pl.lit("remove"))
    assert df.shape == (5, 1)


def test_struct_field_dynint_nullable_16243() -> None:
    pl.select(pl.lit(None).fill_null(pl.struct(42)))


def test_struct_split_16536() -> None:
    df = pl.DataFrame({"struct": [{"a": {"a": {"a": 1}}}], "list": [[1]], "int": [1]})

    df = pl.concat([df, df, df, df], rechunk=False)
    assert df.filter(pl.col("int") == 1).shape == (4, 3)


def test_struct_wildcard_expansion_and_exclude() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2],
            "meta_data": [
                {"system_data": "to_remove", "user_data": "keep"},
                {"user_data": "keep_"},
            ],
        }
    )

    # ensure wildcard expansion is on input
    schema_dtype = (
        df.lazy()
        .select(pl.col("meta_data").struct.with_fields("*"))
        .collect()
        .schema["meta_data"]
    )
    assert schema_dtype.fields == [  # type: ignore[attr-defined]
        pl.Field("system_data", pl.String),
        pl.Field("user_data", pl.String),
        pl.Field("id", pl.Int64),
        pl.Field(
            "meta_data", pl.Struct({"system_data": pl.String, "user_data": pl.String})
        ),
    ]

    with pytest.raises(InvalidOperationError):
        df.lazy().select(
            pl.col("meta_data").struct.with_fields(pl.field("*").exclude("user_data"))
        ).collect()


@pytest.mark.may_fail_cloud  # reason: eager construct
def test_struct_chunked_gather_17603() -> None:
    df = pl.DataFrame(
        {
            "id": [0, 0, 1, 1],
            "a": [0, 1, 2, 3],
        }
    ).select("id", pl.struct("a"))
    df = pl.concat((df, df))

    assert df.select(pl.col("a").map_batches(lambda s: s).over("id")).to_dict(
        as_series=False
    ) == {
        "a": [
            {"a": 0},
            {"a": 1},
            {"a": 2},
            {"a": 3},
            {"a": 0},
            {"a": 1},
            {"a": 2},
            {"a": 3},
        ]
    }


def test_struct_out_nullability_from_arrow() -> None:
    df = pl.DataFrame(pd.DataFrame({"abc": [{"a": 1.0, "b": pd.NA}, pd.NA]}))
    res = df.select(a=pl.col("abc").struct.field("a"))
    assert res.to_dicts() == [{"a": 1.0}, {"a": None}]


def test_empty_struct_raise() -> None:
    with pytest.raises(ValueError):
        pl.struct()


def test_named_exprs() -> None:
    df = pl.DataFrame({"a": 1})
    schema = {"b": pl.Int64}
    res = df.select(pl.struct(schema=schema, b=pl.col("a")))
    assert res.to_dict(as_series=False) == {"b": [{"b": 1}]}
    assert res.schema["b"] == pl.Struct(schema)


def test_struct_outer_nullability_zip_18119() -> None:
    df = pl.Series("int", [0, 1, 2, 3], dtype=pl.Int64).to_frame()
    assert df.lazy().with_columns(
        result=pl.when(pl.col("int") >= 1).then(
            pl.struct(
                a=pl.when(pl.col("int") % 2 == 1).then(True),
                b=pl.when(pl.col("int") >= 2).then(False),
            )
        )
    ).collect().to_dict(as_series=False) == {
        "int": [0, 1, 2, 3],
        "result": [
            None,
            {"a": True, "b": None},
            {"a": None, "b": False},
            {"a": True, "b": False},
        ],
    }


def test_struct_group_by_shift_18107() -> None:
    df_in = pl.DataFrame(
        {
            "group": [1, 1, 1, 2, 2, 2],
            "id": [1, 2, 3, 4, 5, 6],
            "value": [
                {"lon": 20, "lat": 10},
                {"lon": 30, "lat": 20},
                {"lon": 40, "lat": 30},
                {"lon": 50, "lat": 40},
                {"lon": 60, "lat": 50},
                {"lon": 70, "lat": 60},
            ],
        }
    )

    assert df_in.group_by("group", maintain_order=True).agg(
        pl.col("value").shift(-1)
    ).to_dict(as_series=False) == {
        "group": [1, 2],
        "value": [
            [{"lon": 30, "lat": 20}, {"lon": 40, "lat": 30}, None],
            [{"lon": 60, "lat": 50}, {"lon": 70, "lat": 60}, None],
        ],
    }


def test_struct_chunked_zip_18119() -> None:
    dtype = pl.Struct({"x": pl.Null})

    a_dfs = [pl.DataFrame([pl.Series("a", [None] * i, dtype)]) for i in range(5)]
    b_dfs = [pl.DataFrame([pl.Series("b", [None] * i, dtype)]) for i in range(5)]
    mask_dfs = [
        pl.DataFrame([pl.Series("f", [None] * i, pl.Boolean)]) for i in range(5)
    ]

    a = pl.concat([a_dfs[2], a_dfs[2], a_dfs[1]])
    b = pl.concat([b_dfs[4], b_dfs[1]])
    mask = pl.concat([mask_dfs[3], mask_dfs[2]])

    df = pl.concat([a, b, mask], how="horizontal")

    assert_frame_equal(
        df.select(pl.when(pl.col.f).then(pl.col.a).otherwise(pl.col.b)),
        pl.DataFrame([pl.Series("a", [None] * 5, dtype)]),
    )


def test_struct_null_zip() -> None:
    df = pl.Series("int", [], dtype=pl.Struct({"x": pl.Int64})).to_frame()
    assert_frame_equal(
        df.select(pl.when(pl.Series([True])).then(pl.col.int).otherwise(pl.col.int)),
        pl.Series("int", [], dtype=pl.Struct({"x": pl.Int64})).to_frame(),
    )


def test_rename_fields_len_mismatch_error() -> None:
    s = pl.Series("s", [{"a": 1, "b": 2}])

    msg = "struct.rename_fields() argument has a different number of fields than the struct it operates on"
    with pytest.raises(SchemaError, match=re.escape(f"{msg} (1 vs 2).")):
        s.struct.rename_fields(["x"])
    with pytest.raises(SchemaError, match=re.escape(f"{msg} (3 vs 2).")):
        s.struct.rename_fields(["x", "y", "z"])


@pytest.mark.may_fail_cloud  # reason: ZFS
@pytest.mark.parametrize("size", [0, 1, 2, 5, 9, 13, 42])
def test_zfs_construction(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([]))
    assert a.len() == size


@pytest.mark.may_fail_cloud  # reason: ZFS
@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_zfs_unnest(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([])).struct.unnest()
    assert a.height == size
    assert a.width == 0


def test_unnest_zero_field_struct_preserves_height() -> None:
    df = pl.Series("a", [{}, {}, {}, {}, {}], pl.Struct([])).to_frame()
    result = df.unnest("a")
    assert result.shape == (5, 0)


def test_unnest_all_struct_columns() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2],
            "b": [{"x": 1, "y": 2}, {"x": 3, "y": 4}],
            "c": ["foo", "bar"],
            "d": [{"z": 5}, {"z": 6}],
        }
    )
    # Unnest all struct columns by calling without arguments
    result = df.unnest()
    assert result.columns == ["a", "x", "y", "c", "z"]
    assert result["x"].to_list() == [1, 3]
    assert result["y"].to_list() == [2, 4]
    assert result["z"].to_list() == [5, 6]

    # LazyFrame should work the same way
    result_lazy = df.lazy().unnest().collect()
    assert_frame_equal(result, result_lazy)

    # Unnesting when there are no struct columns should return the same dataframe
    df_no_structs = pl.DataFrame({"a": [1, 2], "b": ["foo", "bar"]})
    result = df_no_structs.unnest()
    assert_frame_equal(result, df_no_structs)


@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_zfs_equality(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([]))
    b = pl.Series("a", [{}] * size, pl.Struct([]))

    assert_series_equal(a, b)

    assert_frame_equal(
        a.to_frame(),
        b.to_frame(),
    )


@pytest.mark.may_fail_cloud  # reason: ZFS
def test_zfs_nullable_when_otherwise() -> None:
    a = pl.Series("a", [{}, None, {}, {}, None], pl.Struct([]))
    b = pl.Series("b", [None, {}, None, {}, None], pl.Struct([]))

    df = pl.DataFrame([a, b])

    df = df.select(
        x=pl.when(pl.col.a.is_not_null()).then(pl.col.a).otherwise(pl.col.b),
        y=pl.when(pl.col.a.is_null()).then(pl.col.a).otherwise(pl.col.b),
    )

    assert_series_equal(df["x"], pl.Series("x", [{}, {}, {}, {}, None], pl.Struct([])))
    assert_series_equal(
        df["y"], pl.Series("y", [None, None, None, {}, None], pl.Struct([]))
    )


@pytest.mark.may_fail_cloud  # reason: ZFS
def test_zfs_struct_fns() -> None:
    a = pl.Series("a", [{}], pl.Struct([]))

    assert a.struct.fields == []
    assert a.struct.rename_fields([]).struct.unnest().shape == (1, 0)
    assert_series_equal(a.struct.json_encode(), pl.Series("a", ["{}"], pl.String))


@pytest.mark.parametrize("format", ["binary", "json"])
@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_zfs_serialization_roundtrip(format: SerializationFormat, size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([])).to_frame()

    f = io.BytesIO()
    a.serialize(f, format=format)

    f.seek(0)
    assert_frame_equal(
        a,
        pl.DataFrame.deserialize(f, format=format),
    )


@pytest.mark.may_fail_cloud  # reason: ZFS
@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_zfs_row_encoding(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([]))

    df = pl.DataFrame([a, pl.Series("x", list(range(size)), pl.Int8)])

    gb = df.lazy().group_by(["a", "x"]).agg(pl.all().min()).collect(engine="streaming")

    # We need to ignore the order because the group_by is non-deterministic
    assert_frame_equal(gb, df, check_row_order=False)


@pytest.mark.may_fail_cloud  # reason: eager construct
def test_list_to_struct_19208() -> None:
    df = pl.DataFrame(
        {
            "nested": [
                [{"a": 1}],
                [],
                [{"a": 3}],
            ]
        }
    )
    assert pl.concat([df[0], df[1], df[2]]).select(
        pl.col("nested").list.to_struct(["field_0"])
    ).to_dict(as_series=False) == {
        "nested": [{"field_0": {"a": 1}}, {"field_0": None}, {"field_0": {"a": 3}}]
    }


def test_struct_reverse_outer_validity_19445() -> None:
    assert_series_equal(
        pl.Series([{"a": 1}, None]).reverse(),
        pl.Series([None, {"a": 1}]),
    )


@pytest.mark.parametrize("maybe_swap", [lambda a, b: (a, b), lambda a, b: (b, a)])
def test_struct_eq_missing_outer_validity_19156(
    maybe_swap: Callable[[pl.Series, pl.Series], tuple[pl.Series, pl.Series]],
) -> None:
    # Ensure that lit({'x': NULL}).eq_missing(lit(NULL)) => False
    l, r = maybe_swap(  # noqa: E741
        pl.Series([{"a": None, "b": None}, None]),
        pl.Series([None, {"a": None, "b": None}]),
    )

    assert_series_equal(l.eq_missing(r), pl.Series([False, False]))
    assert_series_equal(l.ne_missing(r), pl.Series([True, True]))

    l, r = maybe_swap(  # noqa: E741
        pl.Series([{"a": None, "b": None}, None]),
        pl.Series([None]),
    )

    assert_series_equal(l.eq_missing(r), pl.Series([False, True]))
    assert_series_equal(l.ne_missing(r), pl.Series([True, False]))

    l, r = maybe_swap(  # noqa: E741
        pl.Series([{"a": None, "b": None}, None]),
        pl.Series([{"a": None, "b": None}]),
    )

    assert_series_equal(l.eq_missing(r), pl.Series([True, False]))
    assert_series_equal(l.ne_missing(r), pl.Series([False, True]))


def test_struct_field_list_eval_17356() -> None:
    df = pl.DataFrame(
        {
            "items": [
                [
                    {"name": "John", "age": 30, "car": None},
                ],
                [
                    {"name": "Alice", "age": 65, "car": "Volvo"},
                ],
            ]
        },
        schema={
            "items": pl.List(
                pl.Struct({"name": pl.String, "age": pl.Int64, "car": pl.String})
            )
        },
    )

    assert df.select(
        pl.col("items").list.eval(
            pl.element().struct.with_fields(
                pl.field("name").str.to_uppercase(), pl.field("car").fill_null("Mazda")
            )
        )
    ).to_dict(as_series=False) == {
        "items": [
            [{"name": "JOHN", "age": 30, "car": "Mazda"}],
            [{"name": "ALICE", "age": 65, "car": "Volvo"}],
        ],
    }


@pytest.mark.parametrize("data", [[1], [[1]], {"a": 1}, [{"a": 1}]])
def test_leaf_list_eq_19613(data: Any) -> None:
    assert not pl.DataFrame([data]).equals(pl.DataFrame([[data]]))


@pytest.mark.may_fail_cloud  # reason: object
def test_nested_object_raises_15237() -> None:
    obj = object()
    df = pl.DataFrame({"a": [obj]})
    with pytest.raises(InvalidOperationError, match="nested objects are not allowed"):
        df.select(pl.struct("a"))


def test_empty_struct_with_fields_21095() -> None:
    df = pl.DataFrame({"a": [{}, {}]})
    assert_frame_equal(
        df.select(pl.col("a").struct.with_fields(a=pl.lit(42, pl.Int64))),
        pl.DataFrame({"a": [{"a": 42}, {"a": 42}]}),
    )
    assert_frame_equal(
        df.select(pl.col("a").struct.with_fields(a=None)),
        pl.DataFrame({"a": [{"a": None}, {"a": None}]}),
    )


def test_cast_to_struct_needs_field_14083() -> None:
    with pytest.raises(
        InvalidOperationError, match="must specify one field in the struct"
    ):
        pl.Series([1], dtype=pl.Int32).cast(pl.Struct)

    with pytest.raises(
        InvalidOperationError, match="must specify one field in the struct"
    ):
        pl.Series([1], dtype=pl.Int32).cast(pl.Struct({"a": pl.UInt8, "b": pl.UInt8}))


@pytest.mark.parametrize(
    "cast_fn",
    [
        lambda lf: lf.select(
            pl.col("s").cast(pl.Struct({"x": pl.Int64, "y": pl.Int64}))
        ),
        lambda lf: lf.cast({"s": pl.Struct({"x": pl.Int64, "y": pl.Int64})}),
    ],
)
def test_struct_cast_strict_field_mismatch_28587(
    cast_fn: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    lf = pl.LazyFrame({"s": [{"a": 1, "b": 2}]})

    with pytest.raises(InvalidOperationError, match="field name mismatch"):
        cast_fn(lf).collect()

    # non-strict is unaffected, still fills unmatched fields with null
    result = lf.select(
        pl.col("s").cast(pl.Struct({"x": pl.Int64, "y": pl.Int64}), strict=False)
    )
    assert result.collect().to_series().to_list() == [{"x": None, "y": None}]


def test_struct_cast_strict_dropped_field_28587() -> None:
    lf = pl.LazyFrame({"s": [{"a": 1, "b": 2}]})
    q = lf.select(pl.col("s").cast(pl.Struct({"a": pl.Int64})))

    with pytest.raises(
        InvalidOperationError, match="structs do not have the same number of fields"
    ):
        q.collect()


@pytest.mark.filterwarnings("ignore:Comparisons with None always result in null.")
def test_zip_outer_validity_infinite_recursion_21267() -> None:
    s = pl.Series("x", [None, None], pl.Struct({"f": pl.Null}))
    assert_series_equal(
        s.to_frame().select(pl.col.x.__eq__(None)).to_series(),
        pl.Series("x", [None, None], pl.Boolean),
    )


@pytest.mark.parametrize("empty_as_null", [False, True])
def test_struct_arithmetic_broadcast_21376(empty_as_null: bool) -> None:
    df = pl.DataFrame(
        {
            "struct1": [{"low": 1, "mid": 2, "up": 3}],
            "list_struct": [
                [{"low": 1, "mid": 2, "up": 3}, {"low": 1, "mid": 2, "up": 3}]
            ],
        }
    )
    expected = pl.DataFrame(
        {
            "add_struct": [{"low": 2, "mid": 4, "up": 6}] * 2,
        }
    )
    out = (
        df.with_row_index()
        .explode("list_struct", empty_as_null=empty_as_null)
        .select((pl.col("struct1") + pl.col("list_struct")).alias("add_struct"))
    )
    assert_frame_equal(out, expected)


def test_struct_cast_string_multiple_chunks_21650() -> None:
    df = pl.DataFrame({"a": [{"a": 1, "b": 2}]})
    df = pl.concat([df, df], rechunk=False)
    result = df.select(pl.col("a").cast(pl.String))
    expected = pl.DataFrame({"a": ["{1,2}", "{1,2}"]})
    assert_frame_equal(result, expected)


def test_struct_nulls_in_equality_23527() -> None:
    df = pl.DataFrame({"a": [False, False, False, None, True, True]})
    df_struct = df.with_columns(pl.struct(["a"]).alias("a"))
    out = df_struct.with_columns(
        (pl.col("a") == pl.col("a").shift(1)).fill_null(False).alias("a")
    )
    expected = pl.DataFrame({"a": [False, True, True, False, False, True]})
    assert_frame_equal(out, expected)


def test_struct_null_propagation_23955() -> None:
    df = pl.DataFrame({"a": [{"b": None}, None]})
    df = df.with_columns(
        c=pl.col("a").struct.with_fields(
            pl.field("b").fill_null(pl.lit(10, dtype=pl.Int32))
        )
    )
    df = df.with_columns(d=pl.col("c").struct.field("b")).select(pl.col("d"))
    assert_frame_equal(df, pl.DataFrame({"d": [10, None]}, schema={"d": pl.Int32}))


def test_struct_notagg_partial_sort_24499() -> None:
    df = pl.DataFrame({"g": [10, 10, 10], "a": [2, 1, 3], "b": [5, 4, 6]})

    # lhs
    out = df.group_by("g").agg(pl.struct(pl.col("a").sort(), pl.col("b")))
    expected = pl.DataFrame(
        {"g": [10], "a": [[{"a": 1, "b": 5}, {"a": 2, "b": 4}, {"a": 3, "b": 6}]]}
    )
    assert_frame_equal(out, expected)

    # rhs
    out = df.group_by("g").agg(pl.struct(pl.col("a"), pl.col("b").sort()))
    expected = pl.DataFrame(
        {"g": [10], "a": [[{"a": 2, "b": 4}, {"a": 1, "b": 5}, {"a": 3, "b": 6}]]}
    )
    assert_frame_equal(out, expected)

    # both
    out = df.group_by("g").agg(pl.struct(pl.col("a").sort(), pl.col("b").sort()))
    expected = pl.DataFrame(
        {"g": [10], "a": [[{"a": 1, "b": 4}, {"a": 2, "b": 5}, {"a": 3, "b": 6}]]}
    )
    assert_frame_equal(out, expected)


def test_struct_reverse_chunked_25269() -> None:
    s = pl.Series([None, {"a": None}])
    assert_series_equal(
        pl.concat([s.head(1), s.tail(1)]).reverse(), pl.Series([{"a": None}, None])
    )


def test_struct_equal_missing_null_25360() -> None:
    lf = pl.LazyFrame({"a": [{"x": 0}]})

    q1 = lf.select(a1=pl.col.a.slice(1, 1).first())
    q2 = lf.group_by(pl.lit(1)).agg(a2=pl.col.a.slice(1, 1).first()).drop("literal")

    q = pl.concat([q1, q2], how="horizontal").collect()

    result = q.select(
        eq=pl.col.a1.eq(pl.col.a2),
        eq_missing=pl.col.a1.eq_missing(pl.col.a2),
        ne=pl.col.a1.ne(pl.col.a2),
        ne_missing=pl.col.a1.ne_missing(pl.col.a2),
    )

    assert_frame_equal(
        result,
        pl.select(
            eq=pl.lit(None, pl.Boolean),
            eq_missing=True,
            ne=pl.lit(None, pl.Boolean),
            ne_missing=False,
        ),
    )


@pytest.mark.parametrize(
    ("eval", "expected"),
    [
        (
            pl.field("x"),
            pl.DataFrame({"x": [10, 20, 30]}),
        ),
        (
            pl.col("a"),
            pl.DataFrame({"x": [10, 20, 30], "a": [1, 2, 3]}),
        ),
        (
            pl.col("a").alias("x"),
            pl.DataFrame({"x": [1, 2, 3]}),
        ),
        (
            pl.col("a").alias("z"),
            pl.DataFrame({"x": [10, 20, 30], "z": [1, 2, 3]}),
        ),
        (
            pl.field("x") + 1,
            pl.DataFrame({"x": [11, 21, 31]}),
        ),
        (
            pl.field("x").alias("z") + 1,
            pl.DataFrame({"x": [10, 20, 30], "z": [11, 21, 31]}),
        ),
        (
            pl.col("a") + pl.field("x"),
            pl.DataFrame({"x": [10, 20, 30], "a": [11, 22, 33]}),
        ),
        (
            pl.field("x") + pl.col("a"),
            pl.DataFrame({"x": [11, 22, 33]}),
        ),
        (
            pl.col("a").alias("z") + pl.field("x"),
            pl.DataFrame({"x": [10, 20, 30], "z": [11, 22, 33]}),
        ),
        (
            pl.field("x").alias("z") + pl.col("a"),
            pl.DataFrame({"x": [10, 20, 30], "z": [11, 22, 33]}),
        ),
    ],
)
@pytest.mark.parametrize("inject_none", [True, False])
@pytest.mark.parametrize("select", [True, False])
def test_struct_with_fields_col_and_field_alias(
    eval: pl.Expr, expected: pl.DataFrame, inject_none: bool, select: bool
) -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "s": [{"x": 10}, {"x": 20}, {"x": 30}]})

    if inject_none:
        df = df.select(
            pl.when(pl.arange(0, pl.len()) != 1).then(pl.all()).otherwise(None)
        )
        expected = expected.select(
            pl.when(pl.arange(0, pl.len()) != 1).then(pl.all()).otherwise(None)
        )

    out = (
        df.select(pl.col.s.struct.with_fields(eval))
        if select
        else df.with_columns(pl.col.s.struct.with_fields(eval))
    )

    out = df.select(pl.col.s.struct.with_fields(eval))
    out = out.select(pl.col.s.struct.unnest())
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("eval", "expected"),
    [
        (
            pl.col("a").cum_sum(),
            pl.DataFrame({"x": [10, 20, None], "a": [1, 3, None]}),
        ),
        (
            pl.field("x").cum_sum(),
            pl.DataFrame({"x": [10, 30, None]}),
        ),
        (
            pl.col("a").cum_sum() + pl.field("x"),
            pl.DataFrame({"x": [10, 20, None], "a": [11, 23, None]}),
        ),
        (
            pl.field("x").cum_sum() + pl.col("a"),
            pl.DataFrame({"x": [11, 32, None]}),
        ),
        (
            pl.col("a").cum_sum() + pl.field("x").first(),
            pl.DataFrame({"x": [10, 20, None], "a": [11, 13, None]}),
        ),
        (
            pl.field("x").cum_sum() + pl.col("a").first(),
            pl.DataFrame({"x": [11, 31, None]}),
        ),
        (
            pl.col("a").reverse().cum_sum() + pl.field("x"),
            pl.DataFrame({"x": [10, 20, None], "a": [13, 25, None]}),
        ),
        (
            pl.field("x").reverse().cum_sum() + pl.col("a"),
            pl.DataFrame({"x": [None, 22, None]}),
        ),
    ],
)
@pytest.mark.parametrize("select", [True, False])
def test_struct_with_fields_non_elementwise(
    eval: pl.Expr, expected: pl.DataFrame, select: bool
) -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "s": [{"x": 10}, {"x": 20}, None]})

    out = (
        df.select(pl.col.s.struct.with_fields(eval))
        if select
        else df.with_columns(pl.col.s.struct.with_fields(eval))
    )

    out = df.select(pl.col.s.struct.with_fields(eval))
    assert out["s"].has_nulls()

    out = out.select(pl.col.s.struct.unnest())
    assert_frame_equal(out, expected)


def test_struct_with_fields_multiple() -> None:
    df = pl.DataFrame(
        {"a": [1, 2, 3, None], "s": [{"x": 10}, {"x": 20}, {"x": 30}, None]}
    )
    e1 = pl.col("a")
    e2 = pl.field("x")
    e3 = pl.field("x").cum_sum().alias("y") + pl.col("a")
    e4 = pl.field("x").reverse().alias("z") + pl.col("a")

    out = df.select(pl.col.s.struct.with_fields(e1, e2, e3, e4))
    assert out["s"].has_nulls()

    out = out.select(pl.col.s.struct.unnest())
    expected = pl.DataFrame(
        {
            "x": [10, 20, 30, None],
            "a": [1, 2, 3, None],
            "y": [11, 32, 63, None],
            "z": [None, 32, 23, None],
        }
    )
    assert_frame_equal(out, expected)


def test_struct_with_fields_non_deterministic_24568() -> None:
    df = pl.DataFrame({"x": [-1, -2, -2]})

    unique_rows = pl.DataFrame({})
    for _ in range(10):
        out = df.select(
            pl.col("x").value_counts().struct.with_fields(pl.field("count") * 2)
        )
        out = out.select(pl.col.x.struct.unnest())
        unique_rows = unique_rows.vstack(out).unique()

    assert len(unique_rows) == 2


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            pl.field("x"),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 10}, {"x": 20}], [{"x": 30}]]}),
        ),
        (
            pl.col("a").alias("x"),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 1}, {"x": 2}], [{"x": 5}]]}),
        ),
        (
            pl.field("x") + pl.lit(1),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 11}, {"x": 21}], [{"x": 31}]]}),
        ),
        (
            pl.field("x") + pl.col("a") + pl.lit(1),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 12}, {"x": 23}], [{"x": 36}]]}),
        ),
        (
            pl.field("x") + pl.col("a").cum_sum(),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 11}, {"x": 23}], [{"x": 35}]]}),
        ),
        (
            pl.field("x").cum_sum() + pl.col("a"),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 11}, {"x": 32}], [{"x": 35}]]}),
        ),
        (
            pl.field("x") + pl.col("a").reverse(),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 12}, {"x": 21}], [{"x": 35}]]}),
        ),
        (
            pl.field("x").reverse() + pl.col("a"),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 21}, {"x": 12}], [{"x": 35}]]}),
        ),
        (
            pl.field("x") + pl.col("a").last(),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 12}, {"x": 22}], [{"x": 35}]]}),
        ),
        (
            pl.field("x").last() + pl.col("a"),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 21}, {"x": 22}], [{"x": 35}]]}),
        ),
        (
            pl.field("x").first() + pl.col("a").last(),
            pl.DataFrame({"g": [10, 20], "s": [[{"x": 12}, {"x": 12}], [{"x": 35}]]}),
        ),
    ],
)
@pytest.mark.parametrize("maintain_order", [False, True])
def test_struct_with_fields_group_by(
    expr: pl.Expr, expected: pl.DataFrame, maintain_order: bool
) -> None:
    df = pl.DataFrame(
        {"g": [10, 10, 20], "a": [1, 2, 5], "s": [{"x": 10}, {"x": 20}, {"x": 30}]}
    )
    q = (
        df.lazy()
        .group_by(pl.col("g"), maintain_order=maintain_order)
        .agg(pl.col("s").struct.with_fields(expr))
    )
    assert_frame_equal(q.collect(), expected, check_row_order=maintain_order)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            pl.field("x"),
            pl.DataFrame({"g": [10, 20], "s": [{"x": 10}, {"x": 30}]}),
        ),
        (
            pl.field("x") + pl.col("a").last(),
            pl.DataFrame({"g": [10, 20], "s": [{"x": 12}, {"x": 35}]}),
        ),
        (
            pl.field("x").cum_sum(),
            pl.DataFrame({"g": [10, 20], "s": [{"x": 10}, {"x": 30}]}),
        ),
        (
            pl.field("x").reverse(),
            pl.DataFrame({"g": [10, 20], "s": [{"x": 10}, {"x": 30}]}),
        ),
    ],
)
@pytest.mark.parametrize("maintain_order", [False, True])
def test_struct_with_fields_group_by_scalar(
    expr: pl.Expr, expected: pl.DataFrame, maintain_order: bool
) -> None:
    df = pl.DataFrame(
        {"g": [10, 10, 20], "a": [1, 2, 5], "s": [{"x": 10}, {"x": 20}, {"x": 30}]}
    )
    q = (
        df.lazy()
        .group_by(pl.col("g"), maintain_order=maintain_order)
        .agg(pl.col("s").first().struct.with_fields(expr))
    )
    assert_frame_equal(q.collect(), expected, check_row_order=maintain_order)


def test_struct_with_fields_group_by_literal() -> None:
    df = pl.DataFrame({"g": [10, 10, 20]})
    lit_x42 = pl.lit({"x": 42}, dtype=pl.Struct({"x": pl.Int64}))

    q = (
        df.lazy()
        .group_by(pl.col("g"))
        .agg(
            lit_x42.alias("s").struct.with_fields(pl.lit(43).cast(pl.Int64).alias("x"))
        )
    )
    expected = pl.DataFrame({"g": [10, 20], "s": [{"x": 43}, {"x": 43}]})
    assert_frame_equal(q.collect(), expected, check_row_order=False)

    q = (
        df.lazy()
        .group_by(pl.col("g"))
        .agg(lit_x42.alias("s").struct.with_fields(pl.field("x")))
    )
    expected = pl.DataFrame({"g": [10, 20], "s": [{"x": 42}, {"x": 42}]})
    assert_frame_equal(q.collect(), expected, check_row_order=False)


def test_struct_with_fields_raises_on_duplicate_field_25207() -> None:
    df = pl.DataFrame({"a": [1], "s": [{"x": 1}]})
    with pytest.raises(DuplicateError):
        df.select(pl.col.s.struct.with_fields(pl.col.a + 1, pl.col.a - 1))


@pytest.mark.parametrize("selector", [pl.selectors.struct(), pl.col("*")])
def test_struct_with_fields_selector_24687(selector: pl.Expr) -> None:
    df = pl.DataFrame(
        {
            "s": [{"a": 1, "b": 1}, {"a": 3, "b": 3}, None],
            "t": [{"a": 1, "b": 1}, {"a": 3, "b": 3}, None],
        }
    )
    expr = pl.field("b").replace(3, 33)
    expected = df
    for name in ["s", "t"]:
        expected = expected.with_columns(pl.col(name).struct.with_fields(expr))

    out = df.select(selector.struct.with_fields(expr))
    assert_frame_equal(out, expected)


def test_struct_with_fields_non_len_preserving() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "s": [{"x": 10}, {"x": 10}, {"x": 30}]})
    out = df.select(
        pl.col.s.unique(maintain_order=True).struct.with_fields(pl.field("x") * 2)
    ).select(pl.col.s.struct.unnest())
    expected = pl.DataFrame({"x": [20, 60]})
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("struct", "field", "expected"),
    [
        (pl.struct("a").first(), pl.col("v").get(1), [{"a": 1, "val": 20}]),
        (pl.struct("a").first(), pl.col("v").sum(), [{"a": 1, "val": 60}]),
        (
            pl.struct("a").first(),
            pl.field("a") + pl.col("v").sum(),
            [{"a": 1, "val": 61}],
        ),
        (
            pl.struct("a").first(),
            pl.field("a").sum() + pl.col("v").sum(),
            [{"a": 1, "val": 61}],
        ),
        (
            pl.struct("a").filter(pl.col("a") > 1),
            pl.field("a") * pl.col("v").sum(),
            [{"a": 2, "val": 120}, {"a": 3, "val": 180}],
        ),
        (
            pl.struct("a").first(),
            pl.struct("v").struct.eval(pl.field("v") + 1).first(),
            [{"a": 1, "val": {"v": 11}}],
        ),
    ],
)
def test_struct_with_fields_reads_frame_aggregate(
    struct: pl.Expr, field: pl.Expr, expected: list[dict[str, Any]]
) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "v": [10, 20, 30]})
    out = lf.select(struct.struct.with_fields(val=field).alias("s")).collect()
    assert out["s"].to_list() == expected


def test_struct_with_fields_unit_struct_full_height_field_raises() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "v": [10, 20, 30]})
    q = lf.select(pl.struct("a").first().struct.with_fields(val=pl.col("v")))
    with pytest.raises(ShapeError, match="matching or unit length"):
        q.collect()


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ((pl.field("a").first() + pl.col("v").sum()).sum(), [7, 7, 7]),
        (pl.field("a").shift(pl.col("v").first()), [None, 3, 1]),
        (pl.col("v").head(2).get(pl.field("a").min()), [2, 2, 2]),
    ],
)
def test_struct_with_fields_full_height_mixes_heights(
    field: pl.Expr, expected: list[int | None]
) -> None:
    lf = pl.LazyFrame({"a": [3, 1, 2], "v": [1, 2, 1]})
    out = lf.select(pl.struct("a").struct.with_fields(val=field)).collect()
    assert out["a"].struct.field("val").to_list() == expected


def test_struct_with_fields_full_height_streams() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "v": [10, 20, 30]})
    q = lf.select(pl.struct("a").struct.with_fields(val=pl.col("v").sum()))
    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "in-memory-map" not in dot


def test_struct_with_fields_projection_pushdown() -> None:
    df = pl.DataFrame({"a": [1], "b": [2]})
    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    q = (
        pl.scan_parquet(f)
        .with_columns(s=pl.struct("a"))
        .select(pl.col.s.struct.with_fields("b"))
    )
    out = q.collect().select(pl.col.s.struct.unnest())
    assert_frame_equal(out, df)


def test_struct_with_fields_nested_list_contains_struct() -> None:
    df = pl.DataFrame(
        {
            "s": [[{"a": 1, "b": 1}, {"a": 2, "b": 3}, None], None],
        }
    )
    q = df.lazy().select(
        pl.col.s.list.eval(pl.element().struct.with_fields(pl.field("a").cum_sum()))
    )
    out = q.collect()
    expected = pl.DataFrame(
        {
            "s": [[{"a": 1, "b": 1}, {"a": 3, "b": 3}, None], None],
        }
    )
    assert_frame_equal(out, expected)


def test_struct_with_fields_nested_struct_contains_list() -> None:
    df = pl.DataFrame(
        {
            "s": [{"a": 1, "b": [1, 2]}, {"a": 3, "b": [3, None]}, None],
        }
    )
    q = df.lazy().select(
        pl.col.s.struct.with_fields(
            pl.field("b").list.eval(pl.element() * pl.element())
        )
    )
    out = q.collect()
    expected = pl.DataFrame(
        {
            "s": [{"a": 1, "b": [1, 4]}, {"a": 3, "b": [9, None]}, None],
        }
    )
    assert_frame_equal(out, expected)


def test_struct_with_fields_nested_struct_contains_struct() -> None:
    df = pl.DataFrame(
        {
            "n": [1, 2, 3, 4, 5],
            "s": [
                {"a": 1, "b": {"b_x": 1, "b_y": 1}},
                {"a": 2, "b": {"b_x": 2, "b_y": 2}},
                {"a": 3, "b": {"b_x": 3, "b_y": None}},
                {"a": 4, "b": None},
                None,
            ],
        }
    )
    q = df.lazy().select(
        pl.col.s.struct.with_fields(
            pl.field("b").struct.with_fields(
                pl.field("b_x").cum_sum().alias("b_z") + pl.field("b_y") + pl.col("n")
            )
        )
    )
    out = q.collect()
    expected = pl.DataFrame(
        {
            "s": [
                {"a": 1, "b": {"b_x": 1, "b_y": 1, "b_z": 3}},
                {"a": 2, "b": {"b_x": 2, "b_y": 2, "b_z": 7}},
                {"a": 3, "b": {"b_x": 3, "b_y": None, "b_z": None}},
                {"a": 4, "b": None},
                None,
            ],
        }
    )
    assert_frame_equal(out, expected)


def test_struct_with_fields_chained() -> None:
    df = pl.DataFrame({"a": [1, 2, None], "s": [{"x": 10}, {"x": 20}, None]})
    q = df.lazy().select(
        pl.col.s.struct.with_fields(
            pl.field("x").cum_sum() + pl.col.a
        ).struct.with_fields(pl.field("x").cum_sum() + pl.col.a)
    )
    expected = pl.DataFrame({"s": [{"x": 12}, {"x": 45}, None]})
    assert_frame_equal(q.collect(), expected)


def test_struct_with_fields_order_observe() -> None:
    df = pl.DataFrame({"a": [1, 1, 2]})
    q = (
        df.lazy()
        .sort(pl.col.a)
        .select(pl.col.a.value_counts().struct.with_fields(pl.field("count") * 2))
    )
    assert "SORT" not in q.explain()


def test_join_general_error() -> None:
    lhs = pl.DataFrame({"x": [1, 2, 3]})
    rhs = pl.DataFrame({"x": ["a", "b", "c"]})

    with pytest.raises(
        pl.exceptions.SchemaError,
        match=r"datatypes of join keys don't match - `x`: i64 on left does not match `x`: str on right",
    ):
        lhs.join(rhs, on="x")


def test_join_struct_error_lazy_26276() -> None:
    lhs = pl.DataFrame({"x": [{"a": 1, "b": 2}]}).lazy()
    rhs = pl.DataFrame({"x": [{"b": 2, "a": 1}]}).lazy()

    with pytest.raises(pl.exceptions.SchemaError, match=r"struct \{.*\}"):
        lhs.join(rhs, on="x").collect()


def test_from_dicts_mixed_struct_schema_raises_not_panics_27170() -> None:
    records = [{"id": f"id_{i}", "vals": [{"value": i}]} for i in range(200)]
    records += [{"id": f"bad_{i}", "vals": [{"value": {"key": i}}]} for i in range(5)]

    with pytest.raises(ComputeError):
        pl.DataFrame(records)


def test_with_fields_optimize_expr_fused_multiply_add_27233() -> None:
    df = pl.DataFrame({"s": [{"x": 10, "y": 11}, {"x": 20, "y": 21}]})

    out = df.select(
        pl.col.s.struct.with_fields(fma=pl.field("x") * pl.lit(2) + pl.field("y"))
    )
    expected = pl.concat(
        [df.unnest("s"), pl.DataFrame({"fma": [31, 61]})],
        how="horizontal",
    )
    assert_frame_equal(out.unnest("s"), expected)


def test_with_fields_agglist_in_over_unary_28674() -> None:
    lf = pl.LazyFrame(
        {
            "g": ["a", "a", "b", "a", "b", "b"],
            "x": [1, 2, 10, 3, 20, 30],
        }
    )

    s = pl.struct(v=pl.col("x").cum_sum())
    ext = s.struct.with_fields(pl.field("v").abs().alias("abs"))

    out = lf.select("g", ext.over("g")).collect()

    ref = pl.struct(s.struct.field("v"), s.struct.field("v").abs().alias("abs"))
    expected = lf.select("g", ref.over("g")).collect()

    assert_frame_equal(out, expected)


def test_with_fields_agglist_in_over_binary_28674() -> None:
    lf = pl.LazyFrame(
        {
            "g": ["a", "a", "b", "a", "b", "b"],
            "x": [1, 2, 10, 3, 20, 30],
        }
    )

    s = pl.struct(v=pl.col("x").cum_sum())
    ext = s.struct.with_fields((pl.field("v") * 2).alias("double"))

    out = lf.select("g", ext.over("g")).collect()

    ref = pl.struct(s.struct.field("v"), (s.struct.field("v") * 2).alias("double"))
    expected = lf.select("g", ref.over("g")).collect()

    assert_frame_equal(out, expected)


def test_struct_with_fields_agglist_nulls_28674() -> None:

    lf = pl.LazyFrame({"g": ["a", "b", "a", "b"], "x": [1, None, None, 20]})
    s = pl.struct(v=pl.col("x").cum_sum())
    ext = s.struct.with_fields(pl.field("v").abs().alias("abs"))

    out = lf.select("g", ext.over("g").alias("m")).collect().unnest("m")
    expected = pl.DataFrame(
        {
            "g": ["a", "b", "a", "b"],
            "v": [1, None, None, 20],
            "abs": [1, None, None, 20],
        }
    )

    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    "op",
    [
        lambda x: x.sqrt(),
        lambda x: x.cbrt(),
        lambda x: x.pct_change(),
        lambda x: x.ewm_mean(alpha=0.5),
        lambda x: x.ewm_std(alpha=0.5),
        lambda x: x.ewm_var(alpha=0.5),
        lambda x: x.ewm_sum(alpha=0.5),
    ],
    ids=["sqrt", "cbrt", "pct_change", "ewm_mean", "ewm_std", "ewm_var", "ewm_sum"],
)
def test_numeric_op_on_struct_raises_28563(op: Any) -> None:
    with pytest.raises(InvalidOperationError):
        op(pl.Series("a", [{"x": 1}]))

    lf = pl.LazyFrame({"meta": [{"id": 1}, {"id": 2}]})
    with pytest.raises(InvalidOperationError):
        lf.select(op(pl.col("meta"))).collect()


# `struct.eval` is available both as an expression and on `Series`; tests that only
# reference struct fields (and no outer columns) are run against both.
def _eval_via_expr(df: pl.DataFrame, *exprs: Any, **named_exprs: Any) -> pl.DataFrame:
    return df.select(pl.col.s.struct.eval(*exprs, **named_exprs))


def _eval_via_series(df: pl.DataFrame, *exprs: Any, **named_exprs: Any) -> pl.DataFrame:
    return df.get_column("s").struct.eval(*exprs, **named_exprs).to_frame()


parametrize_struct_eval = pytest.mark.parametrize(
    "struct_eval", [_eval_via_expr, _eval_via_series], ids=["expr", "series"]
)


@parametrize_struct_eval
def test_struct_eval(struct_eval: Any) -> None:
    df = pl.DataFrame(
        {"s": [{"field_1": [1, 2, 3]}]},
        schema={"s": pl.Struct({"field_1": pl.List(pl.Int64)})},
    )
    out = struct_eval(df, pl.field("field_1").list.sum().alias("field_1_total"))
    expected = pl.DataFrame(
        {"s": [{"field_1_total": 6}]},
        schema={"s": pl.Struct({"field_1_total": pl.Int64})},
    )

    assert out.schema == expected.schema
    assert_frame_equal(out, expected)


@parametrize_struct_eval
def test_struct_eval_drops_unselected_fields(struct_eval: Any) -> None:
    df = pl.DataFrame({"s": [{"x": 1, "y": 2, "z": 3}, {"x": 4, "y": 5, "z": 6}]})

    out = struct_eval(df, pl.field("y"))
    expected = pl.DataFrame({"s": [{"y": 2}, {"y": 5}]})
    assert_frame_equal(out, expected)

    # Compare against `with_fields`, which retains the unselected fields.
    out = df.select(pl.col.s.struct.with_fields(pl.field("y")))
    assert_frame_equal(out, df)


def test_struct_eval_field_order_and_rename() -> None:
    df = pl.DataFrame({"a": [10, 20], "s": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]})

    out = df.select(
        pl.col.s.struct.eval(
            pl.field("y").alias("first"),
            pl.field("x").alias("second"),
            third=pl.field("x") * pl.col("a"),
        )
    )
    expected = pl.DataFrame(
        {
            "s": [
                {"first": 2, "second": 1, "third": 10},
                {"first": 4, "second": 3, "third": 60},
            ]
        }
    )
    assert_frame_equal(out, expected)


@parametrize_struct_eval
def test_struct_eval_empty(struct_eval: Any) -> None:
    df = pl.DataFrame({"s": [{"x": 1}, {"x": 2}, {"x": 3}]})

    out = struct_eval(df)
    expected = pl.DataFrame({"s": [{}, {}, {}]}, schema={"s": pl.Struct({})})

    assert out.schema == expected.schema
    assert out.height == df.height
    assert_frame_equal(out, expected)


@parametrize_struct_eval
def test_struct_eval_preserves_outer_validity(struct_eval: Any) -> None:
    df = pl.DataFrame({"s": [{"x": 1, "y": 2}, None, {"x": 3, "y": 4}]})

    out = struct_eval(df, pl.field("x") * 2)
    expected = pl.DataFrame({"s": [{"x": 2}, None, {"x": 6}]})
    assert_frame_equal(out, expected)


def test_struct_eval_non_elementwise() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "s": [{"x": 10}, {"x": 20}, {"x": 30}]})

    out = df.select(
        pl.col.s.struct.eval(pl.field("x").cum_sum(), pl.col("a").reverse())
    )
    expected = pl.DataFrame(
        {"s": [{"x": 10, "a": 3}, {"x": 30, "a": 2}, {"x": 60, "a": 1}]}
    )
    assert_frame_equal(out, expected)


def test_struct_duplicate_field_names_raise() -> None:
    with pytest.raises(DuplicateError, match="multiple fields with name 'a'"):
        pl.Struct([pl.Field("a", pl.Int64), pl.Field("a", pl.String)])

    lf = pl.LazyFrame({"s": [{"a": 1, "b": 2}]})
    with pytest.raises(DuplicateError, match="multiple fields with name 'a'"):
        lf.select(pl.col.s.struct.rename_fields(["a", "a"])).collect_schema()
    with pytest.raises(DuplicateError, match="multiple fields with name 'z'"):
        lf.select(pl.col.s.name.map_fields(lambda _: "z")).collect_schema()


def test_struct_eval_raises_on_duplicate_field() -> None:
    df = pl.DataFrame({"a": [1], "s": [{"x": 1}]})
    with pytest.raises(DuplicateError):
        df.select(pl.col.s.struct.eval(pl.col.a + 1, pl.col.a - 1))


def test_struct_eval_raises_on_non_struct() -> None:
    df = pl.DataFrame({"a": [1]})
    with pytest.raises(InvalidOperationError, match=r"struct\.eval"):
        df.select(pl.col.a.struct.eval(pl.field("x")))


def test_struct_eval_group_by() -> None:
    lf = pl.LazyFrame(
        {
            "g": ["a", "b", "a", "b"],
            "s": [{"x": 1, "y": 1}, {"x": 2, "y": 2}, {"x": 3, "y": 3}, None],
        }
    )
    q = lf.group_by("g").agg(pl.col.s.struct.eval(pl.field("x") * 2))
    out = q.collect().sort("g")
    expected = pl.DataFrame(
        {"g": ["a", "b"], "s": [[{"x": 2}, {"x": 6}], [{"x": 4}, None]]}
    )
    assert_frame_equal(out, expected)


def test_struct_eval_over() -> None:
    lf = pl.LazyFrame({"g": ["a", "b", "a", "b"], "x": [1, 10, 2, 20]})
    s = pl.struct(v=pl.col("x"), w=pl.col("x"))
    q = lf.select(pl.col("g"), s.struct.eval(pl.field("v").cum_sum()).over("g"))
    out = q.collect()
    expected = pl.DataFrame(
        {"g": ["a", "b", "a", "b"], "v": [{"v": 1}, {"v": 10}, {"v": 3}, {"v": 30}]}
    )
    assert_frame_equal(out, expected)


@parametrize_struct_eval
def test_struct_eval_nested(struct_eval: Any) -> None:
    df = pl.DataFrame(
        {"s": [{"a": 1, "b": {"c": 2, "d": 3}}, {"a": 4, "b": {"c": 5, "d": 6}}]}
    )
    out = struct_eval(df, pl.field("b").struct.eval(pl.field("d") * 10))
    expected = pl.DataFrame({"s": [{"b": {"d": 30}}, {"b": {"d": 60}}]})
    assert_frame_equal(out, expected)


def test_struct_eval_in_list_eval() -> None:
    df = pl.DataFrame({"s": [[{"a": 1, "b": 1}, {"a": 2, "b": 3}, None], None]})
    q = df.lazy().select(
        pl.col.s.list.eval(pl.element().struct.eval(pl.field("a").cum_sum()))
    )
    expected = pl.DataFrame({"s": [[{"a": 1}, {"a": 3}, None], None]})
    assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize(
    "expr",
    [
        pl.field("a").explode(),
        pl.field("a").list.get(0).filter(pl.field("a").list.len() > 1),
        pl.field("a").slice(0, 1),
        pl.field("a").head(1),
        pl.field("a").list.len().sum().over(pl.len(), mapping_strategy="explode"),
    ],
    ids=["explode", "filter", "slice", "head", "over_explode"],
)
@pytest.mark.parametrize("variant", ["eval", "with_fields"])
def test_struct_eval_forbid_non_length_preserving(expr: pl.Expr, variant: str) -> None:
    df = pl.DataFrame({"s": [{"a": [0, 1]}]})
    struct_expr = getattr(pl.col.s.struct, variant)(expr.alias("a"))

    with pytest.raises(
        InvalidOperationError,
        match=rf"`struct\.{variant}` is not allowed with non-length preserving",
    ):
        df.lazy().select(struct_expr).collect()


@pytest.mark.parametrize(
    "expr",
    [
        pl.field("a").list.sum(),
        pl.field("a").list.sum().first(),
        pl.lit(1),
        pl.int_range(0, pl.len()),
        pl.field("a").list.len().reverse(),
        pl.repeat(1, pl.len()),
        pl.field("a").list.len().gather(0),
        pl.field("a").list.len().map_batches(lambda s: s * 2),
        pl.field("a").list.len().search_sorted(pl.field("a").list.len()),
        pl.fold(
            acc=pl.lit(0),
            function=operator.add,
            exprs=[pl.field("a").list.len(), pl.field("a").list.sum()],
        ),
        pl.reduce(
            function=operator.add,
            exprs=[pl.field("a").list.len(), pl.field("a").list.sum()],
        ),
    ],
    ids=[
        "elementwise",
        "scalar",
        "literal",
        "range",
        "length_preserving",
        "repeat",
        "gather_scalar",
        "map_batches",
        "search_sorted",
        "fold",
        "reduce",
    ],
)
@pytest.mark.parametrize("variant", ["eval", "with_fields"])
def test_struct_eval_allows_length_preserving(expr: pl.Expr, variant: str) -> None:
    # An expression whose height is not statically known is not the same as one that
    # changes the height; only the latter may be rejected. See the "forbid" test above.
    df = pl.DataFrame({"s": [{"a": [0, 1]}, {"a": [2]}]})
    out = df.select(getattr(pl.col.s.struct, variant)(expr.alias("r")))
    assert out.height == df.height

    dtype = out.schema["s"]
    assert isinstance(dtype, pl.Struct)
    assert "r" in dtype.to_schema()


@pytest.mark.parametrize(
    "input_expr",
    [pl.col.s, pl.col.s.sort(), pl.col.s.unique(maintain_order=True)],
    ids=["elementwise", "sort", "unique"],
)
def test_struct_eval_empty_non_elementwise_input(input_expr: pl.Expr) -> None:
    # A non-elementwise input takes a different lowering path in the streaming engine,
    # where an empty projection used to build an `as_struct` without any fields.
    lf = pl.LazyFrame({"s": [{"x": 10}, {"x": 10}, None]})
    q = lf.select(input_expr.struct.eval())

    assert q.collect_schema() == pl.Schema({"s": pl.Struct({})})
    out = q.collect()
    assert out.schema == pl.Schema({"s": pl.Struct({})})
    # The field-less struct keeps the height and the outer validity of the input.
    assert out.height == lf.select(input_expr).collect().height
    assert out["s"].null_count() == 1


def test_struct_when_then_after_parquet_roundtrip_29815() -> None:
    buf = io.BytesIO()
    pl.DataFrame(
        {
            "order": [
                {"status": "shipped", "tracking": ["TRK123"]},
                {"status": "pending", "tracking": []},
            ]
        }
    ).write_parquet(buf)
    buf.seek(0)
    df = pl.read_parquet(buf)

    out = df.select(
        pl.when(pl.col("order").struct.field("status") == "shipped")
        .then(pl.col("order").struct.field("tracking").list.get(0))
        .otherwise(pl.lit("not shipped"))
    )
    assert out.to_series().to_list() == ["TRK123", "not shipped"]


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Struct({"a": pl.Int64, "b": pl.Int64, "c": pl.Int64}),
        pl.Struct({"b": pl.Int64, "a": pl.Int64}),
        pl.Struct({"a": pl.Int64}),
        pl.Struct({"x": pl.Int64, "y": pl.Int64}),
    ],
    ids=["added", "reordered", "dropped", "renamed"],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_struct_cast_strict_expr_30471(dtype: pl.Struct, engine: EngineType) -> None:
    s = pl.Series("s", [{"a": 1, "b": 2}, None])
    lf = s.to_frame().lazy()

    # Strict casts in expressions raise as `Series.cast` does.
    with pytest.raises(InvalidOperationError):
        s.cast(dtype)
    with pytest.raises(InvalidOperationError):
        lf.select(pl.col("s").cast(dtype)).collect(engine=engine)
    with pytest.raises(InvalidOperationError):
        lf.cast({"s": dtype}).collect(engine=engine)
    with pytest.raises(InvalidOperationError):
        lf.select(pl.col("s").implode().cast(pl.List(dtype))).collect(engine=engine)

    # Non-strict casts match fields by name.
    out = lf.select(pl.col("s").cast(dtype, strict=False)).collect(engine=engine)
    assert_series_equal(out.to_series(), s.cast(dtype, strict=False))

    # All-null input casts as in `Series.cast`.
    nulls = pl.Series("s", [None], dtype=s.dtype)
    out = nulls.to_frame().lazy().select(pl.col("s").cast(dtype)).collect(engine=engine)
    assert_series_equal(out.to_series(), nulls.cast(dtype))


@pytest.mark.parametrize(
    ("s", "dtype"),
    [
        (
            pl.Series(
                [[{"a": 1, "b": 2}]],
                dtype=pl.Array(pl.Struct({"a": pl.Int64, "b": pl.Int64}), 1),
            ),
            pl.Array(pl.Struct({"b": pl.Int64, "a": pl.Int64}), 1),
        ),
        (
            pl.Series([{"x": {"a": 1, "b": 2}}]),
            pl.Struct({"x": pl.Struct({"a": pl.Int64, "b": pl.Int64, "c": pl.Int64})}),
        ),
    ],
    ids=["array_reordered", "nested_added"],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_struct_cast_strict_expr_nested_30471(
    s: pl.Series, dtype: pl.DataType, engine: EngineType
) -> None:
    lf = s.to_frame("s").lazy()
    with pytest.raises(InvalidOperationError):
        s.cast(dtype)
    with pytest.raises(InvalidOperationError):
        lf.select(pl.col("s").cast(dtype)).collect(engine=engine)

    out = lf.select(pl.col("s").cast(dtype, strict=False)).collect(engine=engine)
    assert_series_equal(out.to_series(), s.cast(dtype, strict=False).rename("s"))


def test_struct_supertype_casts_30471() -> None:
    df = pl.DataFrame(
        {
            "c": [True, False],
            "s": [{"a": 1}, {"a": 2}],
            "t": [{"b": 3}, {"b": 4}],
            "u": [{"a": 5, "b": 6}, {"a": 7, "b": 8}],
            "v": [{"b": 9, "a": 10}, {"b": 11, "a": 12}],
        }
    )
    out = df.select(
        when_union=pl.when("c").then("s").otherwise("t"),
        when_reordered=pl.when("c").then("u").otherwise("v"),
        concat_list=pl.concat_list("s", "t"),
        coalesce=pl.coalesce("v", "u"),
    )
    assert out.to_dict(as_series=False) == {
        "when_union": [{"a": 1, "b": None}, {"a": None, "b": 4}],
        "when_reordered": [{"a": 5, "b": 6}, {"a": 12, "b": 11}],
        "concat_list": [
            [{"a": 1, "b": None}, {"a": None, "b": 3}],
            [{"a": 2, "b": None}, {"a": None, "b": 4}],
        ],
        "coalesce": [{"b": 9, "a": 10}, {"b": 11, "a": 12}],
    }

    # A literal arm is cast to the supertype as a column arm is.
    out = df.select(pl.when("c").then(pl.lit({"a": 0})).otherwise("u"))
    assert out.to_series().to_list() == [{"a": 0, "b": None}, {"a": 7, "b": 8}]


def test_struct_supertype_cast_overflow_raises_30471() -> None:
    df = pl.DataFrame(
        {"c": [True], "l": [{"a": Decimal(10**36)}], "r": [{"a": Decimal(1), "b": 1}]},
        schema={
            "c": pl.Boolean,
            "l": pl.Struct({"a": pl.Decimal(38, 0)}),
            "r": pl.Struct({"a": pl.Decimal(10, 2), "b": pl.Int64}),
        },
    )
    with pytest.raises(InvalidOperationError):
        df.select(pl.when("c").then("l").otherwise("r"))


@pytest.mark.parametrize("literal_first", [True, False])
def test_struct_supertype_cast_keeps_literal_fields_30471(literal_first: bool) -> None:
    # The list literal is cast to the column's dtype, which lacks `b`.
    df = pl.DataFrame({"c": [True], "s": [[{"a": 3}]]})
    literal = pl.lit([{"b": 2}])
    when = pl.when("c")
    expr = (
        when.then(literal).otherwise("s")
        if literal_first
        else when.then("s").otherwise(literal)
    )
    with pytest.raises(InvalidOperationError):
        df.select(expr)


def test_struct_constructor_keys_missing_in_first_value_21314() -> None:
    s = pl.Series([{"a": 1}, None, {"b": 2, "c": {"x": 3}}, {"c": {"y": "z"}}])
    expected = pl.Series(
        [
            {"a": 1, "b": None, "c": None},
            None,
            {"a": None, "b": 2, "c": {"x": 3, "y": None}},
            {"a": None, "b": None, "c": {"x": None, "y": "z"}},
        ],
        dtype=pl.Struct(
            {
                "a": pl.Int64,
                "b": pl.Int64,
                "c": pl.Struct({"x": pl.Int64, "y": pl.String}),
            }
        ),
    )
    assert_series_equal(s, expected)

    # a field first seen as null is inferred from all its values
    s = pl.Series([{"a": None}, {"a": Decimal("1.5")}, {"a": Decimal("1.25")}])
    expected = pl.Series(
        [{"a": None}, {"a": Decimal("1.50")}, {"a": Decimal("1.25")}],
        dtype=pl.Struct({"a": pl.Decimal(38, 2)}),
    )
    assert_series_equal(s, expected)

    # missing keys and scattered nulls don't stop the other values from
    # determining the data type of each field
    s = pl.Series(
        [
            {"a": None, "b": 1},
            {"a": "x", "b": None},
            {"b": None},
            {"c": 1.5, "a": None, "b": 2},
        ]
    )
    expected = pl.Series(
        [
            {"a": None, "b": 1, "c": None},
            {"a": "x", "b": None, "c": None},
            {"a": None, "b": None, "c": None},
            {"a": None, "b": 2, "c": 1.5},
        ],
        dtype=pl.Struct({"a": pl.String, "b": pl.Int64, "c": pl.Float64}),
    )
    assert_series_equal(s, expected)

    # nested struct fields are merged, also under the same outer field names
    s = pl.Series([{"c": {"x": 1}}, {"c": {"y": "z"}}])
    expected = pl.Series(
        [{"c": {"x": 1, "y": None}}, {"c": {"x": None, "y": "z"}}],
        dtype=pl.Struct({"c": pl.Struct({"x": pl.Int64, "y": pl.String})}),
    )
    assert_series_equal(s, expected)

    # the values of a field without a common data type are invalid
    for values in (
        [{"a": 1}, {"a": "x"}],
        [{"a": None}, {"b": 0, "a": 1}, {"a": "x"}],
    ):
        with pytest.raises(TypeError, match="unexpected value"):
            pl.Series(values)
