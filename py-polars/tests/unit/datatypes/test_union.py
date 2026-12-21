from __future__ import annotations

import io
import json
import pickle
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given
from hypothesis import strategies as st

import polars as pl
from polars.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    PolarsError,
    SchemaError,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import dtypes, series

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from polars._typing import PolarsDataType
    from tests.conftest import PlMonkeyPatch


def dense(
    types: list[int],
    offsets: list[int],
    children: list[pa.Array],
    names: list[str] | None = None,
    codes: list[int] | None = None,
) -> pa.UnionArray:
    names = names if names is not None else [f"v{i}" for i in range(len(children))]
    return pa.UnionArray.from_dense(
        pa.array(types, pa.int8()),
        pa.array(offsets, pa.int32()),
        children,
        names,
        codes,
    )


def to_pylist(s: pl.Series) -> list[Any]:
    """Export to Arrow, check that the result is valid and return its values."""
    arr = s.rechunk().to_arrow()
    arr.validate(full=True)
    values: list[Any] = arr.to_pylist()
    return values


def assert_values(s: pl.Series, values: list[Any], dtype: Any = None) -> None:
    """Check that `s` exports to valid Arrow and equals `values`, variant by variant.

    The expected Series has the dtype of `s` unless `dtype` says what it must be.
    """
    s.rechunk().to_arrow().validate(full=True)
    expected = pl.Series(s.name, values, dtype=s.dtype if dtype is None else dtype)
    assert_series_equal(s, expected)


def to_pa(s: pl.Series) -> pa.UnionArray:
    """Export to Arrow and check that the result is a valid dense union."""
    arr = s.rechunk().to_arrow()
    assert isinstance(arr, pa.UnionArray)
    arr.validate(full=True)
    return arr


def int_str() -> pa.UnionArray:
    return dense(
        [0, 1, 0, 1, 1, 0],
        [0, 0, 1, 1, 2, 2],
        [pa.array([1, 2, 3], pa.int64()), pa.array(["a", "b", "c"])],
        ["i", "s"],
    )


INT_STR = pl.Union({"i": pl.Int64, "s": pl.String})
STR_INT = pl.Union({"s": pl.String, "i": pl.Int64})
INT_STR_VALUES = [1, "a", 2, "b", "c", 3]


def test_union_dtype() -> None:
    dtype = pl.Union({"i": pl.Int64, "s": pl.String})
    assert dtype == pl.Union([pl.Field("i", pl.Int64), pl.Field("s", pl.String)])
    assert dtype == pl.Union
    assert dtype != pl.Union({"s": pl.String, "i": pl.Int64})
    assert dtype != pl.Struct({"i": pl.Int64, "s": pl.String})
    assert hash(dtype) == hash(pl.Union({"i": pl.Int64, "s": pl.String}))
    assert repr(dtype) == "Union({'i': Int64, 's': String})"
    assert dtype.is_nested()
    assert pl.Series([], dtype=dtype).dtype == dtype

    with pytest.raises(TypeError, match="Union requires its variants"):
        pl.Series([], dtype=pl.Union)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"a": pl.Null},
        {"a": pl.Object},
        {"a": pl.List(pl.Object)},
        {"a": pl.List(pl.Unknown)},
        {f"v{i}": pl.Int64 for i in range(128)},
    ],
)
def test_union_dtype_invalid(fields: Any) -> None:
    with pytest.raises(InvalidOperationError):
        pl.Series([], dtype=pl.Union(fields))


def test_union_dtype_of_127_variants() -> None:
    dtype = pl.Union({f"v{i}": pl.Int64 for i in range(127)})
    assert pl.Series([], dtype=dtype).dtype == dtype


def test_union_dtype_duplicate_names() -> None:
    fields = [pl.Field("x", pl.Int64), pl.Field("x", pl.String)]
    with pytest.raises(pl.exceptions.DuplicateError, match="name 'x'"):
        pl.Union(fields)


def test_union_from_python_values() -> None:
    s = pl.Series("u", [1, "a", None], dtype=INT_STR)
    assert s.dtype == INT_STR
    assert s.union.tag().to_list() == ["i", "s", None]
    assert s.null_count() == 1
    assert_series_equal(pl.Series("u", s.to_list(), dtype=INT_STR), s)

    df = pl.DataFrame({"u": [1, "a"]}, schema={"u": INT_STR})
    assert df["u"].union.tag().to_list() == ["i", "s"]
    assert_values(pl.select(pl.lit(1, dtype=INT_STR)).to_series(), [1])
    assert pl.select(pl.lit("a", dtype=INT_STR).union.tag()).item() == "s"
    assert_values(pl.select(pl.lit(None, dtype=INT_STR)).to_series(), [None])

    out = pl.Series([[1, "a"], None], dtype=pl.List(INT_STR))
    assert out.list.explode().union.tag().to_list() == ["i", "s", None]


@pytest.mark.parametrize(
    ("values", "dtype", "field", "expected"),
    [
        ([3, "x"], pl.Union({"a": pl.Int8, "s": pl.String}), "a", [3, None]),
        ([1.5, 1], pl.Union({"f": pl.Float32, "i": pl.Int64}), "f", [1.5, None]),
        ([True, 1], pl.Union({"b": pl.Boolean, "i": pl.Int64}), "b", [True, None]),
        (["x"], pl.Union({"e": pl.Enum(["x"]), "i": pl.Int8}), "e", ["x"]),
        (["x"], pl.Union({"c": pl.Categorical, "i": pl.Int8}), "c", ["x"]),
        (
            [[1, 2]],
            pl.Union({"a": pl.Array(pl.Int32, 2), "s": pl.String}),
            "a",
            [[1, 2]],
        ),
        (
            [{"x": 1}],
            pl.Union({"st": pl.Struct({"x": pl.Int8}), "s": pl.String}),
            "st",
            [{"x": 1}],
        ),
        (
            [Decimal("1.5")],
            pl.Union({"d": pl.Decimal(10, 2), "s": pl.String}),
            "d",
            [Decimal("1.50")],
        ),
        (
            [datetime(2020, 1, 1, 0, 0, 0, 1500), date(2020, 1, 2)],
            pl.Union({"d": pl.Datetime("ms"), "dd": pl.Date}),
            "d",
            [datetime(2020, 1, 1, 0, 0, 0, 1000), None],
        ),
        ([1, 1.5], pl.Union({"n": INT_STR, "f": pl.Float64}), "n", [1, None]),
        (
            [[1, "a"], "b"],
            pl.Union({"l": pl.List(INT_STR), "s": pl.String}),
            "l",
            [[1, "a"], None],
        ),
        (
            [[1, "a"]],
            pl.Union({"a": pl.Array(INT_STR, 2), "f": pl.Float64}),
            "a",
            [[1, "a"]],
        ),
        (
            [[1, "a"]],
            pl.Union({"n": pl.Union({"l": pl.List(INT_STR)}), "f": pl.Float64}),
            "n",
            [[1, "a"]],
        ),
    ],
)
def test_union_from_python_values_by_kind(
    values: list[Any], dtype: pl.Union, field: str, expected: list[Any]
) -> None:
    assert_values(pl.Series(values, dtype=dtype).union.field(field), expected)


@pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["x"])])
def test_union_from_positional_struct_category(dtype: PolarsDataType) -> None:
    values = pl.Series(["x"], dtype=dtype)
    df = pl.DataFrame(
        [(values,)], schema={"a": pl.Struct({"u": INT_STR})}, orient="row"
    )
    assert_values(df["a"].struct.field("u"), ["x"], INT_STR)


@pytest.mark.parametrize(
    ("values", "dtype", "match"),
    [
        ([1.5], INT_STR, "none of its variants"),
        ([1], pl.Union({"a": pl.Int8, "b": pl.Int64}), r"more than one .*`a`, `b`"),
        (["x"], pl.Union({"s": pl.String, "c": pl.Categorical}), "more than one"),
        ([300], pl.Union({"a": pl.Int8, "s": pl.String}), "variant `a`"),
        (["y"], pl.Union({"e": pl.Enum(["x"]), "i": pl.Int8}), "variant `e`"),
        # A nested union takes the values one of its variants takes.
        ([1], pl.Union({"n": INT_STR, "i": pl.Int8}), r"more than one .*`n`, `i`"),
    ],
)
def test_union_from_python_values_raises(
    values: list[Any], dtype: pl.Union, match: str
) -> None:
    with pytest.raises(TypeError, match=match):
        pl.Series(values, dtype=dtype)
    with pytest.raises((TypeError, SchemaError), match=match):
        pl.lit(values[0], dtype=dtype)
    assert_values(pl.Series(values, dtype=dtype, strict=False), [None])


@pytest.mark.parametrize(
    ("variant", "value"),
    [
        (pl.Struct({"m": pl.Map(pl.String, pl.Int64)}), {"m": {"x": 1}}),
        (pl.List(pl.Map(pl.String, pl.Int64)), [{"x": 1}]),
        (pl.Array(pl.Map(pl.String, pl.Int64), 1), [{"x": 1}]),
    ],
)
def test_union_from_python_map_in_variant(variant: pl.DataType, value: Any) -> None:
    dtype = pl.Union({"v": variant, "i": pl.Int64})
    s = pl.select(
        pl.union_value("v", pl.lit(pl.Series([value], dtype=variant)), dtype)
    ).to_series()
    assert_series_equal(pl.Series(s.to_list(), dtype=dtype), s)


def test_union_from_python_dict_picks_map_variant() -> None:
    dtype = pl.Union({"m": pl.Map(pl.String, pl.Int64), "i": pl.Int64})
    s = pl.Series([{"x": 1}, 2], dtype=dtype)
    assert s.union.tag().to_list() == ["m", "i"]
    assert_series_equal(pl.Series(s.to_list(), dtype=dtype), s)
    nested = pl.Union(
        {"n": pl.Union({"m": pl.Map(pl.String, pl.Int64)}), "i": pl.Int64}
    )
    s = pl.Series([{"x": 1}, 2], dtype=nested)
    assert_series_equal(pl.Series(s.to_list(), dtype=nested), s)
    both = pl.Union(
        {"m": pl.Map(pl.String, pl.Int64), "st": pl.Struct({"x": pl.Int64})}
    )
    with pytest.raises(TypeError, match="more than one"):
        pl.Series([{"x": 1}], dtype=both)


@pytest.mark.parametrize(
    ("value", "variant", "lenient"),
    [
        ([300], pl.List(pl.Int8), [None]),
        ([300, 1], pl.Array(pl.Int8, 2), [None, 1]),
        ({"x": 300}, pl.Struct({"x": pl.Int8}), {"x": None}),
    ],
)
def test_union_from_python_nested_values_as_strict_as_variant(
    value: Any, variant: pl.DataType, lenient: Any
) -> None:
    dtype = pl.Union({"v": variant})
    with pytest.raises((TypeError, ComputeError)):
        pl.Series([value], dtype=variant)
    with pytest.raises((TypeError, ComputeError), match="variant `v`"):
        pl.Series([value], dtype=dtype)
    assert_values(pl.Series([value], dtype=dtype, strict=False), [lenient])


def test_union_import() -> None:
    s = pl.Series("u", int_str())
    assert s.dtype == INT_STR
    assert_values(s, INT_STR_VALUES)
    assert s.null_count() == 0

    df = pl.from_arrow(pa.table({"u": int_str(), "x": list(range(6))}))
    assert isinstance(df, pl.DataFrame)
    assert df.schema == {"u": INT_STR, "x": pl.Int64}

    stream = pl.DataFrame(pa.table({"u": int_str()}))
    assert_values(stream["u"], INT_STR_VALUES)

    chunked = pa.table({"u": pa.chunked_array([int_str(), int_str().slice(1, 2)])})
    df = pl.from_arrow(chunked, rechunk=False)
    assert isinstance(df, pl.DataFrame)
    assert df["u"].n_chunks() == 2
    assert_values(df["u"], [*INT_STR_VALUES, "a", 2])

    schema = pa.schema([("u", int_str().type)])
    assert pl.Schema(schema) == pl.Schema({"u": INT_STR})
    empty = pl.from_arrow(pa.table({"u": int_str()}).slice(0, 0))
    assert isinstance(empty, pl.DataFrame)
    assert empty.schema == {"u": INT_STR}


def test_union_round_trip() -> None:
    arr = int_str()
    out = to_pa(pl.Series(arr))
    # Polars exports strings as `large_string`, inside a union as outside.
    assert out.type.field(1).type == pa.large_string()
    assert out.to_pylist() == arr.to_pylist()


@pytest.mark.parametrize("with_nulls", [False, True])
def test_union_zero_copy(with_nulls: bool) -> None:
    ints = pa.array([1, None, 3] if with_nulls else [1, 2, 3], pa.int64())
    floats = pa.array([0.5, 1.5], pa.float64())
    arr = dense([0, 1, 0, 1, 0], [0, 0, 1, 1, 2], [ints, floats])

    out = to_pa(pl.Series(arr))
    assert out.buffers()[1].address == arr.buffers()[1].address
    assert out.field(0).buffers()[1].address == ints.buffers()[1].address
    assert out.field(1).buffers()[1].address == floats.buffers()[1].address
    assert out.equals(arr)


def test_union_nulls() -> None:
    arr = dense(
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        [pa.array([1, None], pa.int64()), pa.array([None, "b"])],
        ["i", "s"],
    )
    s = pl.Series(arr)
    assert s.null_count() == 2
    assert s.is_null().to_list() == [False, True, True, False]
    assert_values(s, [1, None, None, "b"])

    out = to_pa(s)
    assert out.to_pylist() == [1, None, None, "b"]
    assert out.field(0).to_pylist() == [1, None]
    assert out.field(1).to_pylist() == [None, "b"]


def test_union_non_positional_ids() -> None:
    arr = dense(
        [7, 5, 7],
        [0, 0, 1],
        [pa.array([1], pa.int64()), pa.array(["a", "b"])],
        ["i", "s"],
        [5, 7],
    )
    s = pl.Series(arr)
    assert s.dtype == INT_STR
    assert_values(s, ["a", 1, "b"])
    assert to_pa(s).to_pylist() == ["a", 1, "b"]


def test_union_null_variant_dropped() -> None:
    arr = dense(
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        [pa.array([1, 2], pa.int64()), pa.nulls(2)],
        ["i", "n"],
    )
    s = pl.Series(arr)
    assert s.dtype == pl.Union({"i": pl.Int64})
    assert_values(s, [1, None, 2, None])
    assert to_pa(s).to_pylist() == [1, None, 2, None]

    schema = pl.from_arrow(pa.table({"u": arr}).slice(0, 0))
    assert isinstance(schema, pl.DataFrame)
    assert schema.schema == {"u": s.dtype}


def test_union_all_null_variants() -> None:
    arr = dense([0, 0], [0, 1], [pa.nulls(2)], ["n"])
    s = pl.Series(arr)
    assert s.dtype == pl.Null
    assert_values(s, [None, None])

    df = pl.from_arrow(pa.table({"u": arr}).slice(0, 0))
    assert isinstance(df, pl.DataFrame)
    assert df.schema == {"u": pl.Null}


def test_union_nested_all_null_variant() -> None:
    inner = dense([0], [0], [pa.nulls(1)], ["n"])
    arr = dense([0, 1], [0, 0], [inner, pa.array([5], pa.int64())], ["a", "b"])
    s = pl.Series(arr)
    assert s.dtype == pl.Union({"b": pl.Int64})
    assert_values(s, [None, 5])

    df = pl.from_arrow(pa.table({"u": arr}).slice(0, 0))
    assert isinstance(df, pl.DataFrame)
    assert df.schema == {"u": s.dtype}


def test_union_repeated_and_unreferenced_offsets() -> None:
    ints = pa.array([10, 20, 30, 40], pa.int64())
    arr = dense([0, 0, 0], [3, 3, 1], [ints], ["i"])
    s = pl.Series(arr)
    assert_values(s, [40, 40, 20])
    out = to_pa(s)
    assert out.to_pylist() == [40, 40, 20]


def test_union_sliced_input() -> None:
    arr = int_str().slice(2, 3)
    s = pl.Series(arr)
    assert_values(s, INT_STR_VALUES[2:5])
    assert to_pa(s).to_pylist() == INT_STR_VALUES[2:5]


def test_union_sliced_non_positional_c_interface() -> None:
    arr = dense(
        [7, 5, 7, 5, 7],
        [0, 0, 1, 1, 2],
        [pa.array([1, 2], pa.int64()), pa.array(["a", "b", "c"])],
        ["i", "s"],
        [5, 7],
    ).slice(1, 3)
    s = pl.Series(arr)
    assert_values(s, [1, "b", 2])

    # Export through the C stream interface and import again.
    back = pa.chunked_array(s).combine_chunks()
    back.validate(full=True)
    assert back.to_pylist() == [1, "b", 2]
    assert_values(pl.Series(back), [1, "b", 2])


def sparse_int_str() -> pa.UnionArray:
    # The values of the other variant are arbitrary, including invalid ones.
    return pa.UnionArray.from_sparse(
        pa.array([0, 1, 0, 1, 1, 0], pa.int8()),
        [
            pa.array([1, -1, 2, -1, None, 3], pa.int64()),
            pa.array(["x", "a", "y", "b", "c", None]),
        ],
        ["i", "s"],
    )


def test_union_sparse_import() -> None:
    arr = sparse_int_str()
    s = pl.Series("u", arr)
    assert s.dtype == INT_STR
    assert_values(s, [1, "a", 2, "b", "c", 3])
    assert s.union.tag().to_list() == ["i", "s", "i", "s", "s", "i"]
    # Compacted: each child holds only its variant's values.
    assert [len(to_pa(s).field(i)) for i in range(2)] == [3, 3]

    assert_values(pl.Series(arr.slice(1, 4)), ["a", 2, "b", "c"])
    table = pa.table({"u": pa.chunked_array([arr, arr.slice(2)])})
    df = pl.from_arrow(table)
    assert isinstance(df, pl.DataFrame)
    assert df.schema == {"u": INT_STR}
    assert_values(df.to_series(), [1, "a", 2, "b", "c", 3, 2, "b", "c", 3])

    buf = io.BytesIO()
    with pa.ipc.new_file(buf, table.schema) as writer:
        writer.write_table(table)
    assert_series_equal(pl.read_ipc(buf.getvalue()).to_series(), df.to_series())


def test_union_sparse_import_ids_and_nulls() -> None:
    arr = pa.UnionArray.from_sparse(
        pa.array([7, 3, 7], pa.int8()),
        [pa.array([None, None, None], pa.null()), pa.array([1, None, 2], pa.int64())],
        ["n", "i"],
        [3, 7],
    )
    s = pl.Series(arr)
    # The `Null` variant is dropped and its rows become null rows.
    assert s.dtype == pl.Union({"i": pl.Int64})
    assert_values(s, [1, None, 2])
    assert s.null_count() == 1


def test_union_export_rebases_children() -> None:
    s = pl.concat([pl.Series(int_str()), pl.Series(int_str())], rechunk=True)
    middle = s.slice(4, 4)
    assert_values(middle, ["c", 3, 1, "a"])
    out = to_pa(middle)
    assert out.to_pylist() == ["c", 3, 1, "a"]
    assert [len(out.field(i)) for i in range(2)] == [2, 2]


def big_union() -> pa.UnionArray:
    # A zero-field struct has no per-row buffers, so this child takes no memory.
    child = pa.StructArray.from_buffers(pa.struct([]), 2**30, [None])
    assert child.nbytes == 0
    return dense([0, 0], [0, 2**30 - 1], [child], ["e"])


def test_union_i32_boundary() -> None:
    one = pl.Series(big_union())

    two = pl.concat([one, one], rechunk=True)
    out = to_pa(two)
    assert out.offsets.to_pylist() == [0, 2**30 - 1, 2**30, 2**31 - 1]

    # The used range of the child overflows `i32`, so export compacts it.
    three = pl.concat([one, one, one], rechunk=True)
    out = to_pa(three)
    assert out.offsets.to_pylist() == list(range(6))
    assert len(out.field(0)) == 6

    late = three.slice(5, 1)
    assert to_pa(late).offsets.to_pylist() == [0]


def test_union_export_overflowing_range() -> None:
    one = pl.Series(big_union())
    df = pl.concat([one, one, one], rechunk=True).to_frame("u")
    expected: list[dict[str, Any]] = [{}] * 6
    assert pa.table(df)["u"].to_pylist() == expected
    assert df.to_arrow()["u"].to_pylist() == expected
    assert pickle.loads(pickle.dumps(df)).equals(df)
    buf = io.BytesIO()
    df.write_ipc(buf)
    assert_values(pl.read_ipc(buf.getvalue()).to_series(), expected)
    buf = io.BytesIO()
    df.write_ipc_stream(buf)
    assert_values(pl.read_ipc_stream(buf.getvalue()).to_series(), expected)
    buf = io.BytesIO()
    df.lazy().sink_ipc(buf)
    assert_values(pl.read_ipc(buf.getvalue()).to_series(), expected)


def test_union_gather_large_child() -> None:
    one = pl.Series(big_union())
    five = pl.concat([one] * 5, rechunk=True)
    assert len(five) == 10
    # The last row points past `u32::MAX` in a child of 5 * 2**30 values.
    for out in [
        five.gather([9]),
        five.filter(pl.Series([False] * 9 + [True])),
        five.shift(-9).head(1),
        five.gather([9, 0, 5, 8]),
    ]:
        arr = to_pa(out)
        assert arr.to_pylist()[0] == {}
        assert out.null_count() == 0


def tagged() -> pl.DataFrame:
    arr = dense(
        [0, 1],
        [0, 0],
        [pa.array([1], pa.int64()), pa.array([1], pa.int64())],
        ["a", "b"],
    )
    df = pl.from_arrow(pa.table({"u": arr}))
    assert isinstance(df, pl.DataFrame)
    return df


def test_union_tags_survive_scalars() -> None:
    df = tagged()
    stacked = df[0].vstack(df[1])
    assert stacked["u"].union.tag().to_list() == ["a", "b"]

    first = df.select(pl.col("u").last())
    assert first["u"].union.tag().to_list() == ["b"]

    broadcast = df.with_columns(f=pl.col("u").last())
    assert broadcast["f"].union.tag().to_list() == ["b", "b"]


def test_union_categorical_variant() -> None:
    cats = pa.DictionaryArray.from_arrays(
        pa.array([0, None, 1, None], pa.uint32()), pa.array(["x", "y"])
    )
    # Slot 1 references a null entry; entry 3 is null and unreferenced.
    arr = dense(
        [0, 0, 1, 0],
        [0, 1, 0, 2],
        [cats, pa.array([7], pa.int64())],
        ["c", "i"],
    )
    s = pl.Series(arr)
    assert_values(s, ["x", None, 7, "y"])
    shifted = s.shift(1)
    assert_values(shifted, [None, "x", None, 7])
    assert to_pa(s).to_pylist() == ["x", None, 7, "y"]
    assert to_pa(shifted).to_pylist() == [None, "x", None, 7]


def test_union_nesting() -> None:
    u = int_str()
    lst = pa.LargeListArray.from_arrays(pa.array([0, 2, 6]), u)
    fsl = pa.FixedSizeListArray.from_arrays(u, 2)
    st = pa.StructArray.from_arrays([u], ["u"])
    for arr, dtype in [
        (lst, pl.List(INT_STR)),
        (fsl, pl.Array(INT_STR, 2)),
        (st, pl.Struct({"u": INT_STR})),
    ]:
        s = pl.Series(arr)
        assert s.dtype == dtype
        out = s.to_arrow()
        out.validate(full=True)
        assert out.to_pylist() == arr.to_pylist()

    inner = dense([0, 1], [0, 0], [pa.array([1]), pa.array(["z"])], ["i", "s"])
    variants = dense(
        [0, 1, 2, 3],
        [0, 0, 0, 0],
        [
            pa.array([{"a": 1}]),
            pa.array([[1, 2]], pa.large_list(pa.int64())),
            pa.array([datetime(2020, 1, 1)], pa.timestamp("us")),
            inner,
        ],
        ["st", "l", "dt", "u"],
    )
    s = pl.Series(variants)
    expected: PolarsDataType = pl.Union(
        {
            "st": pl.Struct({"a": pl.Int64}),
            "l": pl.List(pl.Int64),
            "dt": pl.Datetime("us"),
            "u": pl.Union({"i": pl.Int64, "s": pl.String}),
        }
    )
    assert s.dtype == expected
    assert_values(s, [{"a": 1}, [1, 2], datetime(2020, 1, 1), 1])
    assert to_pa(s).to_pylist() == variants.to_pylist()


def test_union_structural_ops() -> None:
    s = pl.Series("u", int_str())
    assert_values(s.slice(1, 3), INT_STR_VALUES[1:4])
    assert_values(s.reverse(), INT_STR_VALUES[::-1])
    assert_values(s.gather([5, 0, 3]), [3, 1, "b"])
    assert_values(s.filter(s.is_not_null() & pl.Series([True, False] * 3)), [1, 2, "c"])
    assert_values(s.shift(2), [None, None, *INT_STR_VALUES[:4]])
    assert_values(s.shift(-2), [*INT_STR_VALUES[2:], None, None])
    for out in [s.slice(1, 3), s.reverse(), s.gather([5, 0, 3]), s.shift(2)]:
        assert to_pa(out).to_pylist() == out.to_list()

    # Rechunking slices of one array does not duplicate the shared children.
    parts = pl.concat([s.slice(0, 2), s.slice(2, 2), s.slice(4, 2)], rechunk=True)
    out = to_pa(parts)
    assert out.to_pylist() == INT_STR_VALUES
    assert [len(out.field(i)) for i in range(2)] == [3, 3]


def test_union_frame_ops() -> None:
    df = pl.from_arrow(pa.table({"u": int_str(), "x": [5, 4, 3, 2, 1, 0]}))
    assert isinstance(df, pl.DataFrame)

    assert_values(df.sort("x")["u"], INT_STR_VALUES[::-1])
    other = pl.DataFrame({"x": [0, 5, 7], "y": ["p", "q", "r"]})
    joined = df.join(other, on="x").sort("x")
    assert_values(joined["u"], [3, 1])
    to_pa(joined["u"])

    diag = pl.concat([df, pl.DataFrame({"x": [9]})], how="diagonal")
    assert_values(diag["u"], [*INT_STR_VALUES, None])
    assert to_pa(diag["u"]).to_pylist() == [*INT_STR_VALUES, None]


def test_union_ipc(tmp_path: Path) -> None:
    df = pl.from_arrow(pa.table({"u": int_str(), "x": list(range(6))}))
    assert isinstance(df, pl.DataFrame)

    path = tmp_path / "u.arrow"
    df.write_ipc(path)
    out = pl.read_ipc(path)
    assert out.schema == df.schema
    assert_values(out["u"], INT_STR_VALUES)
    assert_values(pl.read_ipc(path, columns=["x"])["x"], list(range(6)))

    buf = io.BytesIO()
    df.write_ipc_stream(buf)
    buf.seek(0)
    assert_values(pl.read_ipc_stream(buf)["u"], INT_STR_VALUES)

    roundtrip = pickle.loads(pickle.dumps(df))
    assert_values(roundtrip["u"], INT_STR_VALUES)
    assert roundtrip.schema == df.schema


def test_union_ipc_extension() -> None:
    dtype = pl.Extension("test.union.ipc", INT_STR)
    pl.register_extension_type(dtype.ext_name(), pl.Extension)
    try:
        s = pl.Series("u", [1, "x", None], dtype=INT_STR).ext.to(dtype)
        buf = io.BytesIO()
        s.to_frame().write_ipc(buf)
        out = pl.read_ipc(buf.getvalue())["u"]
        assert out.dtype == dtype
        assert_series_equal(out.ext.storage(), s.ext.storage())
    finally:
        pl.unregister_extension_type(dtype.ext_name())


def nested_unions() -> list[pl.Series]:
    lists = pa.LargeListArray.from_arrays(pa.array([0, 2, 2, 6]), int_str())
    arrays = pa.FixedSizeListArray.from_arrays(int_str(), 2)
    return [pl.Series("l", lists), pl.Series("a", arrays)]


def test_union_nested_chunked_gather() -> None:
    for s in nested_unions():
        chunked = pl.concat([s.slice(1), s], rechunk=False)
        assert chunked.n_chunks() == 2
        values = s.to_arrow().to_pylist()
        combined = values[1:] + values
        idx = [1, len(s) - 1, len(combined) - 1, 0]
        assert_values(chunked.gather(idx), [combined[i] for i in idx])

        broadcast = s.to_frame().with_columns(v=pl.col(s.name).first())["v"]
        assert_values(broadcast, [values[0]] * len(s))


def test_union_join_chunked_payload() -> None:
    lists = pa.LargeListArray.from_arrays(pa.array(range(7)), int_str())
    right = pl.DataFrame({"k": range(6), "u": pl.Series(int_str()), "l": lists})
    right = pl.concat([right, right.with_columns(pl.col("k") + 6)], rechunk=False)
    assert right.n_chunks() == 2
    left = pl.DataFrame({"k": [7, 0, 99, 11]})

    out = left.join(right, on="k", how="left")
    assert_values(
        out["u"], [INT_STR_VALUES[1], INT_STR_VALUES[0], None, INT_STR_VALUES[5]]
    )
    assert_values(
        out["l"],
        [
            [INT_STR_VALUES[1]],
            [INT_STR_VALUES[0]],
            None,
            [INT_STR_VALUES[5]],
        ],
    )


def test_union_duplicate_names_raise() -> None:
    arr = dense([0, 1], [0, 0], [pa.array([1]), pa.array(["a"])], ["x", "x"])
    with pytest.raises(pl.exceptions.DuplicateError, match="not unique"):
        pl.Series(arr)


def test_union_ipc_projection_skips_nested_unions(tmp_path: Path) -> None:
    u = pl.Series("u", INT_STR_VALUES, dtype=INT_STR)
    df = pl.DataFrame({"u": u, "x": list(range(6))}).select(
        l=pl.col("u").implode().over(pl.col("x") // 2, mapping_strategy="join"),
        a=pl.concat_arr("u", "u"),
        s=pl.struct(pl.col("x").alias("k"), "u"),
        ls=pl.concat_list(pl.struct("u")),
        x="x",
    )
    path = tmp_path / "nested.arrow"
    df.write_ipc(path)
    assert_frame_equal(pl.read_ipc(path), df)
    assert_frame_equal(pl.read_ipc(path, columns=["x"]), df.select("x"))
    assert_frame_equal(
        pl.scan_ipc(path).select("s", "x").collect(), df.select("s", "x")
    )
    assert_frame_equal(pl.scan_ipc(path).select("x").collect(), df.select("x"))


def test_union_import_large_child() -> None:
    # A child longer than `u32::MAX`, with decreasing offsets and a dropped `Null`
    # variant, so the import rebuilds the children.
    child = pa.StructArray.from_buffers(pa.struct([]), 5 * 2**30, [None])
    arr = dense(
        [0, 0, 1, 0],
        [2**31 - 1, 0, 0, 5],
        [child, pa.nulls(1)],
        ["e", "n"],
    )
    s = pl.Series(arr)
    assert s.dtype == pl.Union({"e": pl.Struct({})})
    assert_values(s, [{}, {}, None, {}])
    assert len(to_pa(s).field(0)) == 4


def messy() -> pl.Series:
    """`[3, "b", 1, "a", None, "b", 1]`, with unreferenced values and a null slot."""
    arr = dense(
        [0, 1, 0, 1, 0, 1, 0],
        [1, 1, 2, 2, 3, 3, 4],
        [pa.array([99, 3, 1, None, 1]), pa.array(["zz", "b", "a", "b"])],
        ["i", "s"],
    )
    return pl.Series("u", arr)


def messy_layouts() -> list[pl.Series]:
    s = messy()
    return [
        s,
        s.slice(1, 5),
        s.filter(pl.Series([True, False, True, True, True, False, True])),
        # A null slot with a placeholder in child 0.
        s.shift(1),
        pl.concat([s.slice(0, 3), s.slice(3)], rechunk=True),
        pl.concat([s.slice(0, 3), s.slice(3)], rechunk=False),
    ]


def union_key(v: Any) -> tuple[bool, Any]:
    """Unions order by variant, then by value."""
    return (isinstance(v, str), v)


def sorted_union(values: list[Any], *, descending: bool, nulls_last: bool) -> list[Any]:
    nulls = [v for v in values if v is None]
    rest = sorted(
        (v for v in values if v is not None), key=union_key, reverse=descending
    )
    return rest + nulls if nulls_last else nulls + rest


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_union_sort(descending: bool, nulls_last: bool) -> None:
    for s in messy_layouts():
        expected = sorted_union(
            s.to_list(), descending=descending, nulls_last=nulls_last
        )
        out = s.sort(descending=descending, nulls_last=nulls_last)
        assert_values(out, expected)

        df = pl.DataFrame({"u": s, "x": range(len(s))})
        out_df = (
            df.lazy()
            .sort("u", "x", descending=descending, nulls_last=nulls_last)
            .collect()
        )
        assert_values(out_df["u"], expected)


def test_union_group_by_unique() -> None:
    for s in messy_layouts():
        values = s.to_list()
        firsts = list(dict.fromkeys(values))
        assert_values(s.unique(maintain_order=True), firsts)
        assert s.n_unique() == len(firsts)
        assert_series_equal(
            s.unique(), pl.Series("u", firsts, dtype=s.dtype), check_order=False
        )

        df = pl.DataFrame({"u": s, "x": range(len(s))})
        out = df.lazy().group_by("u").agg(pl.col("x").sum()).collect()
        expected: dict[Any, int] = {}
        for x, v in enumerate(values):
            expected[v] = expected.get(v, 0) + x
        assert_frame_equal(
            out,
            pl.DataFrame(
                {"u": list(expected), "x": list(expected.values())},
                schema={"u": s.dtype, "x": pl.Int64},
            ),
            check_row_order=False,
        )


def test_union_group_by_tag() -> None:
    # Equal values of different variants are different keys.
    df = tagged().vstack(tagged())
    assert df["u"].n_unique() == 2
    out = df.lazy().group_by("u").agg(pl.len()).collect()
    assert sorted(out["len"].to_list()) == [2, 2]
    assert out["u"].sort().union.tag().to_list() == ["a", "b"]


def test_union_join_on_union() -> None:
    left = pl.DataFrame({"u": messy(), "l": range(7)})
    for right_u in messy_layouts():
        right = pl.DataFrame({"u": right_u, "r": range(len(right_u))})
        out = left.lazy().join(right.lazy(), on="u").collect()
        expected = [
            (lv, i, j)
            for i, lv in enumerate(messy().to_list())
            for j, rv in enumerate(right_u.to_list())
            if lv is not None and lv == rv and type(lv) is type(rv)
        ]
        assert_frame_equal(
            out,
            pl.DataFrame(
                expected,
                schema={"u": INT_STR, "l": pl.Int64, "r": pl.Int64},
                orient="row",
            ),
            check_row_order=False,
        )

        matched = {i for _, i, _ in expected}
        semi = left.lazy().join(right.lazy(), on="u", how="semi").collect()
        assert_values(semi["l"], sorted(matched))
        anti = left.lazy().join(right.lazy(), on="u", how="anti").collect()
        assert_values(anti["l"], sorted(set(range(7)) - matched))
        lj = left.lazy().join(right.lazy(), on="u", how="left").collect()
        assert lj.height == len(expected) + 7 - len(matched)


def test_union_key_variants() -> None:
    cats = pa.DictionaryArray.from_arrays(
        pa.array([1, 0, 1, 2], pa.uint32()), pa.array(["x", "y", "unused"])
    )
    dec = pa.array([Decimal("1.50"), Decimal("-2.25")], pa.decimal128(10, 2))
    lists = pa.array([[2, 1], [1, 2, 3], []], pa.large_list(pa.int64()))
    arr = dense(
        [0, 1, 2, 0, 1, 2, 0, 2],
        [0, 0, 0, 1, 1, 1, 2, 2],
        [cats, dec, lists],
        ["c", "d", "l"],
    )
    s = pl.Series("u", arr)
    assert s.dtype == pl.Union(
        {"c": pl.Categorical(), "d": pl.Decimal(10, 2), "l": pl.List(pl.Int64)}
    )
    values = ["y", Decimal("1.50"), [2, 1], "x", Decimal("-2.25"), [1, 2, 3], "y", []]
    assert_values(s, values)
    assert_values(
        s.sort(),
        [
            "x",
            "y",
            "y",
            Decimal("-2.25"),
            Decimal("1.50"),
            [],
            [1, 2, 3],
            [2, 1],
        ],
    )
    assert_values(s.unique(maintain_order=True), values[:6] + [[]])
    out = s.to_frame().lazy().group_by("u").agg(pl.len()).collect()
    assert sorted(out["len"].to_list()) == [1, 1, 1, 1, 1, 1, 2]


def test_union_sliced_list_keys_across_chunks() -> None:
    dtype = pl.Union({"i": pl.Int64, "l": pl.List(pl.Int64)})
    lists = pl.Series("u", [[7], [1], [2], [2]], dtype=dtype).slice(1)
    ints = pl.Series("u", [5], dtype=dtype)
    s = pl.concat([lists, ints], rechunk=False)

    assert s.n_unique() == 3
    assert_values(s.unique(maintain_order=True), [[1], [2], 5])
    assert_values(s.is_duplicated(), [False, True, True, False])
    assert_values(s.sort(), [5, [1], [2], [2]])
    groups = s.to_frame().lazy().group_by("u").len().collect().sort("u")
    assert groups.rows() == [(5, 1), ([1], 1), ([2], 2)]


def test_union_nested_keys() -> None:
    u = messy()
    lists = pl.Series(
        "l", pa.LargeListArray.from_arrays(pa.array([0, 2, 4, 7]), u.to_arrow())
    )
    arrays = pl.Series("a", pa.FixedSizeListArray.from_arrays(u.slice(1).to_arrow(), 2))
    # Row 1 is a null struct over a valid union value.
    structs = pl.Series(
        "st",
        pa.StructArray.from_arrays(
            [u.to_arrow()], ["u"], mask=pa.array([False, True] * 3 + [False])
        ),
    )
    for s in [lists, arrays, structs]:
        assert_values(
            s.unique(maintain_order=True),
            list({repr(v): v for v in s.to_list()}.values()),
        )
        assert_series_equal(
            s.sort().reverse(), s.sort(descending=True, nulls_last=True)
        )
    assert_values(lists.sort(), [[None, "b", 1], [1, "a"], [3, "b"]])

    # The struct nulls hide different union values, so they are one group.
    st_values = structs.to_list()
    assert st_values[1] is None
    assert structs.n_unique() == len({repr(v) for v in st_values})
    out = structs.to_frame().lazy().group_by("st").agg(pl.len()).collect()
    assert dict(zip(map(repr, out["st"].to_list()), out["len"], strict=True))[
        "None"
    ] == st_values.count(None)
    assert_values(u, [3, "b", 1, "a", None, "b", 1])


def test_union_large_child_keys() -> None:
    one = pl.Series(big_union())
    five = pl.concat([one] * 5, rechunk=True)
    for s in [one, five]:
        assert s.n_unique() == 1
        assert_values(s.unique(), [{}])
        assert_values(s.sort(), [{}] * len(s))
        out = s.to_frame().lazy().group_by(s.name).agg(pl.len()).collect()
        assert_values(out["len"], [len(s)])


@pytest.mark.parametrize(
    ("descending", "nulls_last"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_union_row_encode_roundtrip(descending: bool, nulls_last: bool) -> None:
    for s in messy_layouts():
        df = s.to_frame()
        encoded = df._row_encode(descending=[descending], nulls_last=[nulls_last])
        decoded = encoded._row_decode(
            ["u"], [s.dtype], descending=[descending], nulls_last=[nulls_last]
        ).struct.unnest()
        assert_series_equal(decoded["u"], s)
    unordered = messy().to_frame()._row_encode(unordered=True)
    assert unordered.n_unique() == 5


def test_union_implode_and_repeat() -> None:
    s = messy()
    df = pl.DataFrame({"k": [1, 1, 2, 2, 1, 2, 1], "u": s})
    imploded = df.lazy().select(pl.col("u").implode()).collect()["u"]
    assert_values(imploded, [s.to_list()])
    grouped = df.lazy().group_by("k").agg(pl.col("u")).collect().sort("k")
    assert_values(grouped["u"], [[3, "b", None, 1], [1, "a", "b"]])

    lists = nested_unions()[0]
    repeated = lists.repeat_by(2)
    expected = lists.to_arrow().to_pylist()
    assert_values(repeated, [[v, v] for v in expected])


def test_union_repeat_by() -> None:
    s = pl.Series("u", [1, "a", None, 2, "b"], dtype=INT_STR)
    out = s.repeat_by(pl.Series([2, 1, 2, 0, None]))
    assert_values(out, [[1, 1], ["a"], [None, None], [], None], pl.List(INT_STR))


def py_eq(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def assert_union_equality(lhs: pl.Series, rhs: pl.Series) -> None:
    lv, rv = lhs.to_list(), rhs.to_list()
    eq = [
        None if a is None or b is None else py_eq(a, b)
        for a, b in zip(lv, rv, strict=True)
    ]
    eq_missing = [
        (a is None and b is None) or py_eq(a, b) for a, b in zip(lv, rv, strict=True)
    ]
    assert_values(lhs == rhs, eq)
    assert_values(lhs != rhs, [None if v is None else not v for v in eq])
    assert lhs.eq_missing(rhs).to_list() == eq_missing
    assert lhs.ne_missing(rhs).to_list() == [not v for v in eq_missing]


def test_union_equality() -> None:
    s = messy()
    layouts = messy_layouts()
    # The same values as `messy()`, with compact children and an explicit null slot.
    compact = pl.Series(
        "u",
        dense(
            [0, 1, 0, 1, 0, 1, 0],
            [0, 0, 1, 1, 2, 2, 3],
            [pa.array([3, 1, None, 1]), pa.array(["b", "a", "b"])],
            ["i", "s"],
        ),
    )
    for lhs, rhs in [
        (s, compact),  # different child offsets
        (layouts[5], s),  # chunks of 3 and 4 rows against one chunk
        (layouts[5], compact),
        (layouts[3], s),  # null slots against values
        (layouts[1], layouts[2]),  # a slice against a filter
    ]:
        assert_union_equality(lhs, rhs)
        assert_union_equality(rhs, lhs)
    # The same variant with different values.
    a = pl.Series([1, "a", None], dtype=INT_STR)
    b = pl.Series([2, "a", None], dtype=INT_STR)
    assert_values(a == b, [False, True, None])
    assert a.eq_missing(b).to_list() == [False, True, True]

    assert_series_equal(messy(), compact)
    assert_series_equal(layouts[4], layouts[0])
    with pytest.raises(AssertionError):
        assert_series_equal(messy(), messy().reverse())


def test_union_equality_broadcast() -> None:
    s = messy()
    values = s.to_list()
    df = s.to_frame()
    for i in [0, 1, 4]:
        out = df.select(
            eq=pl.col("u") == pl.col("u").gather(i),
            eq_missing=pl.col("u").eq_missing(pl.col("u").gather(i)),
            flipped=pl.col("u").gather(i) == pl.col("u"),
        )
        v = values[i]
        eq = [None if a is None or v is None else py_eq(a, v) for a in values]
        assert_values(out["eq"], eq)
        assert_values(out["flipped"], eq)
        assert out["eq_missing"].to_list() == [
            (a is None and v is None) or py_eq(a, v) for a in values
        ]


def test_union_equality_tags_and_large() -> None:
    df = tagged()
    assert_values(df["u"] == df["u"].reverse(), [False, False])

    one = pl.Series(big_union())
    five = pl.concat([one] * 5, rechunk=True)
    assert (five == five.reverse()).all()
    assert (five.gather([9, 0]) == five.gather([0, 9])).all()
    # The child is longer than a Series may be; only the values in use are compared.
    assert (five == five.slice(0, 1)).all()


def test_union_zip() -> None:
    a = messy()
    b = pl.concat([a.slice(3), a.slice(0, 3)], rechunk=False)
    mask = [True, None, False, True, False, False, True]
    av, bv = a.to_list(), b.to_list()
    df = pl.DataFrame({"a": a, "b": b, "m": pl.Series(mask, dtype=pl.Boolean)})
    cases = {
        "both": (pl.col("a"), pl.col("b"), av, bv),
        "scalar_true": (pl.col("a").gather(1), pl.col("b"), [av[1]] * 7, bv),
        "scalar_false": (pl.col("a"), pl.col("b").gather(4), av, [bv[4]] * 7),
        "scalar_both": (
            pl.col("a").gather(0),
            pl.col("b").gather(2),
            [av[0]] * 7,
            [bv[2]] * 7,
        ),
    }
    for name, (t, f, tv, fv) in cases.items():
        out = (
            df.lazy()
            .select(pl.when("m").then(t).otherwise(f).alias(name))
            .collect()[name]
        )
        expected = [x if m else y for m, x, y in zip(mask, tv, fv, strict=True)]
        assert_values(out, expected)
        # Every child value of the output belongs to one of its slots.
        arr = out.to_arrow()
        assert sum(len(arr.field(i)) for i in range(2)) == len(arr)

    assert_values(
        a.zip_with(pl.Series(mask), b),
        [x if m else y for m, x, y in zip(mask, av, bv, strict=True)],
    )
    other = pl.Series([None] * 7, dtype=pl.Union({"x": pl.Int8}))
    with pytest.raises(pl.exceptions.SchemaError):
        a.zip_with(pl.Series(mask), other)


@pytest.mark.parametrize("value", [False, None])
def test_union_zip_scalar_mask(value: bool | None) -> None:
    a = pl.Series("a", [1, 2], dtype=INT_STR)
    b = pl.Series("b", ["x"], dtype=INT_STR)
    out = a.zip_with(pl.Series([value], dtype=pl.Boolean), b)
    assert_series_equal(out, pl.Series("a", ["x", "x"], dtype=INT_STR))


def test_union_zip_large_child() -> None:
    one = pl.Series(big_union())
    five = pl.concat([one] * 5, rechunk=True)
    mask = pl.Series([i % 3 == 0 for i in range(10)])
    out = five.zip_with(mask, five.reverse())
    assert_values(out, [{}] * 10)


def test_union_cast_widens() -> None:
    for s in messy_layouts():
        values = s.to_list()
        assert_values(s.cast(STR_INT), values, STR_INT)
        # A new variant stays empty.
        to = pl.Union({"b": pl.Boolean, "i": pl.Int64, "s": pl.String})
        for strict in [True, False]:
            wider = s.cast(to, strict=strict)
            assert wider.dtype == to
            assert_values(wider, values)
        lazy = s.to_frame().lazy().select(pl.col("u").cast(to))
        assert lazy.collect_schema()["u"] == to
        assert_values(lazy.collect()["u"], values)


@pytest.mark.parametrize("s", messy_layouts())
def test_union_cast_variants(s: pl.Series) -> None:
    values = to_pylist(s)
    # No slot holds the child's "zz", so the strict cast to the Enum never sees it.
    to = pl.Union({"s": pl.Enum(["a", "b"]), "i": pl.Float64})
    lazy = s.to_frame().lazy().select(pl.col("u").cast(to))
    assert lazy.collect_schema()["u"] == to
    for out in [s.cast(to), lazy.collect()["u"]]:
        assert out.dtype == to
        assert_values(out, [float(v) if isinstance(v, int) else v for v in values])
        assert out.union.tag().to_list() == s.union.tag().to_list()


def test_union_cast_variants_non_strict() -> None:
    s = messy()
    to = pl.Union({"i": pl.Int64, "s": pl.Enum(["a"])})
    with pytest.raises(InvalidOperationError, match="conversion from `str`"):
        s.cast(to)
    out = s.cast(to, strict=False)
    assert_values(out, [3, None, 1, "a", None, None, 1])
    assert out.union.tag().to_list() == ["i", None, "i", "s", None, None, "i"]

    # A single-variant value casts to a union with more variants and a wider dtype.
    one = pl.select(pl.union_value("i", 1)).to_series()
    out = one.cast(INT_STR)
    assert out.dtype == INT_STR
    assert_values(out, [1])


def test_union_cast_widens_nulls() -> None:
    s = pl.Series(
        dense(
            [0, 1, 0],
            [0, 0, 1],
            [
                pa.array([[None], []], pa.large_list(pa.null())),
                pa.array([{"a": None}], pa.struct([("a", pa.null())])),
            ],
            ["l", "st"],
        )
    )
    to = pl.Union(
        {"x": pl.Int8, "st": pl.Struct({"a": pl.Int64}), "l": pl.List(pl.Int64)}
    )
    out = s.cast(to)
    assert out.dtype == to
    assert_values(out, [[None], {"a": None}, []])

    inner = dense([0, 0], [0, 1], [pa.array([[None], []], pa.large_list(pa.null()))])
    nested = pl.Series(dense([0, 0], [0, 1], [inner], ["u"]))
    to = pl.Union({"u": pl.Union({"m": pl.Int8, "v0": pl.List(pl.String)})})
    out = nested.cast(to)
    assert out.dtype == to
    assert_values(out, [[None], []])

    for null in [pl.Series([None, None]), pl.Series([], dtype=pl.Null)]:
        out = null.cast(INT_STR)
        assert out.dtype == INT_STR
        assert_values(out, null.to_list())
    lazy = pl.LazyFrame({"x": [None]}).select(pl.col("x").cast(INT_STR))
    assert lazy.collect_schema()["x"] == INT_STR
    assert_values(lazy.collect()["x"], [None])


def test_union_cast_preserves_null_field() -> None:
    src = pl.Union({"st": pl.Struct({"a": pl.Int64, "b": pl.Null})})
    dst = pl.Union({"st": pl.Struct({"a": pl.Float64, "b": pl.Null})})
    s = pl.Series("u", [{"a": 1, "b": None}, None], dtype=src)
    assert_values(s.cast(dst), [{"a": 1.0, "b": None}, None], dst)


def test_union_cast_to_string() -> None:
    for s in messy_layouts():
        out = s.cast(pl.String)
        assert out.dtype == pl.String
        assert_values(out, [None if v is None else str(v) for v in s.to_list()])

    s = pl.Series(
        dense(
            [0, 1, 1],
            [0, 0, 1],
            [pa.array([{"a": 1}]), pa.array([1.5, None])],
            ["st", "f"],
        )
    )
    assert_values(s.cast(pl.String), ["{1}", "1.5", None])

    s = pl.Series([{}, None], dtype=pl.Union({"st": pl.Struct({})}))
    assert_series_equal(s.cast(pl.String, strict=False).is_null(), s.is_null())

    # The invalid value is not referenced by any slot.
    s = pl.Series(
        dense([0, 1], [0, 1], [pa.array([1]), pa.array([b"\xff", b"ok"])], ["i", "b"])
    )
    assert_values(s.cast(pl.String), ["1", "ok"])
    lazy = s.to_frame().lazy().select(pl.col("").cast(pl.String))
    assert lazy.collect_schema()[""] == pl.String
    assert_values(lazy.collect()[""], ["1", "ok"])


@pytest.mark.parametrize(
    "to",
    [
        pl.Union({"i": pl.Int64}),
        pl.Union({"i": pl.Int64, "t": pl.String}),
        pl.Int64,
        pl.Binary,
        pl.Struct({"i": pl.Int64, "s": pl.String}),
        pl.List(INT_STR),
    ],
)
@pytest.mark.parametrize("strict", [True, False])
def test_union_cast_rejected(to: pl.DataType, strict: bool) -> None:
    # Only null slots hold `i`, so no value would be lost by dropping it.
    s = pl.Series([None, None], dtype=INT_STR)
    with pytest.raises(InvalidOperationError, match="cannot cast"):
        s.cast(to, strict=strict)
    lazy = s.to_frame().lazy().select(pl.col("").cast(to, strict=strict))
    with pytest.raises(InvalidOperationError, match="cannot cast"):
        lazy.collect_schema()


@pytest.mark.parametrize(
    "s",
    [
        pl.Series([1]),
        pl.Series([None], dtype=pl.Int64),
        pl.Series(["a"]),
        pl.Series([[1]]),
        pl.Series([{"i": 1}]),
    ],
)
def test_union_cast_into_rejected(s: pl.Series) -> None:
    with pytest.raises(InvalidOperationError, match="cannot cast"):
        s.cast(INT_STR)
    lazy = s.to_frame().lazy().select(pl.col("").cast(INT_STR))
    with pytest.raises(InvalidOperationError, match="cannot cast"):
        lazy.collect_schema()


U_I = pl.Union({"i": pl.Int64})
MAP_ENTRIES = pl.List(pl.Struct({"key": pl.String, "value": pl.Int64}))


@pytest.mark.parametrize(
    ("values", "dtype", "target"),
    [
        ([{"a": 1}], pl.Map(pl.String, pl.Int64), pl.Map(pl.String, U_I)),
        (
            [{"a": 1}],
            pl.Map(pl.String, pl.Int64),
            pl.List(pl.Struct({"key": pl.String, "value": U_I})),
        ),
        ([[{"key": "a", "value": 1}]], MAP_ENTRIES, pl.Map(pl.String, U_I)),
        ([{"x": 1}], pl.Struct({"x": pl.Int64}), pl.Struct({"x": U_I})),
        ([1], pl.Int64, pl.Struct({"x": U_I})),
        ([[1]], pl.List(pl.Int64), pl.Array(U_I, 1)),
        ([[1]], pl.List(pl.Int64), pl.List(pl.Struct({"x": U_I}))),
    ],
)
@pytest.mark.parametrize("null", [False, True])
def test_union_cast_nested_rejected(
    values: list[Any], dtype: pl.DataType, target: pl.DataType, null: bool
) -> None:
    # Rejected from the dtypes alone, also when no value reaches the union.
    s = pl.Series([None] if null else values, dtype=dtype)
    with pytest.raises(InvalidOperationError, match="cannot cast"):
        s.cast(target)
    lazy = s.to_frame().lazy().select(pl.col("").cast(target))
    with pytest.raises(InvalidOperationError, match="cannot cast"):
        lazy.collect_schema()


def test_union_cast_struct_with_union_to_scalar_rejected() -> None:
    for values in ([None], [{"x": None}]):
        s = pl.Series(values, dtype=pl.Struct({"x": U_I}))
        with pytest.raises(InvalidOperationError, match="cannot cast"):
            s.cast(pl.Int64)
        lazy = s.to_frame().lazy().select(pl.col("").cast(pl.Int64))
        with pytest.raises(InvalidOperationError, match="cannot cast"):
            lazy.collect_schema()


@pytest.mark.parametrize(
    "target",
    [
        pl.Struct({"x": U_I}),
        pl.List(pl.Struct({"x": U_I})),
        pl.Array(U_I, 1),
        pl.Map(pl.String, U_I),
    ],
)
def test_union_cast_null_to_nested(target: pl.DataType) -> None:
    s = pl.Series([None, None])
    assert_series_equal(s.cast(target), pl.Series([None, None], dtype=target))
    lazy = s.to_frame().lazy().select(pl.col("").cast(target))
    assert lazy.collect_schema()[""] == target


def union_key_map() -> pl.Series:
    keys = pl.Series(dense([0, 0], [0, 1], [pa.array([1, 2])], ["i"]))
    entries = pl.struct(
        pl.lit(keys).alias("key"), pl.lit(pl.Series(["x", "y"])).alias("value")
    )
    return pl.select(pl.concat_list(entries)).to_series().cast(pl.Map(U_I, pl.String))


def test_union_cast_map_key_widens() -> None:
    m = union_key_map()
    target = pl.Map(INT_STR, pl.String)
    out = m.cast(target)
    assert out.dtype == target
    assert_values(out, [{1: "x"}, {2: "y"}])
    lazy = m.to_frame().lazy().select(pl.col("key").cast(target))
    assert_series_equal(lazy.collect().to_series(), out)


@pytest.mark.parametrize("target_key", [INT_STR, STR_INT])
def test_union_map_key_widens_in_scan_and_replace(target_key: pl.Union) -> None:
    m = union_key_map()
    target = pl.Map(target_key, pl.String)
    expected = m.cast(target).to_frame("m")

    buf = io.BytesIO()
    m.to_frame("m").write_parquet(buf)
    lf = pl.scan_parquet(io.BytesIO(buf.getvalue()), schema={"m": target})
    assert_frame_equal(lf.collect(), expected)

    # A file whose key only reorders the variants.
    buf = io.BytesIO()
    m.cast(pl.Map(INT_STR, pl.String)).to_frame("m").write_parquet(buf)
    lf = pl.scan_parquet(io.BytesIO(buf.getvalue()), schema={"m": target})
    assert_frame_equal(lf.collect(), expected)

    wide = expected.to_series()
    out = wide.replace_strict(old=m.head(1), new=5, default=0)
    assert_series_equal(out, pl.Series("m", [5, 0], dtype=pl.Int32))


def test_union_cast_struct_map_key_widens_and_rescales() -> None:
    key = pl.Struct({"u": U_I, "d": pl.Decimal(10, 2)})
    keys = pl.struct(
        u=pl.union_value("i", pl.Series([1, 2])),
        d=pl.Series([Decimal("1.10"), Decimal("2.20")], dtype=pl.Decimal(10, 2)),
    )
    entries = pl.struct(keys.alias("key"), pl.Series(["x", "y"]).alias("value"))
    m = pl.select(pl.concat_list(entries)).to_series().cast(pl.Map(key, pl.String))

    target_key = pl.Struct({"u": STR_INT, "d": pl.Decimal(10, 1)})
    target = pl.Map(target_key, pl.String)
    out = m.cast(target)
    assert out.dtype == target
    lazy = m.to_frame("m").lazy().select(pl.col("m").cast(target))
    assert_series_equal(lazy.collect().to_series(), out, check_names=False)
    entries_dtype = pl.List(pl.Struct({"key": target_key, "value": pl.String}))
    key_out = out.cast(entries_dtype).explode().struct.field("key")
    assert_series_equal(
        key_out.struct.field("u"), pl.Series("u", [1, 2], dtype=STR_INT)
    )
    assert_values(
        key_out.struct.field("d"), [Decimal("1.1"), Decimal("2.2")], pl.Decimal(10, 1)
    )


def test_union_append_needs_same_variants() -> None:
    big = pl.Series(int_str())
    narrower = pl.Series(dense([0], [0], [pa.array([1])], ["i"]))
    reordered = big.cast(STR_INT)
    for left, right, msg in [
        (big, narrower, "different number of variants"),
        (narrower, big, "different number of variants"),
        (big, reordered, "variant names differ"),
    ]:
        with pytest.raises(pl.exceptions.SchemaError, match=msg):
            left.clone().append(right)
        with pytest.raises(pl.exceptions.SchemaError, match=msg):
            pl.concat([left.to_frame("u"), right.to_frame("u")])
        out = pl.concat(
            [left.to_frame("u"), right.to_frame("u")], how="vertical_relaxed"
        )
        assert_values(out.to_series(), to_pylist(left) + to_pylist(right))


def test_union_extend_appends_chunks() -> None:
    s = pl.Series([1], dtype=INT_STR)
    s.extend(pl.Series(["x", None], dtype=INT_STR))
    assert s.n_chunks() == 2
    assert_values(s, [1, "x", None])


def test_union_cast_rejects_placeholders_and_lists() -> None:
    s = pl.Series(dense([0], [0], [pa.array([[1]], pa.large_list(pa.int64()))], ["l"]))
    # `pl.List` is `List(Null)`, a list of nulls.
    with pytest.raises(InvalidOperationError, match="variant `l` has dtype"):
        s.cast(pl.Union({"l": pl.List}))
    with pytest.raises(InvalidOperationError, match="cannot be cast to"):
        s.cast(pl.String)
    with pytest.raises(InvalidOperationError, match="cannot be cast to"):
        s.to_frame().lazy().select(pl.col("").cast(pl.String)).collect_schema()


def test_union_supertypes() -> None:
    small = pl.Series([None], dtype=pl.Union({"i": pl.Int64}))
    big = pl.Series([None], dtype=pl.Union({"s": pl.String, "i": pl.Int64}))
    for a, b in [(small, big), (big, small)]:
        out = pl.select(pl.when(True).then(pl.lit(a)).otherwise(pl.lit(b))).to_series()
        assert out.dtype == big.dtype
        df = pl.concat([a.to_frame("u"), b.to_frame("u")], how="vertical_relaxed")
        assert df.schema["u"] == big.dtype

    # Reordered unions take the variant order that sorts first, at any depth.
    i_s = pl.Union({"i": pl.Int64, "s": pl.String})
    s_i = pl.Union({"s": pl.String, "i": pl.Int64})
    for first, second in [
        (i_s, s_i),
        (pl.List(i_s), pl.List(s_i)),
        (pl.Union({"u": i_s, "x": pl.Int8}), pl.Union({"u": s_i, "x": pl.Int8})),
        (pl.Union({"a": pl.Int8, "u": s_i}), pl.Union({"u": i_s, "a": pl.Int8})),
    ]:
        for left, right in [(first, second), (second, first)]:
            schema = {"l": left, "r": right}
            df = pl.DataFrame({"l": [None], "r": [None]}, schema=schema)
            out = df.select(pl.when(True).then("l").otherwise("r")).to_series()
            assert out.dtype == first

    out = pl.select(pl.when(True).then(pl.lit(small)).otherwise(None)).to_series()
    assert out.dtype == small.dtype
    other = pl.Series([None], dtype=pl.Union({"i": pl.Int32}))
    for o in [pl.lit("s"), pl.lit(1), pl.lit(other)]:
        with pytest.raises(pl.exceptions.SchemaError, match="supertype"):
            pl.select(pl.when(True).then(pl.lit(small)).otherwise(o))


def test_union_fill_null_keeps_variant_order() -> None:
    df = pl.DataFrame(
        {"u": ["x", 2, None], "fill": [None, None, 3]},
        schema={"u": STR_INT, "fill": INT_STR},
    )
    out = df.select(pl.col("u").fill_null(pl.col("fill"))).to_series()
    assert_values(out, ["x", 2, 3], STR_INT)


def test_union_index_of_narrower_union() -> None:
    df = pl.DataFrame({"u": ["x", 2]}, schema={"u": STR_INT})
    needle = pl.lit(2, dtype=pl.Union({"i": pl.Int64}))
    assert df.select(pl.col("u").index_of(needle)).item() == 1


def test_union_shift_with_fill() -> None:
    df = pl.DataFrame({"u": ["x", None, 2]}, schema={"u": INT_STR})
    out = df.select(pl.col("u").shift(1, fill_value=pl.lit(1, dtype=INT_STR)))
    assert_values(out.to_series(), [1, "x", None], INT_STR)


def variant_of(v: Any) -> str | None:
    return None if v is None else "s" if isinstance(v, str) else "i"


@pytest.mark.parametrize("s", messy_layouts())
def test_union_tag_and_field(s: pl.Series) -> None:
    values = to_pylist(s)
    tag_dtype = pl.Enum(["i", "s"])
    tags = [variant_of(v) for v in values]
    assert_series_equal(s.union.tag(), pl.Series("u", tags, dtype=tag_dtype))
    for name, dtype in [("i", pl.Int64), ("s", pl.String)]:
        expected = [v if variant_of(v) == name else None for v in values]
        assert_series_equal(s.union.field(name), pl.Series("u", expected, dtype=dtype))

    lf = (
        s.to_frame()
        .lazy()
        .select(t=pl.col("u").union.tag(), i=pl.col("u").union.field("i"))
    )
    assert lf.collect_schema() == {"t": tag_dtype, "i": pl.Int64}
    out = lf.collect()
    assert_values(out["t"], tags)
    assert_values(out["i"], [v if variant_of(v) == "i" else None for v in values])


def test_union_tag_and_field_errors() -> None:
    s = messy()
    with pytest.raises(pl.exceptions.StructFieldNotFoundError, match="no variant `z`"):
        s.union.field("z")
    with pytest.raises(InvalidOperationError, match="requires a Union dtype"):
        pl.Series([1]).union.tag()
    with pytest.raises(pl.exceptions.StructFieldNotFoundError, match="no variant `z`"):
        s.to_frame().lazy().select(pl.col("u").union.field("z")).collect_schema()


def test_union_value() -> None:
    df = pl.DataFrame({"x": [1, None, 3], "y": ["a", "b", None]})
    u = df.select(
        pl.when(pl.col("x").is_not_null())
        .then(pl.union_value("i", pl.col("x"), INT_STR))
        .otherwise(pl.union_value("s", pl.col("y"), INT_STR))
    ).to_series()
    assert u.dtype == INT_STR
    assert_values(u, [1, "b", 3])
    assert u.union.tag().to_list() == ["i", "s", "i"]

    # A null value gives a null row.
    out = df.select(pl.union_value("s", pl.col("y"), INT_STR)).to_series()
    assert out.null_count() == 1
    assert out.union.tag().to_list() == ["s", "s", None]

    # Multiple chunks.
    x = pl.concat([pl.Series("x", [1, 2]), pl.Series("x", [None, 4])], rechunk=False)
    lf = x.to_frame().lazy().select(pl.union_value("i", pl.col("x"), INT_STR))
    out = lf.collect().to_series()
    assert_values(out, [1, 2, None, 4])
    assert out.union.tag().to_list() == ["i", "i", None, "i"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, 1), (None, None), (pl.lit(1, pl.Int64), 1)],
)
def test_union_value_literals(value: Any, expected: Any) -> None:
    out = pl.select(pl.union_value("i", value, INT_STR)).to_series()
    assert out.dtype == INT_STR
    assert_values(out, [expected])
    out = pl.select(pl.union_value("s", "a", INT_STR)).to_series()
    assert_values(out, ["a"])


def test_union_value_nested_literals() -> None:
    dtype = pl.Union({"a": pl.Array(pl.Int64, 2), "l": pl.List(pl.Int8)})
    out = pl.select(
        a=pl.union_value("a", pl.concat_arr(pl.lit(1), pl.lit(2)), dtype),
        l=pl.union_value("l", pl.concat_list(pl.lit(1), pl.lit(2)), dtype),
    )
    assert out.dtypes == [dtype, dtype]
    assert_values(out["a"].union.field("a"), [[1, 2]], pl.Array(pl.Int64, 2))
    assert_values(out["l"].union.field("l"), [[1, 2]], pl.List(pl.Int8))
    with pytest.raises(pl.exceptions.SchemaError, match="cast the value first"):
        pl.select(
            pl.union_value("a", pl.concat_arr(pl.lit(1), pl.lit(2), pl.lit(3)), dtype)
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [("i", pl.lit(1, pl.Int32)), ("i", 1.5), ("i", "a"), ("s", 1)],
)
def test_union_value_dtype_mismatch(name: str, value: Any) -> None:
    with pytest.raises(pl.exceptions.SchemaError, match="cast the value first"):
        pl.select(pl.union_value(name, value, INT_STR))


def test_union_value_arguments() -> None:
    dtype = pl.Union({"a b": pl.Int64, "default": pl.String})
    out = pl.select(
        pl.union_value("a b", 1, dtype),
        pl.union_value("default", "x", dtype).alias("d"),
    )
    assert out.dtypes == [dtype, dtype]
    with pytest.raises(pl.exceptions.StructFieldNotFoundError, match="no variant `z`"):
        pl.select(pl.union_value("z", 1, INT_STR))
    with pytest.raises(InvalidOperationError, match="requires a Union dtype"):
        pl.select(pl.union_value("i", 1, pl.Int64))


def test_union_value_without_dtype() -> None:
    df = pl.DataFrame({"x": [1, None]}, schema={"x": pl.UInt8})
    exprs = {
        "c": pl.union_value("c", pl.col("x")),
        "i": pl.union_value("i", 1),
        "f": pl.union_value("f", 1.5),
        "s": pl.union_value("s", "a"),
        "l": pl.union_value("l", pl.concat_list(pl.lit(1), pl.lit(2))),
        "st": pl.union_value("st", pl.struct(a=1)),
        "m": pl.union_value(
            "m", pl.concat_list(pl.struct(key=pl.lit("x"), value=1)).list.to_map()
        ),
    }
    out = df.select(**exprs)
    assert df.lazy().select(**exprs).collect_schema() == out.schema
    expected = pl.DataFrame(
        {
            "c": [1, None],
            "i": [1, 1],
            "f": [1.5, 1.5],
            "s": ["a", "a"],
            "l": [[1, 2], [1, 2]],
            "st": [{"a": 1}, {"a": 1}],
            "m": [{"x": 1}, {"x": 1}],
        },
        schema={
            "c": pl.Union({"c": pl.UInt8}),
            "i": pl.Union({"i": pl.Int32}),
            "f": pl.Union({"f": pl.Float64}),
            "s": pl.Union({"s": pl.String}),
            "l": pl.Union({"l": pl.List(pl.Int32)}),
            "st": pl.Union({"st": pl.Struct({"a": pl.Int32})}),
            "m": pl.Union({"m": pl.Map(pl.String, pl.Int32)}),
        },
    )
    assert_frame_equal(out, expected)
    with pytest.raises(InvalidOperationError, match="dtype="):
        pl.select(pl.union_value("n", None))


def match_frame() -> pl.DataFrame:
    df = pl.DataFrame({"x": [1, None, 3, None], "y": ["a", "bc", "d", None]})
    return df.with_columns(
        k=pl.Series([5, 6, 7, 8]),
        u=pl.when(pl.col("x").is_not_null())
        .then(pl.union_value("i", pl.col("x"), INT_STR))
        .otherwise(pl.union_value("s", pl.col("y"), INT_STR)),
    )


@pytest.mark.parametrize(
    ("expr", "expected", "dtype"),
    [
        (
            pl.col("u").union.match(
                i=pl.element() * 10, s=pl.element().str.len_chars().cast(pl.Int64)
            ),
            [10, 2, 30, None],
            pl.Int64,
        ),
        (pl.col("u").union.match(i=pl.element(), default=0), [1, 0, 3, None], pl.Int64),
        (
            pl.col("u").union.match(i=pl.element(), default=None),
            [1, None, 3, None],
            pl.Int64,
        ),
        (
            pl.col("u").union.match({"s": pl.element()}, i=pl.lit("int")),
            ["int", "bc", "int", None],
            pl.String,
        ),
        # Arms can refer to other columns.
        (
            pl.col("u").union.match(i=pl.element() + pl.col("k"), s=pl.col("k")),
            [6, 6, 10, None],
            pl.Int64,
        ),
        # `element()` in a nested `eval` is the list element.
        (
            pl.col("u").union.match(
                i=pl.concat_list(pl.element()).list.eval(pl.element() * 2),
                default=None,
            ),
            [[2], None, [6], None],
            pl.List(pl.Int64),
        ),
    ],
)
def test_union_match(expr: pl.Expr, expected: list[Any], dtype: pl.DataType) -> None:
    df = match_frame()
    lf = df.lazy().select(expr)
    assert lf.collect_schema() == {"u": dtype}
    out = lf.collect().to_series()
    assert out.dtype == dtype
    assert_values(out, expected)


def test_union_match_converts_unions() -> None:
    to = pl.Union({"n": pl.Int64, "t": pl.String})
    out = match_frame().select(
        pl.col("u").union.match(
            i=pl.union_value("n", pl.element(), to),
            s=pl.union_value("t", pl.element(), to),
        )
    )
    assert out.schema == {"u": to}
    assert_values(out.to_series(), [1, "bc", 3, None])
    assert out.to_series().union.tag().to_list() == ["n", "t", "n", None]


def test_union_match_nested() -> None:
    inner = pl.Union({"a": pl.Int64})
    df = match_frame()
    # The inner `element()` is the inner union's variant.
    out = df.select(
        pl.col("u").union.match(
            i=pl.union_value("a", pl.element(), inner).union.match(a=pl.element() + 1),
            default=None,
        )
    )
    assert_values(out.to_series(), [2, None, 4, None], pl.Int64)
    out = df.select(
        pl.concat_list("u").list.eval(
            pl.element().union.match(i=pl.element(), default=-1)
        )
    )
    assert_values(out.to_series(), [[1], [-1], [3], [None]], pl.List(pl.Int64))


@pytest.mark.parametrize(
    ("expr", "error", "match"),
    [
        (
            pl.col("u").union.match(i=pl.element()),
            InvalidOperationError,
            r"no arm for the variants \[`s`\]",
        ),
        (
            pl.col("u").union.match(i=1, s=1, z=1),
            pl.exceptions.StructFieldNotFoundError,
            "no variant `z`",
        ),
        (
            pl.col("u").union.match(i=pl.element(), s=pl.element()),
            pl.exceptions.SchemaError,
            "same dtype",
        ),
        (
            pl.col("u").union.match(i=pl.element(), default=1.5),
            pl.exceptions.SchemaError,
            "same dtype",
        ),
        (
            pl.col("u").union.match(i=pl.element().sum(), default=0),
            InvalidOperationError,
            "must be elementwise",
        ),
        (
            pl.col("u").union.match(i=pl.all(), default=0),
            InvalidOperationError,
            "single expression",
        ),
        (
            pl.col("k").union.match(default=1),
            InvalidOperationError,
            "requires a Union dtype",
        ),
    ],
)
def test_union_match_errors(expr: pl.Expr, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        match_frame().lazy().select(expr).collect_schema()


def test_union_match_arguments() -> None:
    dtype = pl.Union({"a b": pl.Int64, "default": pl.Int64})
    df = pl.select(u=pl.union_value("a b", pl.Series([1, 2]), dtype))
    out = df.select(pl.col("u").union.match({"a b": pl.element(), "default": 0}))
    assert_values(out.to_series(), [1, 2], pl.Int64)
    with pytest.raises(ValueError, match="more than once"):
        pl.col("u").union.match({"i": 1}, i=2)


def test_union_match_selectors_read_frame_columns() -> None:
    lf = pl.LazyFrame(
        {"x": [10, 20], "": [100, 200], "u": pl.Series([1, "a"], dtype=INT_STR)}
    )
    arm = pl.element() + pl.first() + pl.col("")
    out = lf.select(pl.col("u").union.match(i=arm, default=pl.nth(0))).collect()
    assert out["u"].to_list() == [111, 20]


def test_union_match_date_format() -> None:
    lf = pl.LazyFrame({"u": pl.Series(["2020-01-03", "04/02/2020"], dtype=INT_STR)})
    with pytest.raises(InvalidOperationError, match="must be elementwise"):
        lf.select(
            pl.col("u").union.match(
                s=pl.element().str.to_date(strict=False), default=None
            )
        ).collect_schema()

    arm = pl.element().str.to_date("%Y-%m-%d", strict=False)
    out = lf.select(pl.col("u").union.match(s=arm, default=None)).collect()
    assert out["u"].to_list() == [date(2020, 1, 3), None]


def test_union_match_shared_plan_renamed_predicates() -> None:
    base = pl.LazyFrame(
        {"u": pl.Series([5, 5, 5], dtype=INT_STR), "x": [1, 9, 1], "z": [9, 1, 9]}
    ).with_row_index()
    pred = pl.col("u").union.match(i=pl.element() > pl.col("y"), default=False)
    a = base.select("index", "u", y="x").filter(pred)
    b = base.select("index", "u", y="z").filter(pred)
    assert pl.concat([a, b]).collect()["index"].to_list() == [0, 2, 1]


def test_union_match_io_plugin_renamed_predicate() -> None:
    from polars.io.plugins import register_io_source

    df = pl.DataFrame({"u": pl.Series([5, "a"], dtype=INT_STR), "x": [1, 9]})

    def read(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        assert predicate is not None
        yield df.filter(predicate).select(with_columns or df.columns)

    lf = register_io_source(read, schema=df.schema).rename({"x": "y"})
    y = pl.struct("y").struct.field("y")
    pred = pl.col("u").union.match(i=pl.element() > y, default=y < 5)
    assert lf.filter(pred).collect().rows() == [(5, 1)]


def test_union_match_plan() -> None:
    lf = (
        match_frame()
        .lazy()
        .select(pl.col("u").union.match(i=pl.element() + pl.col("k"), default=0))
    )
    assert "union.match" in lf.explain()
    assert_values(lf.collect().to_series(), [6, 0, 10, None], pl.Int64)
    # `pl.field` is read at the rows of the arm.
    lf = (
        match_frame()
        .lazy()
        .select(
            pl.struct("u", "k").struct.with_fields(
                m=pl.field("u").union.match(i=pl.element() + pl.field("k"), default=0)
            )
        )
    )
    assert_values(
        lf.collect().to_series().struct.field("m"), [6, 0, 10, None], pl.Int64
    )


def test_union_match_overwrites_struct_field() -> None:
    expr = pl.field("u").union.match(i=pl.element(), default=0)
    out = match_frame().lazy().select(pl.struct("u").struct.with_fields(expr)).collect()
    assert_values(out.to_series().struct.field("u"), [1, 0, 3, None], pl.Int64)


def test_union_match_arm_only_sees_its_rows() -> None:
    # The `i` arm fails on the `s` row's text.
    dtype = pl.Union({"i": pl.Int64, "s": pl.String})
    lf = pl.LazyFrame(
        {
            "st": [{"text": "7"}, {"text": "bad"}],
            "u": pl.Series([1, "x"], dtype=dtype),
        }
    )
    parse = pl.field("text").cast(pl.Int64)
    m = pl.col("u").union.match(i=parse, s=pl.lit(0))
    out = lf.select(pl.col("st").struct.with_fields(r=m)).collect().unnest("st")
    assert_values(out["r"], [7, 0], pl.Int64)


def test_union_match_reads_outer_values() -> None:
    lf = match_frame().lazy()
    # `k2` is computed in the plan; the arm reads it, the default reads `k`.
    q = lf.with_columns(k2=pl.col("k") * 2).select(
        pl.col("u").union.match(i=pl.element() + pl.col("k2"), default=pl.col("k"))
    )
    assert_values(q.collect().to_series(), [11, 6, 17, None], pl.Int64)

    # The default of the inner match reads the element of the outer arm.
    inner = pl.Union({"a": pl.Int64, "b": pl.Int64})
    arm = (
        pl.when(pl.element() > 1)
        .then(pl.union_value("b", pl.element() * 100, inner))
        .otherwise(pl.union_value("a", pl.element(), inner))
        .union.match(a=pl.element() * 2, default=pl.element() + 1)
    )
    out = lf.select(pl.col("u").union.match(i=arm, default=0)).collect()
    assert_values(out.to_series(), [2, 0, 4, None], pl.Int64)


def test_union_match_field_and_column_inputs_stay_apart() -> None:
    dtype = pl.Union({"i": pl.Int64})
    lf = pl.LazyFrame(
        {
            "s": [{"k": 1, "u": 0}, {"k": 2, "u": 0}],
            "k": [10, 20],
        }
    ).with_columns(
        pl.col("s").struct.with_fields(u=pl.union_value("i", pl.field("u"), dtype))
    )
    for arm in [pl.field("k") + pl.col("k"), pl.col("k") + pl.field("k")]:
        match = pl.field("u").union.match(i=arm)
        out = lf.select(pl.col("s").struct.with_fields(r=match)).collect()
        assert_values(out.unnest("s")["r"], [11, 22], pl.Int64)

    # The default reads the element of the `eval` around the match.
    lf = pl.LazyFrame({"l": [[1, 2], [3]], "k": [10, 20]})
    union = pl.union_value("i", pl.element(), dtype)
    match = union.union.match(default=pl.element() + pl.col("k"))
    lists = lf.select(pl.col("l").list.eval(match)).collect().to_series()
    assert_values(lists, [[11, 12], [23]], pl.List(pl.Int64))


def test_union_match_nested_eval_reads_column() -> None:
    dtype = pl.Union({"l": pl.List(pl.Int64)})
    u = pl.Series([[1, 2], [3]], dtype=dtype)
    for values, read, expected in [
        ([1.5, 2.25], pl.element() + pl.col("v"), [[2.5, 3.5], [5.25]]),
        (["010", "020"], pl.col("v"), [["010"], ["020"]]),
    ]:
        lf = pl.LazyFrame({"u": u, "v": values})
        arm = pl.element().list.eval(read)
        out = lf.select(pl.col("u").union.match(l=arm)).collect().to_series()
        assert out.to_list() == expected


def test_union_match_outer_column_dtype() -> None:
    dtype = pl.Union({"f": pl.Float64})
    lf = pl.LazyFrame(
        {
            "u": pl.Series([1.5, 2.25], dtype=dtype),
            "k": [10, 20],
            "values": [[1.0], [2.0, 3.0]],
        }
    )
    column = pl.col("values")
    arm = pl.element().cast(pl.dtype_of(column.list.first()))
    out = lf.select(pl.col("u").union.match(f=arm)).collect().to_series()
    assert_values(out, [1.5, 2.25], pl.Float64)
    with pytest.raises(ColumnNotFoundError, match="values"):
        lf.drop("values").select(pl.col("u").union.match(f=arm)).collect_schema()

    inner = pl.Union({"a": pl.Float64})
    arm = pl.union_value("a", pl.element(), inner).union.match(
        a=column.list.sum() + pl.col("k") + pl.element()
    )
    out = lf.select(pl.col("u").union.match(f=arm)).collect().to_series()
    assert_values(out, [12.5, 27.25], pl.Float64)


def test_union_match_outer_column_name() -> None:
    column = pl.col("value")
    lf = pl.LazyFrame({"value": [1.5, 2.25]})

    # The return dtype of a function is resolved against the frame.
    dtype = pl.Union({"i": pl.Int64})
    arm = column.map_batches(
        lambda s: s, return_dtype=pl.dtype_of(column), is_elementwise=True
    )
    q = lf.select(pl.lit(pl.Series([7, 3], dtype=dtype)).union.match(i=arm))
    assert_values(q.collect().to_series(), [1.5, 2.25], pl.Float64)

    dtype = pl.Union({"l": pl.List(pl.Int64)})
    union = pl.lit(pl.Series([[1], [2]], dtype=dtype))
    arm = pl.element().list.eval(pl.struct(column.name.keep()))
    q = lf.select(union.union.match(l=arm))
    fields = pl.Struct({"value": pl.Float64})
    assert q.collect_schema().dtypes() == [pl.List(fields)]
    assert q.collect().to_series().to_list() == [
        [{"value": 1.5}],
        [{"value": 2.25}],
    ]

    # A field is not a column, in an `eval` of an arm as outside of one.
    arm = pl.element().list.eval(pl.struct(pl.field("a").name.keep()))
    q = lf.select(s=pl.struct(a="value", u=union)).select(
        pl.col("s").struct.with_fields(r=pl.field("u").union.match(l=arm))
    )
    with pytest.raises(InvalidOperationError, match="expected at least one column"):
        q.collect_schema()


def test_union_match_arm_of_nested_literals() -> None:
    dtype = pl.Union({"i": pl.Int64})
    arms: list[tuple[pl.Expr, pl.DataType, Any]] = [
        ((pl.lit(4) + 3).implode(), pl.List(pl.Int32), [7]),
        (pl.struct(a=pl.lit(1)), pl.Struct({"a": pl.Int32}), {"a": 1}),
    ]
    unions: list[list[int | None]] = [[1, None], [None, None]]
    for arm, expected_dtype, value in arms:
        for values in unions:
            lf = pl.LazyFrame({"u": pl.Series(values, dtype=dtype)})
            q = lf.select(pl.col("u").union.match(i=arm))
            assert q.collect_schema() == {"u": expected_dtype}
            expected = [None if v is None else value for v in values]
            assert_values(q.collect().to_series(), expected, expected_dtype)


def test_union_match_arms_of_nested_literals_in_any_order() -> None:
    lf = pl.LazyFrame({"u": pl.Series([7, "abc", None], dtype=INT_STR)})
    cases: list[tuple[pl.Expr, pl.Expr, pl.DataType, list[Any]]] = [
        (
            pl.concat_list(pl.lit(1)),
            pl.concat_list(pl.lit(2**40)),
            pl.List(pl.Int64),
            [[1], [2**40], None],
        ),
        (
            pl.struct(a=pl.lit(1)),
            pl.struct(a=pl.lit(2**40)),
            pl.Struct({"a": pl.Int64}),
            [{"a": 1}, {"a": 2**40}, None],
        ),
        (
            pl.concat_list(pl.struct(key=pl.lit("x"), value=1)).list.to_map(),
            pl.concat_list(pl.struct(key=pl.lit("x"), value=2**40)).list.to_map(),
            pl.Map(pl.String, pl.Int64),
            [{"x": 1}, {"x": 2**40}, None],
        ),
        # A nested literal takes the dtype of its kind that another arm gives.
        (
            pl.concat_list(pl.lit(1)),
            pl.concat_list(pl.lit(2, dtype=pl.Int16)),
            pl.List(pl.Int16),
            [[1], [2], None],
        ),
        (
            pl.concat_list(pl.lit(None)),
            pl.concat_list(pl.lit(2.5)),
            pl.List(pl.Float64),
            [[None], [2.5], None],
        ),
    ]
    for i, s, dtype, expected in cases:
        for arms in [{"i": i, "s": s}, {"s": s, "i": i}]:
            q = lf.select(pl.col("u").union.match(arms))
            assert q.collect_schema() == {"u": dtype}
            assert_values(q.collect().to_series(), expected, dtype)
        q = lf.select(pl.col("u").union.match(s=s, default=i))
        assert q.collect_schema() == {"u": dtype}
        assert_values(q.collect().to_series(), expected, dtype)

    # Different concrete dtypes still don't combine.
    arms = {
        "i": pl.concat_list(pl.lit(1, dtype=pl.Int32)),
        "s": pl.concat_list(pl.lit(2, dtype=pl.Int64)),
    }
    with pytest.raises(SchemaError, match="must have the same dtype"):
        lf.select(pl.col("u").union.match(arms)).collect_schema()
    arms = {"i": pl.concat_list(pl.lit(1)), "s": pl.concat_list(pl.lit("a"))}
    with pytest.raises(SchemaError, match="must have the same dtype"):
        lf.select(pl.col("u").union.match(arms)).collect_schema()


def test_union_match_nested_eval_field_is_not_a_column() -> None:
    dtype = pl.Union({"l": pl.List(pl.Int64)})
    lf = pl.LazyFrame({"a": [1, 2], "u": pl.Series([[0], [0, 0]], dtype=dtype)})
    lf = lf.select(s=pl.struct("a", "u"))
    field = pl.field("a")
    column = pl.col("a")
    for read in [field + column, column + field]:
        arm = pl.element().list.eval(pl.element() + read)
        match = pl.field("u").union.match(l=arm)
        with pytest.raises(ColumnNotFoundError, match="a"):
            lf.select(pl.col("s").struct.with_fields(r=match)).collect_schema()


def test_union_match_arm_must_stay_elementwise_after_type_coercion() -> None:
    lf = pl.LazyFrame({"u": pl.Series([7, 3, 7, 9], dtype=pl.Union({"i": pl.Int64}))})
    lf = lf.with_columns(k=pl.Series([3, 7, 0, 9]))
    # Type coercion makes the column one list of its values, an aggregation.
    for arm in [
        pl.element().replace_strict(pl.col("k"), 99, default=-1),
        pl.element().replace(pl.col("k"), 99),
    ]:
        q = lf.select(pl.col("u").union.match(i=arm))
        with pytest.raises(InvalidOperationError, match="must be elementwise"):
            q.collect_schema()
        with pytest.raises(InvalidOperationError, match="must be elementwise"):
            q.collect()

    arm = pl.element().replace_strict([3, 7], [1, 2], default=-1)
    out = lf.select(pl.col("u").union.match(i=arm)).collect().to_series()
    assert_values(out, [2, 1, 2, -1], pl.Int64)

    # A set that does not depend on the frame is a list of values.
    for values in [
        pl.lit(4) + 3,
        pl.lit(-7).abs(),
        pl.lit(7).implode(),
        pl.lit(pl.Series([7, 8])).implode(),
    ]:
        arm = pl.element().replace_strict(values, 99, default=-1)
        out = lf.select(pl.col("u").union.match(i=arm)).collect().to_series()
        assert out.to_list() == [99, -1, 99, -1]
    with pytest.raises(InvalidOperationError, match="must be elementwise"):
        lf.select(
            pl.col("u").union.match(i=pl.element().is_in(pl.col("k").max().implode()))
        ).collect_schema()

    # An argument that must be a scalar cannot be a value per row of the arm.
    lists = pl.Union({"l": pl.List(pl.Int64)})
    lf = pl.LazyFrame({"u": pl.Series([[1, 2]], dtype=lists), "k": [1]})
    arm = pl.element().list.count_matches(pl.col("k"))
    with pytest.raises(ShapeError, match="must be a scalar value"):
        lf.select(pl.col("u").union.match(l=arm)).collect_schema()


def test_union_match_fallible_arm_keeps_its_filter() -> None:
    dtype = pl.Union({"s": pl.String})
    lf = pl.LazyFrame(
        {"u": pl.Series(["7", "bad"], dtype=dtype), "keep": [True, False]}
    )
    arm = pl.element().cast(pl.Int64)
    out = lf.filter("keep").filter(pl.col("u").union.match(s=arm) > 0).collect()
    assert out["keep"].to_list() == [True]


def test_union_match_guarded_when_in_arm() -> None:
    dtype = pl.Union({"s": pl.String})
    lf = pl.LazyFrame(
        {
            "u": pl.Series(["7", "bad", "8"], dtype=dtype),
            "ok": [True, False, True],
            "s": ["1", "bad", "3"],
        }
    )
    is_ok = pl.when("ok")
    for arm, expected in [
        (is_ok.then(pl.col("s").cast(pl.Int64)).otherwise(0), [1, 0, 3]),
        (is_ok.then(pl.element().cast(pl.Int64)).otherwise(0), [7, 0, 8]),
    ]:
        out = lf.select(pl.col("u").union.match(s=arm)).collect().to_series()
        assert_values(out, expected, pl.Int64)

    arm = pl.when(pl.field("ok")).then(pl.field("s").cast(pl.Int64)).otherwise(0)
    match = pl.field("u").union.match(s=arm)
    q = lf.select(s=pl.struct(pl.all())).select(
        pl.col("s").struct.with_fields(r=match).struct.field("r")
    )
    assert_values(q.collect().to_series(), [1, 0, 3], pl.Int64)


def test_union_match_missing_column_in_nested_eval() -> None:
    dtype = pl.Union({"l": pl.List(pl.Int64)})
    lf = pl.LazyFrame({"u": pl.Series([[1]], dtype=dtype)})
    arm = pl.element().list.eval(pl.element() + pl.col("missing"))
    with pytest.raises(ColumnNotFoundError, match="missing"):
        lf.select(pl.col("u").union.match(l=arm)).collect_schema()


def test_union_match_expr_meta() -> None:
    import polars.selectors as cs

    m = pl.col("u").union.match(
        {"a b": pl.element() + pl.col("j") + cs.by_name("k")},
        i=pl.element(),
        default=pl.col("k"),
    )
    assert not m.meta.has_multiple_outputs()
    assert cs.union().union.match(i=pl.element(), default=0).meta.has_multiple_outputs()
    # The arms' reads of outer columns are roots; a selector is not a column yet.
    assert sorted(m.meta.root_names()) == ["j", "k", "u"]
    for fmt in ["binary", "json"]:
        data = m.meta.serialize(format=fmt)  # type: ignore[call-overload]
        source = io.BytesIO(data) if fmt == "binary" else io.StringIO(data)
        assert pl.Expr.deserialize(source, format=fmt).meta.eq(m)  # type: ignore[arg-type]
    assert str(m).startswith('col("u").union.match(a b=')


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        ("column", [1, 2, 3, 4, 1, 2, 6, 7, 8, None]),
        # The arms read the union after a reverse and `k` as is.
        ("reversed", [None, 1, 2, 3, 2, 1, 4, 3, 2, 1]),
        ("with_fields", [1, 2, 3, 4, 1, 2, 6, 7, 8, None]),
    ],
)
def test_union_match_arms_see_their_rows(context: str, expected: list[Any]) -> None:
    seen: dict[str, list[int]] = {"i": [], "s": [], "default": []}

    def record(name: str) -> pl.Expr:
        def f(s: pl.Series) -> pl.Series:
            seen[name].append(len(s))
            return s.cast(pl.String).str.len_bytes().cast(pl.Int64)

        return pl.element().map_batches(f, pl.Int64, is_elementwise=True)

    def default(s: pl.Series) -> pl.Series:
        seen["default"].append(len(s))
        return s

    def match(u: pl.Expr, k: pl.Expr) -> pl.Expr:
        return u.union.match(
            i=record("i"),
            s=record("s"),
            default=k.map_batches(default, pl.Int64, is_elementwise=True),
        )

    dtype = pl.Union({"i": pl.Int64, "s": pl.String, "f": pl.Float64})
    df = pl.select(
        u=pl.union_value("i", pl.Series([1, 22, 333, 4444]), dtype)
        .append(pl.union_value("s", pl.Series(["a", "bb"]), dtype))
        .append(pl.union_value("f", pl.Series([1.0, 2.0, 3.0]), dtype))
        .append(pl.lit(None, dtype=dtype)),
        k=pl.int_range(10),
    )
    if context == "column":
        expr = match(pl.col("u"), pl.col("k"))
    elif context == "reversed":
        expr = match(pl.col("u").reverse(), pl.col("k"))
    else:
        expr = (
            pl.struct("u", "k")
            .struct.with_fields(m=match(pl.field("u"), pl.field("k")))
            .struct.field("m")
        )
    out = df.lazy().select(expr).collect()
    assert_values(out.to_series(), expected)
    assert sum(seen["i"]) == 4
    assert sum(seen["s"]) == 2
    assert sum(seen["default"]) == 3


def test_union_match_in_pivot_keeps_its_element() -> None:
    df = match_frame().with_columns(c=pl.Series(["a", "b", "a", "b"]), g=0)
    out = df.pivot(
        "c",
        index="g",
        values="u",
        aggregate_function=pl.element()
        .first()
        .union.match(
            i=pl.element() * 10, s=pl.element().str.len_bytes().cast(pl.Int64)
        ),
    )
    schema = {"g": pl.Int32, "a": pl.Int64, "b": pl.Int64}
    assert_frame_equal(out, pl.DataFrame({"g": [0], "a": [10], "b": [2]}, schema))


def test_union_match_arm_list_eval_reads_struct_field() -> None:
    dtype = pl.Union({"l": pl.List(pl.Int64), "i": pl.Int64})
    lf = pl.LazyFrame(
        {
            "u": pl.Series([[1, 2], 5, [3], None, [4, 5, 6]], dtype=dtype),
            "k": [10, 20, 30, 40, 50],
            "x": [1, 2, 3, 4, 5],
        }
    ).select("k", "x", s=pl.struct(k=pl.col("k") * 100, u="u"))
    read = pl.col("k") + pl.field("k") + pl.col("x")
    arm = pl.element().list.eval(pl.element() + read)
    match = pl.field("u").union.match(l=arm, i=pl.concat_list(pl.element() + read))
    out = lf.select(pl.col("s").struct.with_fields(r=match)).collect().unnest("s")
    expected = [[1012, 1013], [2027], [3036], None, [5059, 5060, 5061]]
    assert_values(out["r"], expected, pl.List(pl.Int64))

    # A nested `eval` and a nested match read the field through the `eval` around them.
    lists = pl.Union({"l": pl.List(pl.List(pl.Int64))})
    inner = pl.Union({"a": pl.Int64})
    value = pl.union_value("a", pl.element(), inner).union.match(
        a=pl.element() + pl.field("k")
    )
    arm = pl.element().list.eval(pl.element().list.eval(value).list.sum())
    lf = pl.LazyFrame(
        {"u": pl.Series([[[1, 2], [3]], [[4]]], dtype=lists), "k": [10, 30]}
    ).select(s=pl.struct("k", "u"))
    match = pl.field("u").union.match(l=arm)
    out = lf.select(pl.col("s").struct.with_fields(r=match)).collect().unnest("s")
    assert_values(out["r"], [[23, 13], [34]], pl.List(pl.Int64))


def test_union_match_in_eval_reads_columns() -> None:
    df = match_frame().with_columns(l=pl.concat_list("u", "u"))
    out = df.select(
        pl.col("l").list.eval(
            pl.element().union.match(i=pl.element() + pl.col("k"), s=pl.col("k"))
        )
    )
    assert_values(
        out.to_series(), [[6, 6], [6, 6], [10, 10], [None, None]], pl.List(pl.Int64)
    )


@pytest.mark.parametrize("s", messy_layouts())
def test_union_match_layouts(s: pl.Series) -> None:
    df = pl.DataFrame({"u": s, "k": range(len(s))})
    tags = s.union.tag().to_list()
    ints = s.union.field("i").to_list()
    strs = s.union.field("s").to_list()
    out = df.lazy().select(
        a=pl.col("u").union.match(
            i=pl.element() * 10 + pl.col("k"),
            s=pl.element().str.len_bytes().cast(pl.Int64),
        ),
        b=pl.col("u").union.match(s=pl.element() + "!", default=pl.lit("int")),
        c=pl.col("u").union.match(i=pl.element(), default=pl.col("k")),
    )
    expected = {
        "a": [
            None if t is None else w if t == "s" else None if v is None else v * 10 + k
            for k, (t, v, w) in enumerate(
                zip(
                    tags,
                    ints,
                    [None if x is None else len(x) for x in strs],
                    strict=True,
                )
            )
        ],
        "b": [
            None if t is None else "int" if t == "i" else None if w is None else w + "!"
            for t, w in zip(tags, strs, strict=True)
        ],
        "c": [
            None if t is None else v if t == "i" else k
            for k, (t, v) in enumerate(zip(tags, ints, strict=True))
        ],
    }
    schema = {"a": pl.Int64, "b": pl.String, "c": pl.Int64}
    assert_frame_equal(out.collect(), pl.DataFrame(expected, schema))


def test_union_sinks_cut_morsels_at_the_arrow_offset_limit(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # Tests lower the limit of `i32::MAX` to cut a frame of a few rows.
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "2")
    dtype = pl.Union({"m": pl.Map(pl.String, pl.Int64), "i": pl.Int64})
    df = pl.DataFrame(
        {"u": pl.Series([{"k": 1}, 2, {"k": 3}, 4, 5, None], dtype=dtype)}
    )

    f = io.BytesIO()
    df.lazy().sink_ipc(f)
    f.seek(0)
    with pa.ipc.open_file(f) as reader:
        batches = [reader.get_batch(i) for i in range(reader.num_record_batches)]
    assert [batch.num_rows for batch in batches] == [2, 2, 2]
    f.seek(0)
    assert_frame_equal(pl.read_ipc(f), df)

    f = io.BytesIO()
    df.lazy().sink_parquet(f)
    f.seek(0)
    metadata = pq.ParquetFile(f).metadata
    row_groups = [metadata.row_group(i) for i in range(metadata.num_row_groups)]
    assert [row_group.num_rows for row_group in row_groups] == [2, 2, 2]
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_union_sink_cuts_maps_in_a_union_of_several_chunks(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "6")
    maps = pl.Map(pl.String, pl.Int64)
    dtype = pl.Union({"m": maps})
    chunk = pl.DataFrame({"m": pl.Series([{"a": 1, "b": 2, "c": 3}] * 2, dtype=maps)})
    df = pl.concat([chunk, chunk], rechunk=False).select(
        u=pl.union_value("m", pl.col("m"), dtype)
    )
    assert df.n_chunks() == 2

    f = io.BytesIO()
    df.lazy().sink_ipc(f)
    f.seek(0)
    with pa.ipc.open_file(f) as reader:
        batches = [reader.get_batch(i) for i in range(reader.num_record_batches)]
    assert [batch.num_rows for batch in batches] == [2, 2]
    f.seek(0)
    assert_frame_equal(pl.read_ipc(f), df)


def test_union_match_scalar_union_draws_per_row() -> None:
    dtype = pl.Union({"l": pl.List(pl.Int64)})
    u = pl.union_value("l", pl.lit(list(range(1000))), dtype)
    df = pl.DataFrame({"a": range(500)}).with_columns(u=u)
    arm = pl.element().list.sample(n=1).list.first()
    draws = pl.col("u").union.match(l=arm).n_unique()
    assert df.select(draws).item() > 100
    assert df.lazy().select(draws).collect().item() > 100


def test_union_match_scalar_union_on_empty_frame() -> None:
    df = pl.LazyFrame({"k": pl.Series([], dtype=pl.Int64)})
    u = pl.union_value("i", 1, INT_STR)
    out = df.select(u.union.match(i=pl.element() + pl.col("k"), default=0)).collect()
    assert out.shape == (0, 1)


def test_union_match_scalar_union() -> None:
    df = match_frame()
    u = pl.union_value("i", pl.lit(2), INT_STR)
    out = df.lazy().select(
        a=u.union.match(i=pl.element() + pl.col("k"), default=0),
        b=u.union.match(i=pl.element() + 1, default=0),
    )
    expected = pl.DataFrame({"a": [7, 8, 9, 10], "b": [3, 3, 3, 3]})
    assert_frame_equal(out.collect(), expected)


def test_union_match_group_by_and_over() -> None:
    df = match_frame().with_columns(g=pl.Series([0, 1, 0, 1]))
    m = pl.col("u").union.match(i=pl.element() + pl.col("k"), s=pl.col("k"))
    out = (
        df.lazy()
        .group_by("g", maintain_order=True)
        .agg(m.alias("m"), m.sum().alias("sum"), m.first().alias("first"))
        .collect()
    )
    expected = pl.DataFrame(
        {"g": [0, 1], "m": [[6, 10], [6, None]], "sum": [16, 6], "first": [6, 6]}
    )
    assert_frame_equal(out, expected)
    out = (
        df.lazy()
        .select(
            m.over("g").alias("m"),
            m.sum().over("g").alias("sum"),
            m.cum_sum().over("g").alias("cum_sum"),
        )
        .collect()
    )
    expected = pl.DataFrame(
        {"m": [6, 6, 10, None], "sum": [16, 6, 16, 6], "cum_sum": [6, 6, 16, None]}
    )
    assert_frame_equal(out, expected)


def test_union_match_in_eval_reads_list_element() -> None:
    out = (
        match_frame()
        .lazy()
        .select(
            pl.col("u")
            .implode()
            .list.eval(
                pl.element().union.match(
                    i=pl.element(),
                    default=pl.element()
                    .union.field("s")
                    .str.len_bytes()
                    .cast(pl.Int64),
                )
            )
        )
        .collect()
    )
    assert_values(out.to_series(), [[1, 2, 3, None]], pl.List(pl.Int64))


def test_union_selectors() -> None:
    import polars.selectors as cs

    df = match_frame().with_columns(v=pl.lit("a", dtype=STR_INT))
    assert df.select(cs.union()).columns == ["u", "v"]
    assert df.select(~cs.union()).columns == ["x", "y", "k"]
    assert df.select(cs.nested()).columns == ["u", "v"]
    assert repr(cs.union()) == "cs.union()"
    assert df.select(cs.by_dtype(pl.Union)).columns == ["u", "v"]
    assert df.select(cs.by_dtype(INT_STR)).columns == ["u"]
    out = df.select(cs.union().union.match(i=pl.element(), default=0))
    assert_values(out["u"], [1, 0, 3, None], pl.Int64)
    assert_values(out["v"], [0, 0, 0, 0], pl.Int64)


@pytest.mark.parametrize("s", messy_layouts())
def test_union_distinct_flags(s: pl.Series) -> None:
    values = to_pylist(s)
    keys = [(variant_of(v), v) for v in values]
    first = [keys.index(k) == i for i, k in enumerate(keys)]
    last = [len(keys) - 1 - keys[::-1].index(k) == i for i, k in enumerate(keys)]
    unique = [keys.count(k) == 1 for k in keys]
    assert s.is_first_distinct().to_list() == first
    assert s.is_last_distinct().to_list() == last
    assert s.is_unique().to_list() == unique
    assert s.is_duplicated().to_list() == [not u for u in unique]


def json_encodings(df: pl.DataFrame) -> tuple[str, str, bytes, pl.Series]:
    """The column `u` of `df` written by every JSON writer."""
    buf = io.BytesIO()
    df.lazy().sink_ndjson(buf)
    encoded = df.select(pl.struct("u").struct.json_encode()).to_series()
    return df.write_json(), df.write_ndjson(), buf.getvalue(), encoded


def json_decodings(
    df: pl.DataFrame, encodings: tuple[str, str, bytes, pl.Series]
) -> list[pl.DataFrame]:
    """Read `encodings` of `df` back with its schema, each with its matching reader."""
    js, nd, sunk, encoded = encodings
    return [
        pl.read_json(io.StringIO(js), schema=df.schema),
        pl.read_ndjson(io.StringIO(nd), schema=df.schema),
        pl.scan_ndjson(io.BytesIO(sunk), schema=df.schema).collect(),
        encoded.to_frame()
        .select(pl.col("u").str.json_decode(pl.Struct(df.schema)))
        .unnest("u"),
    ]


def json_round_trips(df: pl.DataFrame) -> list[pl.DataFrame]:
    """Read the column `u` of `df` back from every JSON writer, with its schema."""
    return json_decodings(df, json_encodings(df))


@pytest.mark.parametrize("s", messy_layouts())
def test_union_json(s: pl.Series) -> None:
    df = s.to_frame()
    tags = s.union.tag().to_list()
    expected = [
        {"u": None if t is None else {t: v}}
        for t, v in zip(tags, to_pylist(s), strict=True)
    ]
    encodings = json_encodings(df)
    js, nd, sunk, encoded = encodings
    assert json.loads(js) == expected
    for lines in [nd, sunk.decode()]:
        assert [json.loads(line) for line in lines.splitlines()] == expected
    assert [json.loads(v) for v in encoded] == expected
    for out in json_decodings(df, encodings):
        assert_frame_equal(out, df)
        assert_series_equal(out["u"].union.tag(), s.union.tag())


def test_union_json_round_trips_variants_of_one_kind() -> None:
    inner = pl.Union({"x": pl.String, "y": pl.String})
    dtype = pl.Union(
        {
            "a": pl.Int64,
            "b": pl.Int64,
            "s": pl.String,
            "d": pl.Date,
            "st": pl.Struct({"x": pl.Int8}),
            "l": pl.List(inner),
        }
    )
    x = pl.col("x")
    df = pl.DataFrame({"x": [0, 1, None, 3, 4, 5]}).select(
        u=pl.when(x == 0)
        .then(pl.union_value("a", 1, dtype))
        .when(x == 1)
        .then(pl.union_value("b", 1, dtype))
        .when(x == 3)
        .then(pl.union_value("d", pl.date(2024, 1, 2), dtype))
        .when(x == 4)
        .then(pl.union_value("st", pl.struct(x=pl.lit(7, pl.Int8)), dtype))
        .when(x == 5)
        .then(
            pl.union_value(
                "l",
                pl.concat_list(
                    pl.union_value("y", pl.lit("p"), inner),
                    pl.union_value("x", pl.lit('q"'), inner),
                ),
                dtype,
            )
        )
    )
    assert df.write_ndjson().splitlines() == [
        '{"u":{"a":1}}',
        '{"u":{"b":1}}',
        '{"u":null}',
        '{"u":{"d":"2024-01-02"}}',
        '{"u":{"st":{"x":7}}}',
        '{"u":{"l":[{"y":"p"},{"x":"q\\""}]}}',
    ]
    for out in json_round_trips(df):
        assert_frame_equal(out, df)
        assert out["u"].union.tag().to_list() == ["a", "b", None, "d", "st", "l"]


def test_union_json_untagged_value_names_the_union() -> None:
    schema = {"u": INT_STR}
    msg = r"while reading column 'u' of type `union\[i: i64, s: str\]` from JSON"
    for line in ['{"u":1}', '{"u":[]}']:
        with pytest.raises(PolarsError, match=msg):
            pl.read_ndjson(io.StringIO(line), schema=schema)
    # The JSON deserializer does not say which column failed.
    with pytest.raises(PolarsError, match=r"the schema has union columns \('u'\)"):
        pl.read_json(io.StringIO('[{"u":1}]'), schema=schema)
    msg = r"while reading `union\[i: i64, s: str\]` from JSON"
    with pytest.raises(PolarsError, match=msg):
        pl.Series(["1"]).str.json_decode(INT_STR)


def test_union_json_map_variant() -> None:
    m = pl.Map(pl.String, pl.Int64)
    dtype = pl.Union({"m": m, "i": pl.Int64})
    entries = {f"k{i}": i for i in range(40)}
    df = pl.select(u=pl.union_value("m", pl.lit(pl.Series([entries], dtype=m)), dtype))
    assert (
        df.write_ndjson()
        == f'{{"u":{{"m":{json.dumps(entries, separators=(",", ":"))}}}}}\n'
    )
    for out in json_round_trips(df):
        assert_frame_equal(out, df)


def test_union_json_nan_keeps_its_variant() -> None:
    class Temperature(pl.BaseExtension):
        pass

    pl.register_extension_type("test.union.temperature", Temperature)
    try:
        ext = Temperature("test.union.temperature", pl.Float64)
        dtype = pl.Union({"f": pl.Float64, "t": ext})
        x = pl.col("x")
        df = pl.DataFrame({"x": [float("nan"), None, float("inf")]}).select(
            u=pl.when(x.is_nan())
            .then(pl.union_value("f", x, dtype))
            .otherwise(pl.union_value("t", x.cast(ext), dtype))
        )
        # JSON has no NaN or infinity, so they are written as `null` in their variant.
        assert df.write_ndjson().splitlines() == [
            '{"u":{"f":null}}',
            '{"u":null}',
            '{"u":{"t":null}}',
        ]
    finally:
        pl.unregister_extension_type("test.union.temperature")


def test_union_json_context_only_for_union_columns() -> None:
    schema: dict[str, pl.DataType] = {"n": pl.Int64(), "u": INT_STR}
    with pytest.raises(ComputeError) as exc:
        pl.read_ndjson(io.StringIO('{"n":"x","u":{"i":1}}\n'), schema=schema)
    assert "union" not in str(exc.value)


def test_union_json_more_than_one_variant() -> None:
    schema = {"u": INT_STR}
    lines = '{"u":{"i":1,"s":"a"}}\n{"u":{"i":2}}\n'
    with pytest.raises(ComputeError, match="must have one variant as its only key"):
        pl.read_ndjson(io.StringIO(lines), schema=schema)
    out = pl.read_ndjson(io.StringIO(lines), schema=schema, ignore_errors=True)
    assert_values(out["u"], [None, 2])


def parquet_round_trip(df: pl.DataFrame) -> pl.DataFrame:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return pl.read_parquet(buf.getvalue())


@pytest.mark.parametrize("s", messy_layouts())
def test_union_parquet(s: pl.Series) -> None:
    df = s.to_frame()
    out = parquet_round_trip(df)
    assert out.schema == df.schema
    assert_values(out.to_series(), to_pylist(s))
    assert_series_equal(out.to_series().union.tag(), s.union.tag())


def test_union_parquet_nested() -> None:
    dtype = pl.Union({"c": pl.Categorical, "l": pl.List(pl.Int32), "s": pl.String})
    df = pl.DataFrame({"y": ["a", None, "b"]}).with_columns(
        u=pl.when(pl.col("y") == "a")
        .then(pl.union_value("c", pl.col("y").cast(pl.Categorical), dtype))
        .when(pl.col("y").is_not_null())
        .then(pl.union_value("s", pl.col("y"), dtype))
        .otherwise(None)
    )
    df = df.with_columns(l=pl.concat_list("u"), st=pl.struct("u", "y"))
    out = parquet_round_trip(df)
    assert out.schema == df.schema
    assert out.equals(df)


def test_union_parquet_union_in_union() -> None:
    inner = pa.UnionArray.from_dense(
        pa.array([0, 0, 1], pa.int8()),
        pa.array([0, 1, 0], pa.int32()),
        [pa.array([1, None], pa.int64()), pa.array(["b"])],
        ["x", "y"],
    )
    outer = pa.UnionArray.from_dense(
        pa.array([0, 0, 0, 1, 1], pa.int8()),
        pa.array([0, 1, 2, 0, 1], pa.int32()),
        [inner, pa.array(["z", None])],
        ["n", "s"],
    )
    df = pl.DataFrame({"u": pl.from_arrow(outer)})
    out = parquet_round_trip(df)
    assert out.schema == df.schema
    assert out.equals(df)
    assert out["u"].union.tag().to_list() == ["n", None, "n", "s", None]
    inner_tags = out["u"].union.field("n").union.tag().to_list()
    assert inner_tags == ["x", None, "y", None, None]

    # Other readers see a null struct for the variants a row doesn't hold.
    buf = io.BytesIO()
    df.write_parquet(buf)
    assert pq.read_table(buf)["u"].to_pylist() == [
        {"n": {"x": 1, "y": None}, "s": None},
        None,
        {"n": {"x": None, "y": "b"}, "s": None},
        {"n": None, "s": "z"},
        None,
    ]


def test_union_parquet_scan() -> None:
    dtype = INT_STR
    df = pl.DataFrame({"k": list(range(10))}).with_columns(
        u=pl.when(pl.col("k") % 2 == 0)
        .then(pl.union_value("i", pl.col("k"), dtype))
        .otherwise(pl.union_value("s", pl.col("k").cast(pl.String), dtype))
    )
    buf = io.BytesIO()
    df.write_parquet(buf, row_group_size=3)
    data = buf.getvalue()
    lf = pl.scan_parquet(io.BytesIO(data))
    for q, expected in [
        (lf.filter(pl.col("k") > 6), [7, 8, 9]),
        (lf.filter(pl.col("u").union.tag() == "i"), [0, 2, 4, 6, 8]),
        (lf.slice(4, 3), [4, 5, 6]),
    ]:
        out = q.collect()
        assert_values(out["k"], expected)
        assert_series_equal(out["u"], df["u"].gather(expected))
    # Readers that don't know the union see a struct of the variants.
    table = pq.read_table(io.BytesIO(data))
    assert table["u"].to_pylist()[:2] == [{"i": 0, "s": None}, {"i": None, "s": "1"}]


def test_union_parquet_scan_widens_to_schema() -> None:
    buf = io.BytesIO()
    pl.select(u=pl.union_value("i", pl.Series([1, None]))).write_parquet(buf)
    wider = pl.Union({"s": pl.String, "i": pl.Int64})
    lf = pl.scan_parquet(io.BytesIO(buf.getvalue()), schema={"u": wider})
    out = lf.collect().to_series()
    assert out.dtype == wider
    assert_values(out, [1, None])
    narrower = pl.Union({"i": pl.Int8})
    lf = pl.scan_parquet(io.BytesIO(buf.getvalue()), schema={"u": narrower})
    with pytest.raises(SchemaError, match="do not widen"):
        lf.collect()


def test_union_parquet_map_duplicate_keys() -> None:
    m = pa.array(
        [[("a", 1), ("b", 2), ("a", 3)], None], type=pa.map_(pa.string(), pa.int64())
    )
    df = pl.DataFrame({"m": m}).select(u=pl.union_value("m", pl.col("m")))
    out = parquet_round_trip(df)["u"].union.field("m")
    assert out.map.keys().to_list() == [["a", "b"], None]
    assert out.map.get("a").to_list() == [3, None]


def test_union_parquet_in_map() -> None:
    df = pl.DataFrame(
        {
            "v": pl.Series(
                [{"a": 1, "b": "x", "c": None}, None, {}],
                dtype=pl.Map(pl.String, INT_STR),
            ),
            "k": pl.Series(
                [{1: "x", "a": "y"}, None, {}], dtype=pl.Map(INT_STR, pl.String)
            ),
        }
    )
    out = parquet_round_trip(df)
    assert out.schema == df.schema
    assert out.equals(df)

    # Other readers see a struct of the variants in the map's entries.
    buf = io.BytesIO()
    df.write_parquet(buf)
    table = pq.read_table(buf)
    assert table["v"].to_pylist()[0] == [
        ("a", {"i": 1, "s": None}),
        ("b", {"i": None, "s": "x"}),
        ("c", None),
    ]
    assert table["k"].to_pylist()[0] == [
        ({"i": 1, "s": None}, "x"),
        ({"i": None, "s": "a"}, "y"),
    ]


@pytest.mark.parametrize(
    ("expr", "op"),
    [
        (pl.col("u").sum(), "sum"),
        (pl.col("u").quantile(0.5), "quantile"),
    ],
)
def test_union_numeric_aggregations_raise(expr: pl.Expr, op: str) -> None:
    lf = match_frame().lazy()
    for q in [lf.select(expr), lf.group_by("k").agg(expr)]:
        with pytest.raises(
            InvalidOperationError, match=f"`{op}` operation not supported"
        ):
            q.collect_schema()


@pytest.mark.parametrize("op", ["__lt__", "__le__", "__gt__", "__ge__"])
def test_union_ordering_comparisons_raise_at_planning(op: str) -> None:
    u = pl.col("u")
    for expr in [getattr(u, op)(u), getattr(u.implode(), op)(u.implode())]:
        with pytest.raises(InvalidOperationError, match="unions have no order"):
            match_frame().lazy().select(expr).collect_schema()


@pytest.mark.parametrize("op", ["min", "max", "arg_min", "arg_max"])
def test_union_ordering_aggregations(op: str) -> None:
    pick = min if op.endswith("min") else max

    def extreme(values: list[Any]) -> Any:
        valid = [v for v in values if v is not None]
        return pick(valid, key=union_key) if valid else None

    def check(out: Any, values: list[Any]) -> None:
        if op.startswith("arg"):
            # Which of several equal values is picked is unspecified.
            out = None if out is None else values[out]
        assert out == extreme(values)

    s = messy()
    layouts = [*messy_layouts(), s.clear(), pl.Series("u", [None, None], s.dtype)]
    expr = getattr(pl.col("u"), op)()
    for s in layouts:
        values = s.to_list()
        groups = [values[g::2] for g in (0, 1)]
        df = pl.DataFrame({"u": s, "g": [i % 2 for i in range(len(s))]})

        check(getattr(s, op)(), values)
        (out,) = to_pylist(df.lazy().select(expr).collect().to_series())
        check(out, values)

        out_df = df.lazy().group_by("g").agg(expr).sort("g").collect()
        for g, out in zip(out_df["g"], to_pylist(out_df["u"]), strict=True):
            check(out, groups[g])

        out_s = df.lazy().select(expr.over("g")).collect().to_series()
        for i, out in enumerate(to_pylist(out_s)):
            check(out, groups[i % 2])


UNION_PARAMETRIC_DTYPES = [
    pl.Union,
    pl.Int32,
    pl.Float64,
    pl.String,
    pl.Boolean,
    pl.Date,
    pl.Datetime,
    pl.Decimal,
    pl.Binary,
    pl.List,
    pl.Struct,
]


def test_union_parametric_rejects_variants_of_one_kind() -> None:
    from hypothesis.errors import InvalidArgument

    from polars.testing.parametric.strategies.data import data

    for dtype in [
        pl.Union({"a": pl.Int64, "b": pl.Int8}),
        pl.Union({"a": pl.List(pl.Int64), "b": pl.Array(pl.Int8, 2)}),
        pl.Union({"a": INT_STR, "b": pl.Int8}),
    ]:
        with pytest.raises(InvalidArgument, match="distinct kinds"):
            data(dtype)


@given(st.data())
def test_union_parametric_disjoint_nested_variants(data: st.DataObject) -> None:
    from polars.testing.parametric.strategies.data import data as values

    dtype = pl.Union({"a": pl.Union({"i": pl.Int64}), "b": pl.Union({"s": pl.String})})
    value = data.draw(values(dtype))
    assert pl.Series([value], dtype=dtype).to_list() == [value]


@given(st.data())
def test_union_parametric_round_trip(data: st.DataObject) -> None:
    dtype = data.draw(
        dtypes(allowed_dtypes=UNION_PARAMETRIC_DTYPES, nesting_level=2).filter(
            lambda dt: isinstance(dt, pl.Union)
        )
    )
    s = data.draw(series(name="u", dtype=dtype))

    assert_series_equal(pl.Series("u", s.to_list(), dtype=dtype), s)
    assert_series_equal(pickle.loads(pickle.dumps(s)), s)
    df = s.to_frame()
    buf = io.BytesIO()
    df.write_ipc(buf)
    assert_series_equal(pl.read_ipc(buf.getvalue())["u"], s)
    assert_series_equal(parquet_round_trip(df)["u"], s)

    out = s.sort()
    assert_series_equal(out.sort(), out)
    assert s.unique().len() == s.n_unique()
    assert (s == s).fill_null(True).all()


@pytest.mark.parametrize("values", [[], [None]])
def test_union_concat_arr_empty_or_null(values: list[None]) -> None:
    df = pl.DataFrame({"a": values}, schema={"a": pl.Array(INT_STR, 1)})
    out = df.select(pl.concat_arr("a", "a")).to_series()
    assert_values(out, values, pl.Array(INT_STR, 2))


def test_union_concat_list_and_arr() -> None:
    a = pl.Series("a", [1, "x", None], dtype=INT_STR)
    b = pl.Series("b", ["y", 2, 3], dtype=INT_STR)
    df = pl.DataFrame({"a": a, "b": b})
    expected: list[list[Any]] = [[1, "y"], ["x", 2], [None, 3]]
    out = (
        df.lazy()
        .select(
            l=pl.concat_list("a", "b"),
            arr=pl.concat_arr("a", "b"),
            lit=pl.concat_list("a", pl.lit("z", dtype=INT_STR)),
        )
        .collect()
    )
    assert_values(out["l"], expected)
    assert_values(out["arr"], expected)
    assert_values(out["lit"], [[1, "z"], ["x", "z"], [None, "z"]])
    assert_series_equal(
        out["l"].list.explode(),
        pl.concat([a, b]).gather([0, 3, 1, 4, 2, 5]),
        check_names=False,
    )

    out = (
        out.lazy()
        .select(
            to_array=pl.col("l").list.to_array(2),
            reversed=pl.col("arr").arr.reverse(),
        )
        .collect()
    )
    assert out["to_array"].dtype == pl.Array(INT_STR, 2)
    assert_values(out["to_array"], expected)
    assert_values(out["reversed"], [r[::-1] for r in expected])


def test_union_ipc_duplicate_type_ids() -> None:
    fields = [pa.field("a", pa.int64()), pa.field("b", pa.string())]
    dtype = pa.dense_union(fields, type_codes=[7, 7])
    buf = io.BytesIO()
    with pa.ipc.new_file(buf, pa.schema([("u", dtype)])):
        pass
    buf.seek(0)
    with pytest.raises(ComputeError, match="duplicate union type id"):
        pl.read_ipc_schema(buf)


@pytest.mark.parametrize("types", [[5, 6, 7], [5, -1, 7], [5, 8, 7]])
def test_union_from_arrow_unknown_type_code(types: list[int]) -> None:
    children = [pa.array([1, 2, 3], pa.int64()), pa.array(["a", "b", "c"])]
    arr = dense(types, [0, 1, 0], children, ["i", "s"], [5, 7])
    with pytest.raises(ComputeError, match="every type must be"):
        pl.from_arrow(arr)
    arr = pa.UnionArray.from_sparse(
        pa.array(types, pa.int8()), children, ["i", "s"], [5, 7]
    )
    with pytest.raises(ComputeError, match="every type must be"):
        pl.from_arrow(arr)


def test_union_json_null_nested_union_is_a_null_row() -> None:
    inner = pl.Union({"a": pl.Int64, "b": pl.String})
    outer = pl.Union({"n": inner, "s": pl.String})
    x = pl.col("x")
    df = pl.DataFrame({"x": [1, None]}).select(
        u=pl.union_value("n", pl.union_value("a", x, inner), outer)
    )
    assert df.write_ndjson().splitlines() == ['{"u":{"n":{"a":1}}}', '{"u":null}']
    for out in json_round_trips(df):
        assert_frame_equal(out, df)


@pytest.mark.parametrize("run", [1, 50])
def test_union_zip_mask_runs(run: int) -> None:
    # Short runs take the gather kernel, long runs the one that copies run by run.
    n = 200
    mask = pl.Series([(i // run) % 2 == 0 for i in range(n)])
    a = pl.Series([i if i % 3 else str(i) for i in range(n)], dtype=INT_STR)
    b = pl.Series([None if i % 7 == 0 else -i for i in range(n)], dtype=INT_STR)
    av, bv, mv = a.to_list(), b.to_list(), mask.to_list()
    assert_values(
        a.zip_with(mask, b), [x if m else y for m, x, y in zip(mv, av, bv, strict=True)]
    )
    out = pl.DataFrame({"a": a, "m": mask}).select(
        pl.when("m").then("a").otherwise(pl.lit("z", dtype=INT_STR))
    )
    assert_values(
        out.to_series(), [x if m else "z" for m, x in zip(mv, av, strict=True)]
    )


def test_union_append_resets_nesting_flags() -> None:
    v = pl.Series("x", [[777], [2], [3], [999]]).slice(1, 2)
    u = v.to_frame().select(pl.union_value("l", pl.col("x"))).to_series()
    s = pl.Series([], dtype=u.dtype)
    s.cast(s.dtype)  # Marks the empty column as already normalized.
    s.append(u)
    assert_values(s.sort(), [[2], [3]])
    assert s.min() == [2]

    st = pl.select(pl.union_value("s", pl.struct(a=pl.lit(None, pl.Int64)))).to_series()
    t = pl.Series([], dtype=st.dtype)
    t.cast(t.dtype)
    t.append(st)
    t.append(st)
    assert t.n_unique() == 1


def test_union_json_skips_unreferenced_values() -> None:
    # Slot 2 holds a date out of range of the formatter; no row references it.
    dates = pa.array([0, 2**31 - 1, 1], pa.date32())
    arr = dense([0, 0], [0, 2], [dates], ["d"])
    df = pl.DataFrame({"u": pl.Series(arr)})
    expected = ['{"u":{"d":"1970-01-01"}}', '{"u":{"d":"1970-01-02"}}']
    assert df.write_ndjson().splitlines() == expected
    assert df.select(pl.struct("u").struct.json_encode()).to_series().to_list() == [
        '{"u":{"d":"1970-01-01"}}',
        '{"u":{"d":"1970-01-02"}}',
    ]

    # A gap of nulls is written in one pass with its neighbours; the invalid date isn't.
    dates = pa.array([0, None, 1, 2**31 - 1, 3], pa.date32())
    df = pl.DataFrame({"u": pl.Series(dense([0, 0, 0], [0, 2, 4], [dates], ["d"]))})
    days = ["01", "02", "04"]
    assert df.write_ndjson().splitlines() == [
        f'{{"u":{{"d":"1970-01-{d}"}}}}' for d in days
    ]


@pytest.mark.parametrize("container", ["struct", "list", "array"])
def test_union_json_skips_values_under_null_containers(container: str) -> None:
    # Slot 1 is a null container hiding a date out of range of the formatter.
    dates = pa.array([0, 2**31 - 1, 1], pa.date32())
    mask = pa.array([False, True, False])
    child: pa.Array
    if container == "struct":
        child = pa.StructArray.from_arrays([dates], ["d"], mask=mask)
        ok = ['{"d":"1970-01-01"}', '{"d":"1970-01-02"}']
    elif container == "list":
        offsets = pa.array([0, 1, 2, 3], pa.int64())
        child = pa.LargeListArray.from_arrays(offsets, dates, mask=mask)
        ok = ['["1970-01-01"]', '["1970-01-02"]']
    else:
        child = pa.FixedSizeListArray.from_arrays(dates, 1, mask=mask)
        ok = ['["1970-01-01"]', '["1970-01-02"]']
    cases: list[tuple[list[int], list[str | None]]] = [
        ([0, 2], list(ok)),
        ([0, 1, 2], [ok[0], None, ok[1]]),
    ]
    for offsets, values in cases:
        arr = dense([0] * len(offsets), offsets, [child], ["v"])
        df = pl.DataFrame({"u": pl.Series(arr)})
        expected = [
            '{"u":null}' if v is None else f'{{"u":{{"v":{v}}}}}' for v in values
        ]
        assert df.write_ndjson().splitlines() == expected
        encoded = df.select(pl.struct("u").struct.json_encode()).to_series()
        assert encoded.to_list() == expected
