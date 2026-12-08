from __future__ import annotations

import random
import struct
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import polars as pl
from polars.exceptions import InvalidOperationError
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import PolarsDataType, SizeUnit, TransferEncoding


def test_binary_conversions() -> None:
    df = pl.DataFrame({"blob": [b"abc", None, b"cde"]}).with_columns(
        pl.col("blob").cast(pl.String).alias("decoded_blob")
    )

    assert df.to_dict(as_series=False) == {
        "blob": [b"abc", None, b"cde"],
        "decoded_blob": ["abc", None, "cde"],
    }
    assert df[0, 0] == b"abc"
    assert df[1, 0] is None
    assert df.dtypes == [pl.Binary, pl.String]


def test_contains() -> None:
    df = pl.DataFrame(
        data=[
            (1, b"some * * text"),
            (2, b"(with) special\n * chars"),
            (3, b"**etc...?$"),
            (4, None),
        ],
        schema=["idx", "bin"],
        orient="row",
    )
    for pattern, expected in (
        (b"e * ", [True, False, False, None]),
        (b"text", [True, False, False, None]),
        (b"special", [False, True, False, None]),
        (b"", [True, True, True, None]),
        (b"qwe", [False, False, False, None]),
    ):
        # series
        assert expected == df["bin"].bin.contains(pattern).to_list()
        # frame select
        assert (
            expected == df.select(pl.col("bin").bin.contains(pattern))["bin"].to_list()
        )
        # frame filter
        assert sum(e for e in expected if e is True) == len(
            df.filter(pl.col("bin").bin.contains(pattern))
        )


def test_contains_with_expr() -> None:
    df = pl.DataFrame(
        {
            "bin": [b"some * * text", b"(with) special\n * chars", b"**etc...?$", None],
            "lit1": [b"e * ", b"", b"qwe", b"None"],
            "lit2": [None, b"special\n", b"?!", None],
        }
    )

    assert df.select(
        pl.col("bin").bin.contains(pl.col("lit1")).alias("contains_1"),
        pl.col("bin").bin.contains(pl.col("lit2")).alias("contains_2"),
        pl.col("bin").bin.contains(pl.lit(None)).alias("contains_3"),
    ).to_dict(as_series=False) == {
        "contains_1": [True, True, False, None],
        "contains_2": [None, True, False, None],
        "contains_3": [None, None, None, None],
    }


def test_find() -> None:
    df = pl.DataFrame(
        {
            "b": [b"\x00\xff\x00", b"abc", b"", b"h\xc3\xa9llo", None],
            "p": [b"\xff", b"c", None, b"l", b"a"],
        }
    )
    b = pl.col("b")
    out = df.select(
        zero=b.bin.find(b"\x00"),
        empty=b.bin.find(b""),
        str_lit=b.bin.find("bc"),
        utf8=b.bin.find("l"),
        null=b.bin.find(pl.lit(None)),
        col=b.bin.find(pl.col("p")),
        broadcast=pl.lit(b"hello world").bin.find(pl.col("p")),
    )
    expected = pl.DataFrame(
        {
            "zero": [0, None, None, None, None],
            "empty": [0, 0, 0, 0, None],
            "str_lit": [None, 1, None, None, None],
            "utf8": [None, None, None, 3, None],
            "null": [None] * 5,
            "col": [1, 2, None, 3, None],
            "broadcast": [None, None, None, 2, None],
        },
        schema=dict.fromkeys(out.columns, pl.UInt32),
    )
    assert_frame_equal(out, expected)


def test_find_many() -> None:
    def find_many(
        values: list[bytes | None], patterns: Any, **kwargs: Any
    ) -> pl.Series:
        return pl.Series("b", values).bin.find_many(patterns, **kwargs)

    def expected(values: list[list[int] | None]) -> pl.Series:
        return pl.Series("b", values, dtype=pl.List(pl.UInt32))

    assert_series_equal(
        find_many([b"h\xc3\xa9llo", None], [b"l"]), expected([[3, 4], None])
    )
    assert_series_equal(find_many([b"h\xc3\xa9llo"], ["l"]), expected([[3, 4]]))
    assert_series_equal(find_many([b"\xc3\xa9"], [b""]), expected([[0, 1, 2]]))
    patterns = [b"winter", b"disco", b"onte", b"discontent"]
    assert_series_equal(find_many([b"discontent"], patterns), expected([[0]]))
    assert_series_equal(
        find_many([b"discontent"], patterns, overlapping=True), expected([[0, 4, 0]])
    )
    assert_series_equal(
        find_many([b"HeLLo"], [b"l"], ascii_case_insensitive=True),
        expected([[2, 3]]),
    )
    with pytest.raises(
        ValueError, match="can not match overlapping patterns when leftmost == True"
    ):
        find_many([b"discontent"], patterns, overlapping=True, leftmost=True)

    df = pl.DataFrame(
        {
            "b": [b"h\xc3\xa9llo", b"abcabc", None],
            "p": [[b"\xc3\xa9"], [b"b", b"c"], [b"a"]],
        }
    )
    out = df.select(
        per_row=pl.col("b").bin.find_many(pl.col("p")),
        null=pl.col("b").bin.find_many(pl.lit(None, dtype=pl.List(pl.Binary))),
    )
    expected_df = pl.DataFrame(
        {"per_row": [[1], [1, 2, 4, 5], None], "null": [None, None, None]},
        schema={"per_row": pl.List(pl.UInt32), "null": pl.List(pl.UInt32)},
    )
    assert_frame_equal(out, expected_df)


def test_starts_ends_with() -> None:
    assert pl.DataFrame(
        {
            "a": [b"hamburger", b"nuts", b"lollypop", None],
            "end": [b"ger", b"tg", None, b"anything"],
            "start": [b"ha", b"nga", None, b"anything"],
        }
    ).select(
        pl.col("a").bin.ends_with(b"pop").alias("end_lit"),
        pl.col("a").bin.ends_with(pl.lit(None)).alias("end_none"),
        pl.col("a").bin.ends_with(pl.col("end")).alias("end_expr"),
        pl.col("a").bin.starts_with(b"ham").alias("start_lit"),
        pl.col("a").bin.ends_with(pl.lit(None)).alias("start_none"),
        pl.col("a").bin.starts_with(pl.col("start")).alias("start_expr"),
    ).to_dict(as_series=False) == {
        "end_lit": [False, False, True, None],
        "end_none": [None, None, None, None],
        "end_expr": [True, False, None, None],
        "start_lit": [True, False, False, None],
        "start_none": [None, None, None, None],
        "start_expr": [True, False, None, None],
    }


def test_base64_encode() -> None:
    df = pl.DataFrame({"data": [b"asd", b"qwe"]})

    assert df["data"].bin.encode("base64").to_list() == ["YXNk", "cXdl"]


def test_base64_decode() -> None:
    df = pl.DataFrame({"data": [b"YXNk", b"cXdl"]})

    assert df["data"].bin.decode("base64").to_list() == [b"asd", b"qwe"]


def test_hex_encode() -> None:
    df = pl.DataFrame({"data": [b"asd", b"qwe"]})

    assert df["data"].bin.encode("hex").to_list() == ["617364", "717765"]


def test_hex_decode() -> None:
    df = pl.DataFrame({"data": [b"617364", b"717765"]})

    assert df["data"].bin.decode("hex").to_list() == [b"asd", b"qwe"]


@pytest.mark.parametrize(
    "encoding",
    ["hex", "base64"],
)
def test_compare_encode_between_lazy_and_eager_6814(encoding: TransferEncoding) -> None:
    df = pl.DataFrame({"x": [b"aa", b"bb", b"cc"]})
    expr = pl.col("x").bin.encode(encoding)

    result_eager = df.select(expr)
    dtype = result_eager["x"].dtype

    result_lazy = df.lazy().select(expr).select(pl.col(dtype)).collect()
    assert_frame_equal(result_eager, result_lazy)


@pytest.mark.parametrize(
    "encoding",
    ["hex", "base64"],
)
def test_compare_decode_between_lazy_and_eager_6814(encoding: TransferEncoding) -> None:
    df = pl.DataFrame({"x": [b"d3d3", b"abcd", b"1234"]})
    expr = pl.col("x").bin.decode(encoding)

    result_eager = df.select(expr)
    dtype = result_eager["x"].dtype

    result_lazy = df.lazy().select(expr).select(pl.col(dtype)).collect()
    assert_frame_equal(result_eager, result_lazy)


@pytest.mark.parametrize(
    ("sz", "unit", "expected"),
    [(128, "b", 128), (512, "kb", 0.5), (131072, "mb", 0.125)],
)
def test_binary_size(sz: int, unit: SizeUnit, expected: int | float) -> None:
    df = pl.DataFrame({"data": [b"\x00" * sz]}, schema={"data": pl.Binary})
    for sz in (
        df.select(sz=pl.col("data").bin.size(unit)).item(),  # expr
        df["data"].bin.size(unit).item(),  # series
    ):
        assert sz == expected


@pytest.mark.parametrize(
    ("dtype", "type_size", "struct_type"),
    [
        (pl.Int8, 1, "b"),
        (pl.UInt8, 1, "B"),
        (pl.Int16, 2, "h"),
        (pl.UInt16, 2, "H"),
        (pl.Int32, 4, "i"),
        (pl.UInt32, 4, "I"),
        (pl.Int64, 8, "q"),
        (pl.UInt64, 8, "Q"),
        (pl.Float32, 4, "f"),
        (pl.Float64, 8, "d"),
    ],
)
def test_reinterpret(
    dtype: pl.DataType,
    type_size: int,
    struct_type: str,
) -> None:
    # Make test reproducible
    random.seed(42)

    byte_arr = [random.randbytes(type_size) for _ in range(3)]
    df = pl.DataFrame({"x": byte_arr})

    for endianness in ["little", "big"]:
        # So that mypy doesn't complain
        struct_endianness = "<" if endianness == "little" else ">"
        expected = [
            struct.unpack_from(f"{struct_endianness}{struct_type}", elem_bytes)[0]
            for elem_bytes in byte_arr
        ]
        expected_df = pl.DataFrame({"x": expected}, schema={"x": dtype})

        result = df.select(
            pl.col("x").bin.reinterpret(dtype=dtype, endianness=endianness)  # type: ignore[arg-type]
        )

        assert_frame_equal(result, expected_df)


@pytest.mark.parametrize(
    ("dtype", "inner_type_size", "struct_type"),
    [
        (pl.Array(pl.Int8, 3), 1, "b"),
        (pl.Array(pl.UInt8, 3), 1, "B"),
        (pl.Array(pl.Int16, 3), 2, "h"),
        (pl.Array(pl.UInt16, 3), 2, "H"),
        (pl.Array(pl.Int32, 3), 4, "i"),
        (pl.Array(pl.UInt32, 3), 4, "I"),
        (pl.Array(pl.Int64, 3), 8, "q"),
        (pl.Array(pl.UInt64, 3), 8, "Q"),
        (pl.Array(pl.Float32, 3), 4, "f"),
        (pl.Array(pl.Float64, 3), 8, "d"),
    ],
)
def test_reinterpret_to_array_numeric_types(
    dtype: pl.Array,
    inner_type_size: int,
    struct_type: str,
) -> None:
    # Make test reproducible
    random.seed(42)

    type_size = inner_type_size
    shape = dtype.shape
    if isinstance(shape, int):
        shape = (shape,)
    for dim_size in dtype.shape:
        type_size *= dim_size

    byte_arr = [random.randbytes(type_size) for _ in range(3)]
    df = pl.DataFrame({"x": byte_arr}, orient="row")

    for endianness in ["little", "big"]:
        result = df.select(
            pl.col("x").bin.reinterpret(dtype=dtype, endianness=endianness)  # type: ignore[arg-type]
        )

        # So that mypy doesn't complain
        struct_endianness = "<" if endianness == "little" else ">"
        expected = []
        for elem_bytes in byte_arr:
            vals = [
                struct.unpack_from(
                    f"{struct_endianness}{struct_type}",
                    elem_bytes[idx : idx + inner_type_size],
                )[0]
                for idx in range(0, type_size, inner_type_size)
            ]
            if len(shape) > 1:
                vals = np.reshape(vals, shape).tolist()
            expected.append(vals)
        expected_df = pl.DataFrame({"x": expected}, schema={"x": dtype})

        assert_frame_equal(result, expected_df)


@pytest.mark.parametrize(
    ("dtype", "binary_value", "expected_values"),
    [
        (pl.Date(), b"\x06\x00\x00\x00", [date(1970, 1, 7)]),
        (
            pl.Datetime(),
            b"\x40\xb6\xfd\xe3\x7c\x00\x00\x00",
            [datetime(1970, 1, 7, 5, 0, 1)],
        ),
        (
            pl.Duration(),
            b"\x03\x00\x00\x00\x00\x00\x00\x00",
            [timedelta(microseconds=3)],
        ),
        (
            pl.Time(),
            b"\x58\x1b\x00\x00\x00\x00\x00\x00",
            [time(microsecond=7)],
        ),
        (
            pl.Int128(),
            b"\x06\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
            [6],
        ),
        (
            pl.UInt128(),
            b"\x06\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
            [6],
        ),
    ],
)
def test_reinterpret_to_additional_types(
    dtype: PolarsDataType, binary_value: bytes, expected_values: list[object]
) -> None:
    series = pl.Series([binary_value])

    # Direct conversion:
    result = series.bin.reinterpret(dtype=dtype, endianness="little")
    assert_series_equal(result, pl.Series(expected_values, dtype=dtype))

    # Array conversion:
    dtype = pl.Array(dtype, 1)
    result = series.bin.reinterpret(dtype=dtype, endianness="little")
    assert_series_equal(result, pl.Series([expected_values], dtype=dtype))


def test_reinterpret_to_array_resulting_in_nulls() -> None:
    series = pl.Series([None, b"short", b"justrite", None, b"waytoolong"])
    as_bin = series.bin.reinterpret(dtype=pl.Array(pl.UInt32(), 2), endianness="little")
    assert as_bin.to_list() == [None, None, [0x7473756A, 0x65746972], None, None]
    as_bin = series.bin.reinterpret(dtype=pl.Array(pl.UInt32(), 2), endianness="big")
    assert as_bin.to_list() == [None, None, [0x6A757374, 0x72697465], None, None]


def test_reinterpret_to_n_dimensional_array() -> None:
    series = pl.Series([b"abcd"])
    for endianness in ["big", "little"]:
        with pytest.raises(
            InvalidOperationError,
            match="reinterpret to a linear Array, and then use reshape",
        ):
            series.bin.reinterpret(
                dtype=pl.Array(pl.UInt32(), (2, 2)),
                endianness=endianness,  # type: ignore[arg-type]
            )


def test_reinterpret_to_zero_length_array() -> None:
    arr_dtype = pl.Array(pl.UInt8, 0)
    result = pl.Series([b"", b""]).bin.reinterpret(dtype=arr_dtype)
    assert_series_equal(result, pl.Series([[], []], dtype=arr_dtype))


@given(
    value1=st.integers(0, 2**63),
    value2=st.binary(min_size=0, max_size=7),
    value3=st.integers(0, 2**63),
)
def test_reinterpret_to_array_different_alignment(
    value1: int, value2: bytes, value3: int
) -> None:
    series = pl.Series([struct.pack("<Q", value1), value2, struct.pack("<Q", value3)])
    arr_dtype = pl.Array(pl.UInt64, 1)
    as_uint64 = series.bin.reinterpret(dtype=arr_dtype, endianness="little")
    assert_series_equal(
        pl.Series([[value1], None, [value3]], dtype=arr_dtype), as_uint64
    )


@pytest.mark.parametrize(
    "bad_dtype",
    [
        pl.Array(pl.Array(pl.UInt8, 1), 1),
        pl.String(),
        pl.Array(pl.List(pl.UInt8()), 1),
        pl.Array(pl.Null(), 1),
        pl.Array(pl.Boolean(), 1),
    ],
)
def test_reinterpret_unsupported(bad_dtype: pl.DataType) -> None:
    series = pl.Series([b"12345678"])
    lazy_df = pl.DataFrame({"s": series}).lazy()
    expected = "cannot reinterpret binary to dtype.*Only numeric or temporal dtype.*"
    for endianness in ["little", "big"]:
        with pytest.raises(InvalidOperationError, match=expected):
            series.bin.reinterpret(dtype=bad_dtype, endianness=endianness)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError, match=expected):
            lazy_df.select(
                pl.col("s").bin.reinterpret(dtype=bad_dtype, endianness=endianness)  # type: ignore[arg-type]
            ).collect_schema()


@pytest.mark.parametrize(
    ("dtype", "type_size"),
    [
        (pl.Int128, 16),
    ],
)
def test_reinterpret_int(
    dtype: pl.DataType,
    type_size: int,
) -> None:
    # Function used for testing integers that `struct` or `numpy`
    # doesn't support parsing from bytes.
    # Rather than creating bytes directly, create integer and view it as bytes
    is_signed = dtype.is_signed_integer()

    if is_signed:
        min_val = -(2 ** (type_size - 1))
        max_val = 2 ** (type_size - 1) - 1
    else:
        min_val = 0
        max_val = 2**type_size - 1

    # Make test reproducible
    random.seed(42)

    expected = [random.randint(min_val, max_val) for _ in range(3)]
    expected_df = pl.DataFrame({"x": expected}, schema={"x": dtype})

    for endianness in ["little", "big"]:
        byte_arr = [
            val.to_bytes(type_size, byteorder=endianness, signed=is_signed)  # type: ignore[arg-type]
            for val in expected
        ]
        df = pl.DataFrame({"x": byte_arr})

        result = df.select(
            pl.col("x").bin.reinterpret(dtype=dtype, endianness=endianness)  # type: ignore[arg-type]
        )

        assert_frame_equal(result, expected_df)


def test_reinterpret_invalid() -> None:
    # Fails because buffer has more than 4 bytes
    df = pl.DataFrame({"x": [b"d3d3a"]})
    print(struct.unpack_from("<i", b"d3d3a"))
    assert_frame_equal(
        df.select(pl.col("x").bin.reinterpret(dtype=pl.Int32)),
        pl.DataFrame({"x": [None]}, schema={"x": pl.Int32}),
    )

    # Fails because buffer has less than 4 bytes
    df = pl.DataFrame({"x": [b"d3"]})
    print(df.select(pl.col("x").bin.reinterpret(dtype=pl.Int32)))
    assert_frame_equal(
        df.select(pl.col("x").bin.reinterpret(dtype=pl.Int32)),
        pl.DataFrame({"x": [None]}, schema={"x": pl.Int32}),
    )

    # Fails because dtype is invalid
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(pl.col("x").bin.reinterpret(dtype=pl.String))


@pytest.mark.parametrize("func", ["contains", "starts_with", "ends_with", "find"])
def test_bin_contains_unequal_lengths_22018(func: str) -> None:
    s = pl.Series("a", [b"a", b"xyz"], pl.Binary).bin
    f = getattr(s, func)
    with pytest.raises(pl.exceptions.ShapeError):
        f(pl.Series([b"x", b"y", b"z"]))


def test_binary_compounded_literal_aggstate_24460() -> None:
    df = pl.DataFrame({"g": [10], "n": [1]})
    out = df.group_by("g").agg(
        (pl.lit(1, pl.Int64) + pl.lit(2)).pow(pl.lit(3)).alias("z")
    )
    expected = pl.DataFrame({"g": [10], "z": [27]})
    assert_frame_equal(out, expected)


# parametric tuples: (expr, is_scalar, values with broadcast)
agg_expressions = [
    (pl.lit(7, pl.Int64), True, [7, 7, 7]),  # LiteralScalar
    (pl.col("n"), False, [2, 1, 3]),  # NotAggregated
    (pl.int_range(pl.len()), False, [0, 1, 0]),  # AggregatedList
    (pl.col("n").first(), True, [2, 2, 3]),  # AggregatedScalar
]


@pytest.mark.parametrize("lhs", agg_expressions)
@pytest.mark.parametrize("rhs", agg_expressions)
@pytest.mark.parametrize("n_rows", [0, 1, 2, 3])
@pytest.mark.parametrize("maintain_order", [True, False])
def test_add_aggstates_in_binary_expr_24504(
    lhs: tuple[pl.Expr, bool, list[int]],
    rhs: tuple[pl.Expr, bool, list[int]],
    n_rows: int,
    maintain_order: bool,
) -> None:
    df = pl.DataFrame({"g": [10, 10, 20], "n": [2, 1, 3]})
    lf = df.head(n_rows).lazy()
    expr = pl.Expr.add(lhs[0].alias("lhs"), rhs[0].alias("rhs")).alias("expr")
    q = lf.group_by("g", maintain_order=maintain_order).agg(expr)
    out = q.collect()

    # check schema
    assert q.collect_schema() == out.schema

    # check output against ground truth
    if n_rows in [1, 2, 3]:
        data = df.to_dict(as_series=False)
        result: dict[int, Any] = {}
        for gg, ll, rr in zip(
            data["g"][:n_rows], lhs[2][:n_rows], rhs[2][:n_rows], strict=True
        ):
            result.setdefault(gg, []).append(ll + rr)
        if lhs[1] and rhs[1]:
            # expect scalar result
            result = {k: v[0] for k, v in result.items()}
        expected = pl.DataFrame(
            {"g": list(result.keys()), "expr": list(result.values())}
        )
        assert_frame_equal(out, expected, check_row_order=maintain_order)

    # check output against non_aggregated expression evaluation
    if n_rows in [1, 2, 3]:
        print(f"df\n{df}")
        grouped = df.head(n_rows).group_by("g", maintain_order=maintain_order)
        out_non_agg = pl.DataFrame({})
        for df_group in grouped:
            df = df_group[1]
            print(f"df pre expr:\n{df}", flush=True)
            if lhs[1] and rhs[1]:
                df = df.head(1)
                df = df.select(["g", expr])
            else:
                df = df.select(["g", expr.implode()]).head(1)
            print(f"df post expr:{df}\n")
            out_non_agg = out_non_agg.vstack(df)
            print(f"out_non_agg:\n{out_non_agg}")

        assert_frame_equal(out, out_non_agg, check_row_order=maintain_order)


# parametric tuples: (expr, is_scalar)
agg_expressions_sort = [
    (pl.lit(7, pl.Int64), True),  # LiteralScalar
    (pl.col("n"), False),  # NotAggregated
    (pl.col("n").sort(), False),  # NotAggregated w groups modified
    (pl.int_range(pl.len()), False),  # AggregatedList
    (pl.int_range(pl.len()).reverse(), False),  # AggregatedList w groups modified
    (pl.col("n").first(), True),  # AggregatedScalar
]


@pytest.mark.parametrize("lhs", agg_expressions_sort)
@pytest.mark.parametrize("rhs", agg_expressions_sort)
@pytest.mark.parametrize("maintain_order", [True, False])
def test_add_aggstates_with_sort_in_binary_expr_24504(
    lhs: tuple[pl.Expr, bool, list[int]],
    rhs: tuple[pl.Expr, bool, list[int]],
    maintain_order: bool,
) -> None:
    df = pl.DataFrame({"g": [10, 10, 20], "n": [2, 1, 3]})
    lf = df.lazy()
    expr = pl.Expr.add(lhs[0].alias("lhs"), rhs[0].alias("rhs")).alias("expr")
    q = lf.group_by("g", maintain_order=maintain_order).agg(expr)
    out = q.collect()

    # check schema
    assert q.collect_schema() == out.schema

    # check output against non_aggregated expression evaluation
    grouped = df.group_by("g", maintain_order=maintain_order)
    out_non_agg = pl.DataFrame({})
    for df_group in grouped:
        df = df_group[1]
        if lhs[1] and rhs[1]:
            df = df.head(1)
            df = df.select(["g", expr])
        else:
            df = df.select(["g", expr.implode()]).head(1)
        out_non_agg = out_non_agg.vstack(df)

    assert_frame_equal(out, out_non_agg, check_row_order=maintain_order)


@pytest.mark.parametrize("maintain_order", [True, False])
def test_binary_context_nested(maintain_order: bool) -> None:
    df = pl.DataFrame({"groups": [1, 1, 2, 2, 3, 3], "vals": [1, 13, 3, 87, 1, 6]})
    out = (
        df.lazy()
        .group_by(pl.col("groups"), maintain_order=maintain_order)
        .agg(
            [
                pl.when(pl.col("vals").eq(pl.lit(1)))
                .then(pl.col("vals").sum())
                .otherwise(pl.lit(90))
                .alias("vals")
            ]
        )
    ).collect()
    expected = pl.DataFrame(
        {"groups": [1, 2, 3], "vals": [[14, 90], [90, 90], [7, 90]]}
    )
    assert_frame_equal(out, expected, check_row_order=maintain_order)


def test_get() -> None:
    # N binary, scalar index (N to 1).
    df = pl.DataFrame({"a": [b"\x01\x02\x03", b"", b"\x04\x05"]})
    result = df.select(pl.col("a").bin.get(0, null_on_oob=True))
    expected = pl.DataFrame({"a": [1, None, 4]}, schema={"a": pl.UInt8})
    assert_frame_equal(result, expected)

    # Negative index.
    result = df.select(pl.col("a").bin.get(-1, null_on_oob=True))
    expected = pl.DataFrame({"a": [3, None, 5]}, schema={"a": pl.UInt8})
    assert_frame_equal(result, expected)

    # Null index.
    result = df.select(
        pl.col("a").bin.get(pl.lit(None, dtype=pl.Int64), null_on_oob=True)
    )
    expected = pl.DataFrame({"a": [None, None, None]}, schema={"a": pl.UInt8})
    assert_frame_equal(result, expected)

    # N binary, N indices (N to N).
    df = pl.DataFrame(
        {
            "a": [b"\x01\x02\x03", b"\x04\x05", b"\x06"],
            "idx": [2, 0, 0],
        }
    )
    result = df.select(pl.col("a").bin.get(pl.col("idx"), null_on_oob=True))
    expected = pl.DataFrame({"a": [3, 4, 6]}, schema={"a": pl.UInt8})
    assert_frame_equal(result, expected)

    # 1 binary, N indices (1 to N).
    result = pl.select(
        pl.lit(pl.Series("a", [b"\x01\x02\x03"])).bin.get(
            pl.Series("idx", [0, 1, 2]), null_on_oob=True
        )
    )
    expected = pl.DataFrame({"a": [1, 2, 3]}, schema={"a": pl.UInt8})
    assert_frame_equal(result, expected)

    # OOB raises error.
    df = pl.DataFrame({"a": [b"\x01\x02"]})
    with pytest.raises(pl.exceptions.OutOfBoundsError, match="out of bounds"):
        df.select(pl.col("a").bin.get(5))
