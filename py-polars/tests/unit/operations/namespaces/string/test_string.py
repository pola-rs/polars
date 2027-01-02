from __future__ import annotations

import re
import struct
from datetime import date, datetime, time
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import pytest

import polars as pl
import polars.selectors as cs
from polars.exceptions import (
    AttributeRemovedError,
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    PolarsInefficientMapWarning,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import EngineType


def test_str_slice() -> None:
    df = pl.DataFrame({"a": ["foobar", "barfoo"]})
    assert df["a"].str.slice(-3).to_list() == ["bar", "foo"]
    assert df.select([pl.col("a").str.slice(2, 4)])["a"].to_list() == ["obar", "rfoo"]


def test_str_slice_expr() -> None:
    df = pl.DataFrame(
        {
            "a": ["foobar", None, "barfoo", "abcd", ""],
            "offset": [1, 3, None, -3, 2],
            "length": [3, 4, 2, None, 2],
        }
    )
    out = df.select(
        all_expr=pl.col("a").str.slice("offset", "length"),
        offset_expr=pl.col("a").str.slice("offset", 2),
        length_expr=pl.col("a").str.slice(0, "length"),
        length_none=pl.col("a").str.slice("offset", None),
        offset_length_lit=pl.col("a").str.slice(-3, 3),
        str_lit=pl.lit("qwert").str.slice("offset", "length"),
    )
    expected = pl.DataFrame(
        {
            "all_expr": ["oob", None, None, "bcd", ""],
            "offset_expr": ["oo", None, None, "bc", ""],
            "length_expr": ["foo", None, "ba", "abcd", ""],
            "length_none": ["oobar", None, None, "bcd", ""],
            "offset_length_lit": ["bar", None, "foo", "bcd", ""],
            "str_lit": ["wer", "rt", None, "ert", "er"],
        }
    )
    assert_frame_equal(out, expected)

    # negative length is not allowed
    with pytest.raises(InvalidOperationError):
        df.select(pl.col("a").str.slice(0, -1))


def test_str_slice_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.slice(pl.Series([1, 2])))


@pytest.mark.parametrize("descending", [False, True])
def test_str_slice_sorted_flag(descending: bool) -> None:
    s = pl.Series("a", ["xb", "ya", "zc"]).sort(descending=descending)
    flag = "SORTED_DESC" if descending else "SORTED_ASC"
    kept = ["z", "y", "x"] if descending else ["x", "y", "z"]
    assert s.flags[flag]

    # prefix -> order preserved, flag kept (in whichever direction it was set)
    for prefix in (s.str.head(1), s.str.slice(0, 1)):
        assert prefix.to_list() == kept
        assert prefix.flags[flag]
        assert prefix.min() == "x"
        assert prefix.max() == "z"

    # non-prefix -> order not preserved, flag cleared in both directions
    for sliced in (s.str.slice(1), s.str.tail(1)):
        assert not sliced.flags["SORTED_ASC"]
        assert not sliced.flags["SORTED_DESC"]
        assert sliced.min() == "a"
        assert sliced.max() == "c"


@pytest.mark.parametrize(
    ("input", "n", "output"),
    [
        (["012345", "", None], 0, ["", "", None]),
        (["012345", "", None], 2, ["01", "", None]),
        (["012345", "", None], -2, ["0123", "", None]),
        (["012345", "", None], 100, ["012345", "", None]),
        (["012345", "", None], -100, ["", "", None]),
    ],
)
def test_str_head(input: list[str], n: int, output: list[str]) -> None:
    assert pl.Series(input).str.head(n).to_list() == output


@pytest.mark.parametrize(
    ("input", "n", "output"),
    [
        ("你好世界", 0, ""),
        ("你好世界", 2, "你好"),
        ("你好世界", 999, "你好世界"),
        ("你好世界", -1, "你好世"),
        ("你好世界", -2, "你好"),
        ("你好世界", -999, ""),
    ],
)
def test_str_head_codepoints(input: str, n: int, output: str) -> None:
    assert pl.Series([input]).str.head(n).to_list() == [output]


def test_str_head_expr() -> None:
    s = "012345"
    df = pl.DataFrame(
        {"a": [s, s, s, s, s, s, "", None], "n": [0, 2, -2, 100, -100, None, 3, -2]}
    )
    out = df.select(
        n_expr=pl.col("a").str.head("n"),
        n_pos2=pl.col("a").str.head(2),
        n_neg2=pl.col("a").str.head(-2),
        n_pos100=pl.col("a").str.head(100),
        n_pos_neg100=pl.col("a").str.head(-100),
        n_pos_0=pl.col("a").str.head(0),
        str_lit=pl.col("a").str.head(pl.lit(2)),
        lit_expr=pl.lit(s).str.head("n"),
        lit_n=pl.lit(s).str.head(2),
    )
    expected = pl.DataFrame(
        {
            "n_expr": ["", "01", "0123", "012345", "", None, "", None],
            "n_pos2": ["01", "01", "01", "01", "01", "01", "", None],
            "n_neg2": ["0123", "0123", "0123", "0123", "0123", "0123", "", None],
            "n_pos100": [s, s, s, s, s, s, "", None],
            "n_pos_neg100": ["", "", "", "", "", "", "", None],
            "n_pos_0": ["", "", "", "", "", "", "", None],
            "str_lit": ["01", "01", "01", "01", "01", "01", "", None],
            "lit_expr": ["", "01", "0123", "012345", "", None, "012", "0123"],
            "lit_n": ["01", "01", "01", "01", "01", "01", "01", "01"],
        }
    )
    assert_frame_equal(out, expected)


def test_str_head_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.head(pl.Series([1, 2])))


@pytest.mark.parametrize(
    ("input", "n", "output"),
    [
        (["012345", "", None], 0, ["", "", None]),
        (["012345", "", None], 2, ["45", "", None]),
        (["012345", "", None], -2, ["2345", "", None]),
        (["012345", "", None], 100, ["012345", "", None]),
        (["012345", "", None], -100, ["", "", None]),
    ],
)
def test_str_tail(input: list[str], n: int, output: list[str]) -> None:
    assert pl.Series(input).str.tail(n).to_list() == output


@pytest.mark.parametrize(
    ("input", "n", "output"),
    [
        ("你好世界", 0, ""),
        ("你好世界", 2, "世界"),
        ("你好世界", 999, "你好世界"),
        ("你好世界", -1, "好世界"),
        ("你好世界", -2, "世界"),
        ("你好世界", -999, ""),
    ],
)
def test_str_tail_codepoints(input: str, n: int, output: str) -> None:
    assert pl.Series([input]).str.tail(n).to_list() == [output]


def test_str_tail_expr() -> None:
    s = "012345"
    df = pl.DataFrame(
        {"a": [s, s, s, s, s, s, "", None], "n": [0, 2, -2, 100, -100, None, 3, -2]}
    )
    out = df.select(
        n_expr=pl.col("a").str.tail("n"),
        n_pos2=pl.col("a").str.tail(2),
        n_neg2=pl.col("a").str.tail(-2),
        n_pos100=pl.col("a").str.tail(100),
        n_pos_neg100=pl.col("a").str.tail(-100),
        n_pos_0=pl.col("a").str.tail(0),
        str_lit=pl.col("a").str.tail(pl.lit(2)),
        lit_expr=pl.lit(s).str.tail("n"),
        lit_n=pl.lit(s).str.tail(2),
    )
    expected = pl.DataFrame(
        {
            "n_expr": ["", "45", "2345", "012345", "", None, "", None],
            "n_pos2": ["45", "45", "45", "45", "45", "45", "", None],
            "n_neg2": ["2345", "2345", "2345", "2345", "2345", "2345", "", None],
            "n_pos100": [s, s, s, s, s, s, "", None],
            "n_pos_neg100": ["", "", "", "", "", "", "", None],
            "n_pos_0": ["", "", "", "", "", "", "", None],
            "str_lit": ["45", "45", "45", "45", "45", "45", "", None],
            "lit_expr": ["", "45", "2345", "012345", "", None, "345", "2345"],
            "lit_n": ["45", "45", "45", "45", "45", "45", "45", "45"],
        }
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("n", "head", "tail"),
    [
        (-(2**63), "", ""),
        (2**63 - 1, "aü", "aü"),
        (pl.lit(2**63, pl.UInt64), "aü", "aü"),
        (pl.lit(2**64 - 1, pl.UInt64), "aü", "aü"),
    ],
)
def test_str_head_tail_extreme_count(n: int | pl.Expr, head: str, tail: str) -> None:
    df = pl.DataFrame({"s": ["aü", None]})
    out = df.select(
        head=pl.col("s").str.head(n),
        tail=pl.col("s").str.tail(n),
        head_lit=pl.lit("aü").str.head(pl.repeat(n, 2)),
        bin_head=pl.col("s").cast(pl.Binary).bin.head(n),
        bin_tail=pl.col("s").cast(pl.Binary).bin.tail(n),
    )
    assert out.to_dict(as_series=False) == {
        "head": [head, None],
        "tail": [tail, None],
        "head_lit": [head, head],
        "bin_head": [head.encode(), None],
        "bin_tail": [tail.encode(), None],
    }


def test_str_head_tail_repeated_count() -> None:
    df = pl.DataFrame({"s": ["abc", "de", None]}).with_columns(n=pl.lit(2))
    out = df.select(
        head=pl.col("s").str.head("n"),
        tail=pl.col("s").str.tail("n"),
        bin_head=pl.col("s").cast(pl.Binary).bin.head("n"),
        lit_head=pl.lit("xyz").str.head("n"),
    )
    assert out.to_dict(as_series=False) == {
        "head": ["ab", "de", None],
        "tail": ["bc", "de", None],
        "bin_head": [b"ab", b"de", None],
        "lit_head": ["xy", "xy", "xy"],
    }
    s = pl.Series("s", ["aba", "ac"]).sort()
    out = s.to_frame().with_columns(n=pl.lit(-1)).select(pl.col("s").str.head("n"))
    assert out["s"].to_list() == ["ab", "a"]
    assert out["s"].min() == "a"


def test_str_slice_min_offset() -> None:
    df = pl.DataFrame({"s": ["aü", None]})
    out = df.select(
        rest=pl.col("s").str.slice(-(2**63)),
        two=pl.col("s").str.slice(-(2**63), 2),
        bin_rest=pl.col("s").cast(pl.Binary).bin.slice(-(2**63)),
        bin_two=pl.col("s").cast(pl.Binary).bin.slice(-(2**63), 2),
    )
    assert out.to_dict(as_series=False) == {
        "rest": ["aü", None],
        "two": ["", None],
        "bin_rest": ["aü".encode(), None],
        "bin_two": [b"", None],
    }


def test_str_tail_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.tail(pl.Series([1, 2])))


def test_str_slice_multibyte() -> None:
    ref = "你好世界"
    s = pl.Series([ref])

    # Pad the string to simplify (negative) offsets starting before/after the string.
    npad = 20
    padref = "_" * npad + ref + "_" * npad
    for start in range(-5, 6):
        for length in range(6):
            offset = npad + start if start >= 0 else npad + start + len(ref)
            correct = padref[offset : offset + length].strip("_")
            result = s.str.slice(start, length)
            expected = pl.Series([correct])
            assert_series_equal(result, expected)


def test_str_len_bytes() -> None:
    s = pl.Series(["Café", None, "345", "東京"])
    result = s.str.len_bytes()
    expected = pl.Series([5, None, 3, 6], dtype=pl.UInt32)
    assert_series_equal(result, expected)


def test_str_len_chars() -> None:
    s = pl.Series(["Café", None, "345", "東京"])
    result = s.str.len_chars()
    expected = pl.Series([4, None, 3, 2], dtype=pl.UInt32)
    assert_series_equal(result, expected)


def test_str_len_chars_inline_and_long_strings() -> None:
    values = ["", "a", "é", "東", "😀"]
    for n in [11, 12, 13, 127, 128, 129, 300]:
        for c in ["é", "東", "😀"]:
            values.append("a" * (n - len(c.encode())) + c)
            values.append(c + "a" * (n - len(c.encode())))
            values.append(c * (n // len(c.encode())))
    s = pl.Series([*values, None])
    expected = pl.Series([*(len(v) for v in values), None], dtype=pl.UInt32)
    assert_series_equal(s.str.len_chars(), expected)
    assert_series_equal(s[3:].str.len_chars(), expected[3:])


def test_str_len_chars_null_view_with_padding() -> None:
    # A null view of length 0 whose padding bytes look like UTF-8 continuation bytes.
    null_view = struct.pack("<I", 0) + b"\x80" * 12
    value_view = struct.pack("<I", 2) + "é".encode() + bytes(10)
    arr = pa.Array.from_buffers(
        pa.string_view(),
        2,
        [pa.py_buffer(b"\x02"), pa.py_buffer(null_view + value_view)],
        null_count=1,
    )
    s = pl.Series(arr)
    assert_series_equal(s.str.len_chars(), pl.Series([None, 1], dtype=pl.UInt32))


def test_str_contains() -> None:
    s = pl.Series(["messi", "ronaldo", "ibrahimovic"])
    expected = pl.Series([True, False, False])
    assert_series_equal(s.str.contains("mes"), expected)


def test_str_contains_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.contains(pl.Series(["a", "b"])))  # type: ignore [arg-type]


def test_count_match_literal() -> None:
    s = pl.Series(["12 dbc 3xy", "cat\\w", "1zy3\\d\\d", None])
    out = s.str.count_matches(r"\d", literal=True)
    expected = pl.Series([0, 0, 2, None], dtype=pl.UInt32)
    assert_series_equal(out, expected)

    out = s.str.count_matches(pl.Series([r"\w", r"\w", r"\d", r"\d"]), literal=True)
    expected = pl.Series([0, 1, 2, None], dtype=pl.UInt32)
    assert_series_equal(out, expected)


def test_str_encode() -> None:
    s = pl.Series(["foo", "bar", None])
    hex_encoded = pl.Series(["666f6f", "626172", None])
    base64_encoded = pl.Series(["Zm9v", "YmFy", None])

    assert_series_equal(s.str.encode("hex"), hex_encoded)
    assert_series_equal(s.str.encode("base64"), base64_encoded)
    with pytest.raises(ValueError):
        s.str.encode("utf8")  # type: ignore[arg-type]


def test_str_decode() -> None:
    hex_encoded = pl.Series(["666f6f", "626172", None])
    base64_encoded = pl.Series(["Zm9v", "YmFy", None])
    expected = pl.Series([b"foo", b"bar", None])

    assert_series_equal(hex_encoded.str.decode("hex"), expected)
    assert_series_equal(base64_encoded.str.decode("base64"), expected)


def test_str_decode_exception() -> None:
    s = pl.Series(["not a valid", "626172", None])
    with pytest.raises(ComputeError):
        s.str.decode(encoding="hex")
    with pytest.raises(ComputeError):
        s.str.decode(encoding="base64")
    with pytest.raises(ValueError):
        s.str.decode("utf8")  # type: ignore[arg-type]


@pytest.mark.parametrize("strict", [True, False])
def test_str_find(strict: bool) -> None:
    df = pl.DataFrame(
        data=[
            ("Dubai", 3564931, "b[ai]", "ai"),
            ("Abu Dhabi", 1807000, "b[ai]", " "),
            ("Sharjah", 1405000, "[ai]n", "s"),
            ("Al Ain", 846747, "[ai]n", ""),
            ("Ajman", 490035, "[ai]n", "ma"),
            ("Ras Al Khaimah", 191753, "a.+a", "Kha"),
            ("Fujairah", 118933, "a.+a", None),
            ("Umm Al Quwain", 59098, "a.+a", "wa"),
            (None, None, None, "n/a"),
        ],
        schema={
            "city": pl.String,
            "population": pl.Int32,
            "pat": pl.String,
            "lit": pl.String,
        },
        orient="row",
    )
    city, pop, pat, lit = (pl.col(c) for c in ("city", "population", "pat", "lit"))

    for match_lit in (True, False):
        res = df.select(
            find_a_regex=city.str.find("(?i)a", strict=strict),
            find_a_lit=city.str.find("a", literal=match_lit),
            find_00_lit=pop.cast(pl.String).str.find("00", literal=match_lit),
            find_col_lit=city.str.find(lit, strict=strict, literal=match_lit),
            find_col_pat=city.str.find(pat, strict=strict),
        )
        assert res.to_dict(as_series=False) == {
            "find_a_regex": [3, 0, 2, 0, 0, 1, 3, 4, None],
            "find_a_lit": [3, 6, 2, None, 3, 1, 3, 10, None],
            "find_00_lit": [None, 4, 4, None, 2, None, None, None, None],
            "find_col_lit": [3, 3, None, 0, 2, 7, None, 9, None],
            "find_col_pat": [2, 7, None, 4, 3, 1, 3, None, None],
        }


def test_str_find_invalid_regex() -> None:
    # test behaviour of 'strict' with invalid regular expressions
    df = pl.DataFrame({"txt": ["AbCdEfG"]})
    rx_invalid = "(?i)AB.))"

    with pytest.raises(ComputeError):
        df.with_columns(pl.col("txt").str.find(rx_invalid, strict=True))

    res = df.with_columns(pl.col("txt").str.find(rx_invalid, strict=False))
    assert res.item() is None


def test_str_find_escaped_chars() -> None:
    # test behaviour of 'literal=True' with special chars
    df = pl.DataFrame({"txt": ["123.*465", "x(x?)x"]})

    res = df.with_columns(
        x1=pl.col("txt").str.find("(x?)", literal=True),
        x2=pl.col("txt").str.find(".*4", literal=True),
        x3=pl.col("txt").str.find("(x?)"),
        x4=pl.col("txt").str.find(".*4"),
    )
    # ┌──────────┬──────┬──────┬─────┬──────┐
    # │ txt      ┆ x1   ┆ x2   ┆ x3  ┆ x4   │
    # │ ---      ┆ ---  ┆ ---  ┆ --- ┆ ---  │
    # │ str      ┆ u32  ┆ u32  ┆ u32 ┆ u32  │
    # ╞══════════╪══════╪══════╪═════╪══════╡
    # │ 123.*465 ┆ null ┆ 3    ┆ 0   ┆ 0    │
    # │ x(x?)x   ┆ 1    ┆ null ┆ 0   ┆ null │
    # └──────────┴──────┴──────┴─────┴──────┘
    assert_frame_equal(
        pl.DataFrame(
            {
                "txt": ["123.*465", "x(x?)x"],
                "x1": [None, 1],
                "x2": [3, None],
                "x3": [0, 0],
                "x4": [0, None],
            }
        ).cast({cs.signed_integer(): pl.UInt32}),
        res,
    )


def test_str_find_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.find(pl.Series(["a", "b"])))  # type: ignore [arg-type]


def test_str_find_char_offsets() -> None:
    df = pl.DataFrame(
        {
            "s": [
                "héllo wörld",
                "日本語テキスト",
                "𝕋𝕖𝕤𝕥 test",  # noqa: RUF001
                "éa(x?)",
                "ñandú",
                "ü",
                None,
            ],
            "lit": ["l", "テ", "t", "", "zz", None, "a"],
            "pat": ["o\\b", "[キス]", "e.t", "a\\(", "d.", None, "a"],
        }
    )
    s = pl.col("s")
    out = df.select(
        lit_o=s.str.find("ö", literal=True),
        lit_te=s.str.find("テ", literal=True),
        lit_t=s.str.find("t", literal=True),
        lit_empty=s.str.find("", literal=True),
        lit_none=s.str.find("zz", literal=True),
        lit_meta=s.str.find("a(x?)", literal=True),
        lit_col=s.str.find(pl.col("lit"), literal=True),
        lit_broadcast=pl.lit("héllo wörld").str.find(pl.col("lit"), literal=True),
        re_alt=s.str.find("ö|w"),
        re_flag=s.str.find("(?i)T"),
        re_col=s.str.find(pl.col("pat")),
    )
    expected = pl.DataFrame(
        {
            "lit_o": [7, None, None, None, None, None, None],
            "lit_te": [None, 3, None, None, None, None, None],
            "lit_t": [None, None, 5, None, None, None, None],
            "lit_empty": [0, 0, 0, 0, 0, 0, None],
            "lit_none": [None] * 7,
            "lit_meta": [None, None, None, 1, None, None, None],
            "lit_col": [2, 3, 5, 0, None, None, None],
            "lit_broadcast": [2, None, None, 0, None, None, None],
            "re_alt": [6, None, None, None, None, None, None],
            "re_flag": [None, None, 5, None, None, None, None],
            "re_col": [4, 4, 6, 1, 3, None, None],
        },
        schema=dict.fromkeys(out.columns, pl.UInt32),
    )
    assert_frame_equal(out, expected)


def test_hex_decode_return_dtype() -> None:
    data = {"a": ["68656c6c6f", "776f726c64"]}
    expr = pl.col("a").str.decode("hex")

    df = pl.DataFrame(data).select(expr)
    assert df.schema == {"a": pl.Binary}

    ldf = pl.LazyFrame(data).select(expr)
    assert ldf.collect_schema() == {"a": pl.Binary}


def test_base64_decode_return_dtype() -> None:
    data = {"a": ["Zm9v", "YmFy"]}
    expr = pl.col("a").str.decode("base64")

    df = pl.DataFrame(data).select(expr)
    assert df.schema == {"a": pl.Binary}

    ldf = pl.LazyFrame(data).select(expr)
    assert ldf.collect_schema() == {"a": pl.Binary}


def test_str_replace_str_replace_all() -> None:
    s = pl.Series(["hello", "world", "test", "rooted"])
    expected = pl.Series(["hell0", "w0rld", "test", "r0oted"])
    assert_series_equal(s.str.replace("o", "0"), expected)

    expected = pl.Series(["hell0", "w0rld", "test", "r00ted"])
    assert_series_equal(s.str.replace_all("o", "0"), expected)


def test_str_replace_n_single() -> None:
    s = pl.Series(["aba", "abaa"])

    assert s.str.replace("a", "b", n=1).to_list() == ["bba", "bbaa"]
    assert s.str.replace("a", "b", n=2).to_list() == ["bbb", "bbba"]
    assert s.str.replace("a", "b", n=3).to_list() == ["bbb", "bbbb"]


def test_str_replace_n_same_length() -> None:
    # pat and val have the same length
    # this triggers a fast path
    s = pl.Series(["abfeab", "foobarabfooabab"])
    assert s.str.replace("ab", "AB", n=1).to_list() == ["ABfeab", "foobarABfooabab"]
    assert s.str.replace("ab", "AB", n=2).to_list() == ["ABfeAB", "foobarABfooABab"]
    assert s.str.replace("ab", "AB", n=3).to_list() == ["ABfeAB", "foobarABfooABAB"]


def test_str_to_lowercase() -> None:
    s = pl.Series(["Hello", "WORLD"])
    expected = pl.Series(["hello", "world"])
    assert_series_equal(s.str.to_lowercase(), expected)

    vals = ["ΟΔΟΣ", "ABCDEFGHIJKLMNOPΣ", "ABCDEFGHIJKLMNOPΣ ABC", "ABCDEFGHIJKLMNOP ΣA"]
    assert pl.Series(vals).str.to_lowercase().to_list() == [v.lower() for v in vals]


def test_str_to_uppercase() -> None:
    s = pl.Series(["Hello", "WORLD"])
    expected = pl.Series(["HELLO", "WORLD"])
    assert_series_equal(s.str.to_uppercase(), expected)


def test_str_case_cyrillic() -> None:
    vals = ["Biтpyк", "Iвaн"]
    s = pl.Series(vals)
    assert s.str.to_lowercase().to_list() == [a.lower() for a in vals]
    assert s.str.to_uppercase().to_list() == [a.upper() for a in vals]


def test_str_to_integer() -> None:
    bin = pl.Series(["110", "101", "010"])
    assert_series_equal(bin.str.to_integer(base=2), pl.Series([6, 5, 2]).cast(pl.Int64))

    hex = pl.Series(["fa1e", "ff00", "cafe", "invalid", None])
    assert_series_equal(
        hex.str.to_integer(base=16, strict=False),
        pl.Series([64030, 65280, 51966, None, None]).cast(pl.Int64),
        check_exact=True,
    )

    with pytest.raises(ComputeError):
        hex.str.to_integer(base=16)


@pytest.mark.parametrize("strict", [False, True])
def test_str_to_integer_invalid_base(strict: bool) -> None:
    numbers = pl.Series(["1", "ZZZ", "-ABCZZZ", None])
    with pytest.raises(ComputeError):
        numbers.str.to_integer(base=100, strict=strict)

    df = pl.DataFrame({"str": numbers, "base": [0, 1, 100, None]})
    with pytest.raises(ComputeError):
        df.select(pl.col("str").str.to_integer(base=pl.col("base"), strict=strict))


def test_str_to_integer_base_expr() -> None:
    df = pl.DataFrame(
        {"str": ["110", "ff00", "234", None, "130"], "base": [2, 16, 10, 8, None]}
    )
    out = df.select(base_expr=pl.col("str").str.to_integer(base="base"))
    expected = pl.DataFrame({"base_expr": [6, 65280, 234, None, None]})
    assert_frame_equal(out, expected)

    # test strict raise
    df = pl.DataFrame({"str": ["110", "ff00", "cafe", None], "base": [2, 10, 10, 8]})

    with pytest.raises(ComputeError):
        df.select(pl.col("str").str.to_integer(base="base"))


def test_str_to_integer_base_literal() -> None:
    df = pl.DataFrame(
        {
            "bin": ["110", "101", "-010", "invalid", None],
            "hex": ["fa1e", "ff00", "cafe", "invalid", None],
        }
    )
    result = df.with_columns(
        pl.col("bin").str.to_integer(base=2, strict=False),
        pl.col("hex").str.to_integer(base=16, strict=False),
    )

    expected = pl.DataFrame(
        {
            "bin": [6, 5, -2, None, None],
            "hex": [64030, 65280, 51966, None, None],
        }
    )
    assert_frame_equal(result, expected)

    with pytest.raises(ComputeError):
        df.with_columns(
            pl.col("bin").str.to_integer(base=2),
            pl.col("hex").str.to_integer(base=16),
        )


def test_str_to_integer_dtype() -> None:
    lf = pl.LazyFrame(
        {
            "str": ["1111111", "7f", "127", None, "42"],
            "base": [2, 16, 10, 8, None],
        }
    )
    out = lf.select(
        i8=pl.col("str").str.to_integer(base="base", dtype=pl.Int8),
        i16=pl.col("str").str.to_integer(base="base", dtype=pl.Int16),
        i32=pl.col("str").str.to_integer(base="base", dtype=pl.Int32),
        i64=pl.col("str").str.to_integer(base="base", dtype=pl.Int64),
        u8=pl.col("str").str.to_integer(base="base", dtype=pl.UInt8),
        u16=pl.col("str").str.to_integer(base="base", dtype=pl.UInt16),
        u32=pl.col("str").str.to_integer(base="base", dtype=pl.UInt32),
        u64=pl.col("str").str.to_integer(base="base", dtype=pl.UInt64),
        default=pl.col("str").str.to_integer(base="base"),
    ).collect()

    expected = pl.DataFrame(
        {
            "i8": [127, 127, 127, None, None],
            "i16": [127, 127, 127, None, None],
            "i32": [127, 127, 127, None, None],
            "i64": [127, 127, 127, None, None],
            "u8": [127, 127, 127, None, None],
            "u16": [127, 127, 127, None, None],
            "u32": [127, 127, 127, None, None],
            "u64": [127, 127, 127, None, None],
            "default": [127, 127, 127, None, None],
        },
        schema={
            "i8": pl.Int8,
            "i16": pl.Int16,
            "i32": pl.Int32,
            "i64": pl.Int64,
            "u8": pl.UInt8,
            "u16": pl.UInt16,
            "u32": pl.UInt32,
            "u64": pl.UInt64,
            "default": pl.Int64,
        },
    )
    assert lf.collect_schema() == lf.collect().schema
    assert_frame_equal(out, expected)


def test_str_to_integer_large() -> None:
    df = pl.DataFrame(
        {
            "str": [
                "-6129899454972456276923959272",
                "1A44E53BFEBA967E6682FBB0",
                "10100110111110110101110100000100110010101111000100011000000100010101010101101011111111101000",
                None,
                "7798994549724957734429272",
            ],
            "base": [10, 16, 2, 8, None],
        }
    )
    out = df.select(i128=pl.col("str").str.to_integer(base="base", dtype=pl.Int128))
    expected = pl.DataFrame(
        {
            "i128": [
                -6129899454972456276923959272,
                8129899739726392769273592752,
                3229899454972495776923959272,
                None,
                None,
            ]
        },
        schema={"i128": pl.Int128},
    )
    assert_frame_equal(out, expected)

    # test strict raise
    df = pl.DataFrame(
        {
            "i128": [
                "612989945497245627692395927261298994549724562769239592726129899454972456276923959272",
                "1A44E53BFEBA967E6682FBB0",
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "7798994549724957734429272",
                None,
                "7798994549724957734429272",
            ],
            "base": [10, 2, 16, 10, 8, None],
        }
    )

    with pytest.raises(ComputeError):
        df.select(pl.col("i128").str.to_integer(base="base", dtype=pl.Int128))


def test_str_strip_chars_expr() -> None:
    df = pl.DataFrame(
        {
            "s": [" hello ", "^^world^^", "&&hi&&", "  polars  ", None],
            "pat": [" ", "^", "&", None, "anything"],
        }
    )

    all_expr = df.select(
        pl.col("s").str.strip_chars(pl.col("pat")).alias("strip_chars"),
        pl.col("s").str.strip_chars_start(pl.col("pat")).alias("strip_chars_start"),
        pl.col("s").str.strip_chars_end(pl.col("pat")).alias("strip_chars_end"),
    )

    expected = pl.DataFrame(
        {
            "strip_chars": ["hello", "world", "hi", "polars", None],
            "strip_chars_start": ["hello ", "world^^", "hi&&", "polars  ", None],
            "strip_chars_end": [" hello", "^^world", "&&hi", "  polars", None],
        }
    )

    assert_frame_equal(all_expr, expected)

    strip_by_null = df.select(
        pl.col("s").str.strip_chars(None).alias("strip_chars"),
        pl.col("s").str.strip_chars_start(None).alias("strip_chars_start"),
        pl.col("s").str.strip_chars_end(None).alias("strip_chars_end"),
    )

    # only whitespace are stripped.
    expected = pl.DataFrame(
        {
            "strip_chars": ["hello", "^^world^^", "&&hi&&", "polars", None],
            "strip_chars_start": ["hello ", "^^world^^", "&&hi&&", "polars  ", None],
            "strip_chars_end": [" hello", "^^world^^", "&&hi&&", "  polars", None],
        }
    )
    assert_frame_equal(strip_by_null, expected)


def test_str_strip_chars() -> None:
    s = pl.Series([" hello ", "world\t "])
    expected = pl.Series(["hello", "world"])
    assert_series_equal(s.str.strip_chars(), expected)

    expected = pl.Series(["hell", "world"])
    assert_series_equal(s.str.strip_chars().str.strip_chars("o"), expected)

    expected = pl.Series(["ell", "rld\t"])
    assert_series_equal(s.str.strip_chars(" hwo"), expected)


def test_str_strip_chars_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.strip_chars(pl.Series(["a", "b"])))


def test_str_strip_chars_start() -> None:
    s = pl.Series([" hello ", "\t world"])
    expected = pl.Series(["hello ", "world"])
    assert_series_equal(s.str.strip_chars_start(), expected)

    expected = pl.Series(["ello ", "world"])
    assert_series_equal(s.str.strip_chars_start().str.strip_chars_start("h"), expected)

    expected = pl.Series(["ello ", "\t world"])
    assert_series_equal(s.str.strip_chars_start("hw "), expected)


def test_str_strip_chars_start_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.strip_chars_start(pl.Series(["a", "b"])))


def test_str_strip_chars_end() -> None:
    s = pl.Series([" hello ", "world\t "])
    expected = pl.Series([" hello", "world"])
    assert_series_equal(s.str.strip_chars_end(), expected)

    expected = pl.Series([" hell", "world"])
    assert_series_equal(s.str.strip_chars_end().str.strip_chars_end("o"), expected)

    expected = pl.Series([" he", "wor"])
    assert_series_equal(s.str.strip_chars_end("odl \t"), expected)


def test_str_strip_chars_end_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.strip_chars_end(pl.Series(["a", "b"])))


def test_str_strip_whitespace() -> None:
    s = pl.Series("a", ["trailing  ", "  leading", "  both  "])

    expected = pl.Series("a", ["trailing", "  leading", "  both"])
    assert_series_equal(s.str.strip_chars_end(), expected)

    expected = pl.Series("a", ["trailing  ", "leading", "both  "])
    assert_series_equal(s.str.strip_chars_start(), expected)

    expected = pl.Series("a", ["trailing", "leading", "both"])
    assert_series_equal(s.str.strip_chars(), expected)


def test_str_strip_prefix_literal() -> None:
    s = pl.Series(["foo:bar", "foofoo:bar", "bar:bar", "foo", "", None])
    expected = pl.Series([":bar", "foo:bar", "bar:bar", "", "", None])
    assert_series_equal(s.str.strip_prefix("foo"), expected)
    # test null literal
    expected = pl.Series([None, None, None, None, None, None], dtype=pl.String)
    assert_series_equal(s.str.strip_prefix(pl.lit(None, dtype=pl.String)), expected)


def test_str_strip_prefix_suffix_expr() -> None:
    df = pl.DataFrame(
        {
            "s": ["foo-bar", "foobarbar", "barfoo", "", "anything", None],
            "prefix": ["foo", "foobar", "foo", "", None, "bar"],
            "suffix": ["bar", "barbar", "bar", "", None, "foo"],
        }
    )
    out = df.select(
        pl.col("s").str.strip_prefix(pl.col("prefix")).alias("strip_prefix"),
        pl.col("s").str.strip_suffix(pl.col("suffix")).alias("strip_suffix"),
    )
    assert out.to_dict(as_series=False) == {
        "strip_prefix": ["-bar", "bar", "barfoo", "", None, None],
        "strip_suffix": ["foo-", "foo", "barfoo", "", None, None],
    }


def test_str_strip_prefix_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.strip_prefix(pl.Series(["a", "b"])))


def test_str_strip_suffix() -> None:
    s = pl.Series(["foo:bar", "foo:barbar", "foo:foo", "bar", "", None])
    expected = pl.Series(["foo:", "foo:bar", "foo:foo", "", "", None])
    assert_series_equal(s.str.strip_suffix("bar"), expected)
    # test null literal
    expected = pl.Series([None, None, None, None, None, None], dtype=pl.String)
    assert_series_equal(s.str.strip_suffix(pl.lit(None, dtype=pl.String)), expected)


def test_str_strip_suffix_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises(ShapeError):
        df.select(pl.col("num").str.strip_suffix(pl.Series(["a", "b"])))


def test_str_split() -> None:
    a = pl.Series("a", ["a, b", "a", "ab,c,de"])
    for out in [a.str.split(","), pl.select(pl.lit(a).str.split(",")).to_series()]:
        assert out[0].to_list() == ["a", " b"]
        assert out[1].to_list() == ["a"]
        assert out[2].to_list() == ["ab", "c", "de"]

    for out in [
        a.str.split(",", inclusive=True),
        pl.select(pl.lit(a).str.split(",", inclusive=True)).to_series(),
    ]:
        assert out[0].to_list() == ["a,", " b"]
        assert out[1].to_list() == ["a"]
        assert out[2].to_list() == ["ab,", "c,", "de"]


def test_json_decode_series() -> None:
    s = pl.Series(["[1, 2, 3]", None, "[4, 5, 6]"])
    expected = pl.Series([[1, 2, 3], None, [4, 5, 6]])
    dtype = pl.List(pl.Int64)
    assert_series_equal(s.str.json_decode(None), expected)
    assert_series_equal(s.str.json_decode(dtype), expected)

    s = pl.Series(['{"a": 1, "b": true}', None, '{"a": 2, "b": false}'])
    expected = pl.Series([{"a": 1, "b": True}, None, {"a": 2, "b": False}])
    dtype2 = pl.Struct([pl.Field("a", pl.Int64), pl.Field("b", pl.Boolean)])
    assert_series_equal(s.str.json_decode(None), expected)
    assert_series_equal(s.str.json_decode(dtype2), expected)

    expected = pl.Series([{"a": 1}, None, {"a": 2}])
    dtype2 = pl.Struct([pl.Field("a", pl.Int64)])
    assert_series_equal(s.str.json_decode(dtype2), expected)

    s = pl.Series([], dtype=pl.String)
    expected = pl.Series([], dtype=pl.List(pl.Int64))
    dtype = pl.List(pl.Int64)
    assert_series_equal(s.str.json_decode(dtype), expected)


def test_json_decode_lazy_expr() -> None:
    dtype = pl.Struct([pl.Field("a", pl.Int64), pl.Field("b", pl.Boolean)])
    ldf = (
        pl.DataFrame({"json": ['{"a": 1, "b": true}', None, '{"a": 2, "b": false}']})
        .lazy()
        .select(pl.col("json").str.json_decode(dtype))
    )
    expected = pl.DataFrame(
        {"json": [{"a": 1, "b": True}, None, {"a": 2, "b": False}]}
    ).lazy()
    assert ldf.collect_schema() == {"json": dtype}
    assert_frame_equal(ldf, expected)


def test_json_decode_nested_struct() -> None:
    json = [
        '[{"key_1": "a"}]',
        '[{"key_1": "a2", "key_2": 2}]',
        '[{"key_1": "a3", "key_2": 3, "key_3": "c"}]',
    ]
    s = pl.Series("json_str", json)
    s_parsed = s.str.json_decode().rename("parsed_list_json")

    expected_dtype = pl.List(
        pl.Struct(
            [
                pl.Field("key_1", pl.String),
                pl.Field("key_2", pl.Int64),
                pl.Field("key_3", pl.String),
            ]
        )
    )
    assert s_parsed.dtype == expected_dtype

    key_1_values = s_parsed.to_frame().select(
        pl.col("parsed_list_json")
        .list.get(0)
        .struct.field("key_1")
        .alias("key_1_values")
    )
    expected_values = pl.Series("key_1_values", ["a", "a2", "a3"])
    assert_series_equal(key_1_values.get_column("key_1_values"), expected_values)


def test_json_decode_primitive_to_list_11053() -> None:
    df = pl.DataFrame(
        {
            "json": [
                '{"col1": ["123"], "col2": "123"}',
                '{"col1": ["xyz"], "col2": null}',
            ]
        }
    )
    schema = pl.Struct(
        {
            "col1": pl.List(pl.String),
            "col2": pl.List(pl.String),
        }
    )

    output = df.select(
        pl.col("json").str.json_decode(schema).alias("decoded_json")
    ).unnest("decoded_json")
    expected = pl.DataFrame({"col1": [["123"], ["xyz"]], "col2": [["123"], None]})
    assert_frame_equal(output, expected)


def test_json_decode_temporal_strings() -> None:
    df = pl.DataFrame(
        {
            "js": [
                '{"mkt": "AUD/USD", "value": 0.6402, "dtm": "2024-01-04 07:10:13",'
                ' "dt": "2024-01-04", "tm": "07:10:13"}',
                '{"mkt": "AUD/USD", "value": 0.6473, "dtm": "2025-02-05 08:11:14",'
                ' "dt": "2025-02-05", "tm": "08:11:14"}',
                '{"mkt": "AUD/USD", "value": 0.6078, "dtm": "2026-03-06 09:12:15",'
                ' "dt": "2026-03-06", "tm": "09:12:15"}',
                '{"mkt": "AUD/USD", "value": null, "dtm": null, "dt": null, "tm": null}',
            ]
        }
    )
    expected = pl.DataFrame(
        {
            "mkt": ["AUD/USD", "AUD/USD", "AUD/USD", "AUD/USD"],
            "value": [0.6402, 0.6473, 0.6078, None],
            "dtm": [
                datetime(2024, 1, 4, 7, 10, 13),
                datetime(2025, 2, 5, 8, 11, 14),
                datetime(2026, 3, 6, 9, 12, 15),
                None,
            ],
            "dt": [
                date(2024, 1, 4),
                date(2025, 2, 5),
                date(2026, 3, 6),
                None,
            ],
            "tm": [
                time(7, 10, 13),
                time(8, 11, 14),
                time(9, 12, 15),
                None,
            ],
        },
        schema={
            "mkt": pl.String,
            "value": pl.Float64,
            "dtm": pl.Datetime("us"),
            "dt": pl.Date,
            "tm": pl.Time,
        },
    )
    js_schema = pl.Struct(
        {
            "mkt": pl.String,
            "value": pl.Float64,
            "dtm": pl.Datetime("us"),
            "dt": pl.Date,
            "tm": pl.Time,
        }
    )
    res = df.select(pl.col("js").str.json_decode(dtype=js_schema))
    assert_frame_equal(res.unnest("js"), expected)


def test_json_decode_temporal_numeric() -> None:
    schema = pl.Struct({"dt": pl.Date, "tm": pl.Time})
    df = pl.DataFrame(
        {
            "js": [
                '{"dt": 19726, "tm": 25813000000000}',
                '{"dt": null, "tm": null}',
            ]
        }
    )
    out = df.select(pl.col("js").str.json_decode(dtype=schema)).unnest("js")
    expected = pl.DataFrame(
        {
            "dt": [date(2024, 1, 4), None],
            "tm": [time(7, 10, 13), None],
        },
        schema={"dt": pl.Date, "tm": pl.Time},
    )
    assert_frame_equal(out, expected)


def test_jsonpath_single() -> None:
    s = pl.Series(['{"a":"1"}', None, '{"a":2}', '{"a":2.1}', '{"a":true}'])
    expected = pl.Series(["1", None, "2", "2.1", "true"])
    assert_series_equal(s.str.json_path_match("$.a"), expected)


def test_json_path_match() -> None:
    df = pl.DataFrame(
        {
            "str": [
                '{"a":"1"}',
                None,
                '{"b":2}',
                '{"a":2.1, "b": "hello"}',
                '{"a":true}',
            ],
            "pat": ["$.a", "$.a", "$.b", "$.b", None],
        }
    )
    out = df.select(
        all_expr=pl.col("str").str.json_path_match(pl.col("pat")),
        str_expr=pl.col("str").str.json_path_match("$.a"),
        pat_expr=pl.lit('{"a": 1.1, "b": 10}').str.json_path_match(pl.col("pat")),
    )
    expected = pl.DataFrame(
        {
            "all_expr": ["1", None, "2", "hello", None],
            "str_expr": ["1", None, None, "2.1", "true"],
            "pat_expr": ["1.1", "1.1", "10", "10", None],
        }
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("op", "expected", "equal"),
    [
        (">", "B2", None),
        ("<", "A1", None),
        ("==", None, "C3"),
        ("!=", "A1", None),
        (">=", "B2", "C3"),
        ("<=", "A1", "C3"),
    ],
)
def test_json_path_match_field_comparison_31842(
    op: str, expected: str | None, equal: str | None
) -> None:
    s = pl.Series(
        [
            '{"items":[{"sku":"A1","price":10,"limit":12},'
            '{"sku":"B2","price":12,"limit":9}]}',
            '{"items":[{"sku":"C3","price":5,"limit":5}]}',
            None,
        ]
    )
    path = f"$.items[?(@.price {op} @.limit)].sku"
    assert_series_equal(s.str.json_path_match(path), pl.Series([expected, equal, None]))


def test_json_path_match_field_comparison_dynamic_31842() -> None:
    df = pl.DataFrame(
        {
            "json": [
                '[{"x":9},{"x":3,"y":3},{"x":4,"y":4}]',
                '[{"x":"a","y":"z"},{"x":"z","y":"a"}]',
                '[{"x":1},{"y":0}]',
                '[{"x":10},{"x":12}]',
            ],
            "path": [
                "$[?(@.x==@.y)].x",
                "$[?(@.x > @.y)].x",
                "$[?(@.x > @.y)].x",
                "$[?(@.x > 10)].x",
            ],
        }
    )
    result = df.select(pl.col("json").str.json_path_match(pl.col("path")))
    assert_frame_equal(result, pl.DataFrame({"json": ["3", "z", None, "12"]}))


def test_str_json_path_match_wrong_length() -> None:
    df = pl.DataFrame({"num": ["-10", "-1", "0"]})
    with pytest.raises((ShapeError, ComputeError)):
        df.select(pl.col("num").str.json_path_match(pl.Series(["a", "b"])))


def test_extract_regex() -> None:
    s = pl.Series(
        [
            "http://vote.com/ballon_dor?candidate=messi&ref=polars",
            "http://vote.com/ballon_dor?candidat=jorginho&ref=polars",
            "http://vote.com/ballon_dor?candidate=ronaldo&ref=polars",
        ]
    )
    expected = pl.Series(["messi", None, "ronaldo"])
    assert_series_equal(s.str.extract(r"candidate=(\w+)", 1), expected)


def test_extract() -> None:
    df = pl.DataFrame(
        {
            "s": ["aron123", "12butler", "charly*", "~david", None],
            "pat": [r"^([a-zA-Z]+)", r"^(\d+)", None, "^(da)", r"(.*)"],
        }
    )

    out = df.select(
        all_expr=pl.col("s").str.extract(pl.col("pat"), 1),
        str_expr=pl.col("s").str.extract("^([a-zA-Z]+)", 1),
        pat_expr=pl.lit("aron123").str.extract(pl.col("pat")),
    )
    expected = pl.DataFrame(
        {
            "all_expr": ["aron", "12", None, None, None],
            "str_expr": ["aron", None, "charly", None, None],
            "pat_expr": ["aron", None, None, None, "aron123"],
        }
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    "pattern",
    [
        r"https?://([^/]+)/.*$",
        r"^https?://(?P<host>[^/]+)/(p)?.*?$",
        r"(?s)https?://([^/]+)/.*$",
        r"^(a)|b.*$",
        r"(?:a*)?(a*)b.*$",
    ],
)
@pytest.mark.parametrize("group_index", [0, 1, 2, 3])
def test_extract_pattern_matching_to_end(pattern: str, group_index: int) -> None:
    values = [
        "http://a.com/x",
        "say http://b.org/y z",
        "http://c.net/p\nq",
        "a\nhttp://d.nl/x",
        "abc",
        None,
    ]
    df = pl.DataFrame({"s": values, "pattern": pattern})
    result = df.select(
        literal=pl.col("s").str.extract(pattern, group_index),
        # A pattern per row is matched as a whole.
        per_row=pl.col("s").str.extract(pl.col("pattern"), group_index),
    )
    assert_series_equal(result["literal"], result["per_row"], check_names=False)
    if group_index == 1 and pattern.startswith("http"):
        assert result["literal"].to_list() == [
            "a.com",
            "b.org",
            None,
            "d.nl",
            None,
            None,
        ]


def test_extract_binary() -> None:
    df = pl.DataFrame({"foo": ["aron", "butler", "charly", "david"]})
    out = df.filter(pl.col("foo").str.extract("^(a)", 1) == "a").to_series()
    assert out[0] == "aron"


def test_str_join_returns_scalar() -> None:
    df = pl.DataFrame(
        [pl.Series("val", ["A", "B", "C", "D"]), pl.Series("id", [1, 1, 2, 2])]
    )
    grouped = (
        df.group_by("id")
        .agg(pl.col("val").str.join(delimiter=",").alias("grouped"))
        .get_column("grouped")
    )
    assert grouped.dtype == pl.String


def test_contains() -> None:
    # test strict/non strict
    s_txt = pl.Series(["123", "456", "789"])
    assert (
        pl.Series([None, None, None]).cast(pl.Boolean).to_list()
        == s_txt.str.contains("(not_valid_regex", literal=False, strict=False).to_list()
    )
    with pytest.raises(ComputeError):
        s_txt.str.contains("(not_valid_regex", literal=False, strict=True)
    assert (
        pl.Series([True, False, False]).cast(pl.Boolean).to_list()
        == s_txt.str.contains("1", literal=False, strict=False).to_list()
    )

    df = pl.DataFrame(
        data=[(1, "some * * text"), (2, "(with) special\n * chars"), (3, "**etc...?$")],
        schema=["idx", "text"],
        orient="row",
    )
    for pattern, as_literal, expected in (
        (r"\* \*", False, [True, False, False]),
        (r"* *", True, [True, False, False]),
        (r"^\(", False, [False, True, False]),
        (r"^\(", True, [False, False, False]),
        (r"(", True, [False, True, False]),
        (r"e", False, [True, True, True]),
        (r"e", True, [True, True, True]),
        (r"^\S+$", False, [False, False, True]),
        (r"\?\$", False, [False, False, True]),
        (r"?$", True, [False, False, True]),
    ):
        # series
        assert (
            expected == df["text"].str.contains(pattern, literal=as_literal).to_list()
        )
        # frame select
        assert (
            expected
            == df.select(pl.col("text").str.contains(pattern, literal=as_literal))[
                "text"
            ].to_list()
        )
        # frame filter
        assert sum(expected) == len(
            df.filter(pl.col("text").str.contains(pattern, literal=as_literal))
        )


@pytest.mark.parametrize("literal", ["ab", "b", "aab", "aba", "é", "ab" * 7, ""])
def test_contains_literal_over_shared_buffer(literal: str) -> None:
    # Matches that start in one value and end in the next one, or that lie in a value
    # that was filtered out, do not count.
    parts = ["ab", "aab", "b" * 13, "a" * 13, "xé" * 8, "ab" * 9, "x" * 20, ""]
    values = [
        None if i % 11 == 0 else parts[i % 8] + parts[i // 8 % 8] for i in range(200)
    ]
    s = pl.Series(values)
    rows = pl.Series(range(200))
    for strings in [
        s,
        s.slice(7, 100),
        s.filter(rows % 3 == 0),
        s.gather(rows.reverse()),
        s.gather([5, 5, 5, 17, 17, 4]),
        pl.concat([s, s.reverse()], rechunk=False),
    ]:
        expected = [None if v is None else literal in v for v in strings]
        assert strings.str.contains(literal, literal=True).to_list() == expected
        assert strings.str.contains(literal).to_list() == expected
        binary = strings.cast(pl.Binary)
        assert binary.bin.contains(literal.encode()).to_list() == expected


def test_contains_literal_null_views() -> None:
    # A null may point outside of the buffers.
    values = [b"a" * 20, b"ab" * 10, b"b" * 20]
    offsets = [0, 20, 40]
    views = b"".join(
        struct.pack("<i4sii", 20, value[:4], 0, offset)
        for value, offset in zip(values, offsets, strict=True)
    )
    for null_view in [
        struct.pack("<i4sii", 20, b"abab", 7, 0),
        struct.pack("<i4sii", 1_000, b"abab", 0, 20),
    ]:
        arr = pa.Array.from_buffers(
            pa.string_view(),
            4,
            [
                pa.py_buffer(bytes([0b1101])),
                pa.py_buffer(views[:16] + null_view + views[16:]),
                pa.py_buffer(b"".join(values)),
            ],
        )
        s = cast("pl.Series", pl.from_arrow(arr))
        expected = [False, None, True, False]
        assert s.str.contains("ba", literal=True).to_list() == expected
        assert s.cast(pl.Binary).bin.contains(b"ba").to_list() == expected


def test_contains_literal_across_values() -> None:
    n = 100_000
    values = ["b" + "a" * (n - 1), "a" * 13, "a" * n]
    s = cast("pl.Series", pl.from_arrow(pa.array(values, type=pa.string())))
    assert s.str.contains("a" * n, literal=True).to_list() == [False, False, True]


def test_contains_dotall_literal_chain() -> None:
    s = pl.Series(["", "ab", "a\nb", "ba", "aXbXc", None])
    for pattern in [
        "(?s)a.*b",
        "(?s)^.*a.*b.*$",
        "(?s)^a.*b$",
        "a.*b",
        "(?s)a.*b.*c",
    ]:
        rx = re.compile(pattern)
        expected = [None if v is None else rx.search(v) is not None for v in s]
        assert s.str.contains(pattern).to_list() == expected


def test_contains_leading_trailing_repetitions() -> None:
    values = ["", "foo", "xfoo", "x\nfoo", "foo\nbar", "FOO", "xf", "é", None]
    patterns = [
        ".*foo",
        "foo.*",
        ".*foo.*",
        ".*foo.*bar",
        "a*foo",
        "(?:x)?foo",
        ".*?foo",
        ".*foo|bar.*",
        "^.*foo",
        "(?i).*FOO",
        "(?x) .* f o o",
        r".*\bfoo",
        ".+foo",
        "(.*)foo",
        ".*x(?:o{2}?)?f.*",
    ]
    s = pl.Series(values)
    for pattern in patterns:
        rx = re.compile(pattern)
        expected = [None if v is None else rx.search(v) is not None for v in values]
        assert s.str.contains(pattern).to_list() == expected
    # Python rejects flags that are not at the start.
    expected = [None if v is None else "foo" in v.lower() for v in values]
    assert s.str.contains(".*(?i)FOO").to_list() == expected
    s_lit = pl.Series(["xfoo", "x.*foo"])
    assert s_lit.str.contains(".*foo", literal=True).to_list() == [False, True]

    df = pl.DataFrame({"s": values}).join(pl.DataFrame({"pat": patterns}), how="cross")
    expected = [
        None if v is None else re.search(p, v) is not None for v, p in df.iter_rows()
    ]
    out = df.select(pl.col("s").str.contains(pl.col("pat"))).to_series()
    assert out.to_list() == expected


def test_contains_expr() -> None:
    df = pl.DataFrame(
        {
            "text": [
                "some text",
                "(with) special\n .* chars",
                "**etc...?$",
                None,
                "b",
                "invalid_regex",
            ],
            "pattern": [r"[me]", r".*", r"^\(", "a", None, "*"],
        }
    )

    assert df.select(
        pl.col("text")
        .str.contains(pl.col("pattern"), literal=False, strict=False)
        .alias("contains"),
        pl.col("text")
        .str.contains(pl.col("pattern"), literal=True)
        .alias("contains_lit"),
    ).to_dict(as_series=False) == {
        "contains": [True, True, False, None, None, None],
        "contains_lit": [False, True, False, None, None, False],
    }

    with pytest.raises(ComputeError):
        df.select(
            pl.col("text").str.contains(pl.col("pattern"), literal=False, strict=True)
        )


@pytest.mark.parametrize(
    ("pattern", "case_insensitive", "expected"),
    [
        (["me"], False, True),
        (["Me"], False, False),
        (["Me"], True, True),
        (pl.lit(pl.Series(["me", "they"])).implode(), False, True),
        (pl.lit(pl.Series(["Me", "they"])).implode(), False, False),
        (pl.lit(pl.Series(["Me", "they"])).implode(), True, True),
        (["me", "they"], False, True),
        (["Me", "they"], False, False),
        (["Me", "they"], True, True),
    ],
)
def test_contains_any(
    pattern: pl.Expr | list[str],
    case_insensitive: bool,
    expected: bool,
) -> None:
    df = pl.DataFrame({"text": ["Tell me what you want"]})
    # series
    assert (
        expected
        == df["text"]
        .str.contains_any(pattern, ascii_case_insensitive=case_insensitive)
        .item()
    )
    # expr
    assert (
        expected
        == df.select(
            pl.col("text").str.contains_any(
                pattern, ascii_case_insensitive=case_insensitive
            )
        )["text"].item()
    )
    # frame filter
    assert int(expected) == len(
        df.filter(
            pl.col("text").str.contains_any(
                pattern, ascii_case_insensitive=case_insensitive
            )
        )
    )


def test_contains_any_flat_dtype_invalid() -> None:
    df = pl.DataFrame({"text": ["Tell me what you want"]})
    msg = "`str.contains_any` with a flat string datatype is invalid. Use `implode` to wrap the string value into a list."
    with pytest.raises(InvalidOperationError, match=re.escape(msg)):
        df.select(pl.col("text").str.contains_any(pl.lit("me")))


def test_replace() -> None:
    df = pl.DataFrame(
        data=[(1, "* * text"), (2, "(with) special\n * chars **etc...?$")],
        schema=["idx", "text"],
        orient="row",
    )
    for pattern, replacement, as_literal, expected in (
        (r"\*", "-", False, ["- * text", "(with) special\n - chars **etc...?$"]),
        (r"*", "-", True, ["- * text", "(with) special\n - chars **etc...?$"]),
        (r"^\(", "[", False, ["* * text", "[with) special\n * chars **etc...?$"]),
        (r"^\(", "[", True, ["* * text", "(with) special\n * chars **etc...?$"]),
        (r"t$", "an", False, ["* * texan", "(with) special\n * chars **etc...?$"]),
        (r"t$", "an", True, ["* * text", "(with) special\n * chars **etc...?$"]),
        (r"(with) special", "$1", True, ["* * text", "$1\n * chars **etc...?$"]),
        (
            r"\((with)\) special",
            ":$1:",
            False,
            ["* * text", ":with:\n * chars **etc...?$"],
        ),
    ):
        # series
        assert (
            expected
            == df["text"]
            .str.replace(pattern, replacement, literal=as_literal)
            .to_list()
        )
        # expr
        assert (
            expected
            == df.select(
                pl.col("text").str.replace(pattern, replacement, literal=as_literal)
            )["text"].to_list()
        )

    assert pl.Series(["."]).str.replace(".", "$0", literal=True)[0] == "$0"
    assert pl.Series(["(.)(?)"]).str.replace(".", "$1", literal=True)[0] == "($1)(?)"


def test_replace_pattern_matching_to_end() -> None:
    s = pl.Series(
        ["http://a.com/x", "say http://b.org/y z", "http://c.net/p\nq", "abc", None]
    )
    assert s.str.replace(r"https?://([^/]+)/.*$", "$1").to_list() == [
        "a.com",
        "say b.org",
        "http://c.net/p\nq",
        "abc",
        None,
    ]
    assert s.str.replace(r"^https?://(?P<host>[^/]+)/.*?$", "[${host}]").to_list() == [
        "[a.com]",
        "say http://b.org/y z",
        "http://c.net/p\nq",
        "abc",
        None,
    ]
    assert s.str.replace(r"(?s)https?://([^/]+)/.*$", "<$0|$1>").to_list() == [
        "<http://a.com/x|a.com>",
        "say <http://b.org/y z|b.org>",
        "<http://c.net/p\nq|c.net>",
        "abc",
        None,
    ]
    assert pl.Series(["bTAIL"]).str.replace(r"^(a){0}(b).*$", "$2")[0] == "b"
    assert s.str.replace(r"^(a)|b.*$", "<$1>").to_list() == [
        "http://a.com/x",
        "say http://<>",
        "http://c.net/p\nq",
        "<a>bc",
        None,
    ]
    # Nested repetitions before the `.*$`.
    s = pl.Series(["b-x", "aab-x", "1b-x", "12b-x"])
    for pattern, expected in [
        (r"(?:a+)?(b).*$", ["<b>", "<b>", "1<b>", "12<b>"]),
        (r"(?:a*)?(a*)b.*$", ["<>", "<>", "1<>", "12<>"]),
        (r"(?:\d{2})?(\d*)b.*$", ["<>", "aa<>", "<1>", "<>"]),
    ]:
        assert s.str.replace(pattern, "<$1>").to_list() == expected
    s = pl.Series(["key: value", "key:value"])
    assert s.str.replace(r"^(\w+):(?:\s+)?(\w+).*$", "$2").to_list() == [
        "value",
        "value",
    ]


def test_replace_all() -> None:
    df = pl.DataFrame(
        data=[(1, "* * text"), (2, "(with) special\n * chars **etc...?$")],
        schema=["idx", "text"],
        orient="row",
    )
    for pattern, replacement, as_literal, expected in (
        (r"\*", "-", False, ["- - text", "(with) special\n - chars --etc...?$"]),
        (r"*", "-", True, ["- - text", "(with) special\n - chars --etc...?$"]),
        (r"\W", "", False, ["text", "withspecialcharsetc"]),
        (r".?$", "", True, ["* * text", "(with) special\n * chars **etc.."]),
        (
            r"(with) special",
            "$1",
            True,
            ["* * text", "$1\n * chars **etc...?$"],
        ),
        (
            r"\((with)\) special",
            ":$1:",
            False,
            ["* * text", ":with:\n * chars **etc...?$"],
        ),
        (
            r"(\b)[\w\s]{2,}(\b)",
            "$1(blah)$3",
            False,
            ["* * (blah)", "((blah)) (blah)\n * (blah) **(blah)...?$"],
        ),
    ):
        # series
        assert (
            expected
            == df["text"]
            .str.replace_all(pattern, replacement, literal=as_literal)
            .to_list()
        )
        # expr
        assert (
            expected
            == df.select(
                pl.col("text").str.replace_all(pattern, replacement, literal=as_literal)
            )["text"].to_list()
        )
        # invalid regex (but valid literal - requires "literal=True")
        with pytest.raises(ComputeError):
            df["text"].str.replace_all("*", "")

    assert (
        pl.Series([r"(.)(\?)(\?)"]).str.replace_all("\\?", "$0", literal=True)[0]
        == "(.)($0)($0)"
    )
    assert (
        pl.Series([r"(.)(\?)(\?)"]).str.replace_all("\\?", "$0", literal=False)[0]
        == "(.)(\\?)(\\?)"
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_replace_column_pattern(engine: EngineType) -> None:
    lf = pl.LazyFrame(
        {
            "s": ["abcab", "a1b2", None, "aaa", "a.b"],
            "p": ["ab", r"(\d)", "a", "b", "."],
            "v": ["X", "<$1>", "q", "z", "!"],
        }
    )
    out = lf.select(
        all_lit=pl.col("s").str.replace_all(pl.col("p"), pl.col("v"), literal=True),
        one_lit=pl.col("s").str.replace(pl.col("p"), pl.col("v"), literal=True),
        all_re=pl.col("s").str.replace_all(pl.col("p"), pl.col("v")),
        one_re=pl.col("s").str.replace(pl.col("p"), pl.col("v")),
        two=pl.col("s").str.replace(pl.col("p"), "_", literal=True, n=2),
        none=pl.col("s").str.replace(pl.col("p"), "_", n=0),
        bcast=pl.lit("abab").str.replace_all(pl.col("p"), "_", literal=True),
    ).collect(engine=engine)
    assert out.to_dict(as_series=False) == {
        "all_lit": ["XcX", "a1b2", None, "aaa", "a!b"],
        "one_lit": ["Xcab", "a1b2", None, "aaa", "a!b"],
        "all_re": ["XcX", "a<1>b<2>", None, "aaa", "!!!"],
        "one_re": ["Xcab", "a<1>b2", None, "aaa", "!.b"],
        "two": ["_c_", "a1b2", None, "aaa", "a_b"],
        "none": ["abcab", "a1b2", None, "aaa", "a.b"],
        "bcast": ["__", "abab", "_b_b", "a_a_", "abab"],
    }

    # The rules for a single pattern hold in every row.
    lf = pl.LazyFrame({"s": ["aa", "bb"], "p": ["a", None], "r": ["(a)", "(b)"]})
    with pytest.raises(ComputeError, match="pattern cannot be 'null'"):
        lf.select(pl.col("s").str.replace_all(pl.col("p"), "x")).collect(engine=engine)
    with pytest.raises(ComputeError, match="n > 1"):
        lf.select(pl.col("s").str.replace(pl.col("r"), "x", n=2)).collect(engine=engine)
    # A null value keeps the source without looking at the pattern.
    lf = pl.LazyFrame({"s": ["aa", "bb"], "p": ["[", "b"], "v": [None, "x"]})
    q = lf.select(pl.col("s").str.replace(pl.col("p"), pl.col("v")))
    assert q.collect(engine=engine)["s"].to_list() == ["aa", "xb"]


def test_replace_regex_zero_count() -> None:
    assert pl.Series(["aaa"]).str.replace("(a)", "b", n=0).to_list() == ["aaa"]


def test_replace_all_literal_no_captures() -> None:
    # When using literal = True, capture groups should be disabled

    # Single row code path in Rust
    df = pl.DataFrame({"text": ["I found <amt> yesterday."], "amt": ["$1"]})
    df = df.with_columns(
        pl.col("text")
        .str.replace_all("<amt>", pl.col("amt"), literal=True)
        .alias("text2")
    )
    assert df.get_column("text2")[0] == "I found $1 yesterday."

    # Multi-row code path in Rust
    df2 = pl.DataFrame(
        {
            "text": ["I found <amt> yesterday.", "I lost <amt> yesterday."],
            "amt": ["$1", "$2"],
        }
    )
    df2 = df2.with_columns(
        pl.col("text")
        .str.replace_all("<amt>", pl.col("amt"), literal=True)
        .alias("text2")
    )
    assert df2.get_column("text2")[0] == "I found $1 yesterday."
    assert df2.get_column("text2")[1] == "I lost $2 yesterday."


def test_replace_literal_no_captures() -> None:
    # When using literal = True, capture groups should be disabled

    # Single row code path in Rust
    df = pl.DataFrame({"text": ["I found <amt> yesterday."], "amt": ["$1"]})
    df = df.with_columns(
        pl.col("text").str.replace("<amt>", pl.col("amt"), literal=True).alias("text2")
    )
    assert df.get_column("text2")[0] == "I found $1 yesterday."

    # Multi-row code path in Rust
    # A string shorter than 32 chars,
    # and one longer than 32 chars to test both sub-paths
    df2 = pl.DataFrame(
        {
            "text": [
                "I found <amt> yesterday.",
                "I lost <amt> yesterday and this string is longer than 32 characters.",
            ],
            "amt": ["$1", "$2"],
        }
    )
    df2 = df2.with_columns(
        pl.col("text").str.replace("<amt>", pl.col("amt"), literal=True).alias("text2")
    )
    assert df2.get_column("text2")[0] == "I found $1 yesterday."
    assert (
        df2.get_column("text2")[1]
        == "I lost $2 yesterday and this string is longer than 32 characters."
    )


def test_replace_plain_pattern_expands_references() -> None:
    # A pattern without punctuation takes a faster path, which must give the same
    # result as the same pattern written as a regex.
    s = pl.Series(["abcb", None])
    for val in ["[$0]", "[${0}]", "[$$]", "[$1]", "[x]"]:
        assert_series_equal(s.str.replace("b", val), s.str.replace("(?:b)", val))
        assert_series_equal(
            s.str.replace_all("b", val), s.str.replace_all("(?:b)", val)
        )
    assert s.str.replace("b", "[$0]").to_list() == ["a[b]cb", None]
    assert s.str.replace("b", "[$0]", n=2).to_list() == ["a[b]c[b]", None]
    assert s.str.replace("b", "[$0]", literal=True).to_list() == ["a[$0]cb", None]


def test_replace_expressions() -> None:
    df = pl.DataFrame({"foo": ["123 bla 45 asd", "xyz 678 910t"], "value": ["A", "B"]})
    out = df.select([pl.col("foo").str.replace(pl.col("foo").first(), pl.col("value"))])
    assert out.to_dict(as_series=False) == {"foo": ["A", "xyz 678 910t"]}
    out = df.select([pl.col("foo").str.replace(pl.col("foo").last(), "value")])
    assert out.to_dict(as_series=False) == {"foo": ["123 bla 45 asd", "value"]}

    df = pl.DataFrame(
        {"foo": ["1 bla 45 asd", "xyz 6t"], "pat": [r"\d", r"\W"], "value": ["A", "B"]}
    )
    out = df.select([pl.col("foo").str.replace_all(pl.col("pat").first(), "value")])
    assert out.to_dict(as_series=False) == {
        "foo": ["value bla valuevalue asd", "xyz valuet"]
    }


@pytest.mark.parametrize(
    ("pattern", "replacement", "case_insensitive", "leftmost", "expected"),
    [
        (["say"], [""], False, False, "Tell me what you want"),
        (["me"], ["them"], False, False, "Tell them what you want"),
        (["who"], ["them"], False, False, "Tell me what you want"),
        (["me", "you"], ["it"], False, False, "Tell it what it want"),
        (["Me", "you"], ["it"], False, False, "Tell me what it want"),
        (["me", "you"], ["you", "me"], False, False, "Tell you what me want"),
        (["me", "You", "them"], ["it"], False, False, "Tell it what you want"),
        (["Me", "you"], ["it"], True, False, "Tell it what it want"),
        (["me", "YOU"], ["you", "me"], True, False, "Tell you what me want"),
        (
            pl.lit(pl.Series(["me", "YOU"])).implode(),
            ["you", "me"],
            False,
            False,
            "Tell you what you want",
        ),
        (
            pl.lit(pl.Series(["me", "YOU"])).implode(),
            ["you", "me"],
            True,
            False,
            "Tell you what me want",
        ),
        (
            ["Tell me", "Tell"],
            ["Don't tell", "Text"],
            False,
            False,
            "Text me what you want",
        ),
        (
            ["Tell me", "Tell"],
            ["Don't tell me", "Text"],
            False,
            True,
            "Don't tell me what you want",
        ),
    ],
)
def test_replace_many(
    pattern: pl.Expr | list[str],
    replacement: list[str],
    case_insensitive: bool,
    leftmost: bool,
    expected: str,
) -> None:
    df = pl.DataFrame({"text": ["Tell me what you want"]})
    # series
    val = (
        df["text"]
        .str.replace_many(
            pattern,
            replacement,
            ascii_case_insensitive=case_insensitive,
            leftmost=leftmost,
        )
        .item()
    )
    assert expected == val, val
    # expr
    val = df.select(
        pl.col("text").str.replace_many(
            pattern,
            replacement,
            ascii_case_insensitive=case_insensitive,
            leftmost=leftmost,
        )
    ).item()
    assert expected == val, val


def test_replace_many_flat_dtype_invalid() -> None:
    df = pl.DataFrame({"text": ["Tell me what you want"]})
    msg = "`str.replace_many` with a flat str datatype as pattern is invalid. Use `implode` to wrap the string value into a list."
    with pytest.raises(InvalidOperationError, match=re.escape(msg)):
        df.select(pl.col("text").str.replace_many(pl.lit("me"), ["it"]))
    msg = "`str.replace_many` with a flat str datatype as replacement is invalid. Use `implode` to wrap the string value into a list."
    with pytest.raises(InvalidOperationError, match=re.escape(msg)):
        df.select(pl.col("text").str.replace_many(["me", "they"], pl.lit("it")))


def test_replace_many_groupby() -> None:
    df = pl.DataFrame(
        {
            "x": ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
            "g": [0, 0, 0, 1, 1, 1, 2, 2, 2],
        }
    )
    out = df.group_by("g").agg(
        pl.col.x.str.replace_many(pl.col.x.head(2).implode(), [""])
    )
    expected = pl.DataFrame(
        {
            "g": [0, 1, 2],
            "x": [["", "", "c"], ["", "", "f"], ["", "", "i"]],
        }
    )
    assert_frame_equal(out, expected, check_row_order=False)


@pytest.mark.parametrize(
    ("mapping", "case_insensitive", "expected"),
    [
        ({}, False, "Tell me what you want"),
        ({"me": "them"}, False, "Tell them what you want"),
        ({"who": "them"}, False, "Tell me what you want"),
        ({"me": "it", "you": "it"}, False, "Tell it what it want"),
        ({"Me": "it", "you": "it"}, False, "Tell me what it want"),
        ({"me": "you", "you": "me"}, False, "Tell you what me want"),
        ({}, True, "Tell me what you want"),
        ({"Me": "it", "you": "it"}, True, "Tell it what it want"),
        ({"me": "you", "YOU": "me"}, True, "Tell you what me want"),
    ],
)
def test_replace_many_mapping(
    mapping: dict[str, str],
    case_insensitive: bool,
    expected: str,
) -> None:
    df = pl.DataFrame({"text": ["Tell me what you want"]})
    # series
    assert (
        expected
        == df["text"]
        .str.replace_many(mapping, ascii_case_insensitive=case_insensitive)
        .item()
    )
    # expr
    assert (
        expected
        == df.select(
            pl.col("text").str.replace_many(
                mapping,
                ascii_case_insensitive=case_insensitive,
            )
        ).item()
    )


def test_replace_many_invalid_inputs() -> None:
    df = pl.DataFrame({"text": ["Tell me what you want"]})

    # Ensure a string as the first argument is parsed as a column name.
    with pytest.raises(ColumnNotFoundError, match="me"):
        df.select(pl.col("text").str.replace_many("me", "you"))

    with pytest.raises(InvalidOperationError):
        df.select(pl.col("text").str.replace_many(1, 2))

    with pytest.raises(InvalidOperationError):
        df.select(pl.col("text").str.replace_many([1], [2]))

    with pytest.raises(InvalidOperationError):
        df.select(pl.col("text").str.replace_many(["me"], None))

    with pytest.raises(TypeError):
        df.select(pl.col("text").str.replace_many(["me"]))

    with pytest.raises(
        ShapeError,
        match="expected the same amount of patterns as replacement strings",
    ):
        df.select(pl.col("text").str.replace_many(["a"], ["b", "c"]))

    s = df.to_series()

    with pytest.raises(ColumnNotFoundError, match="me"):
        s.str.replace_many("me", "you")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        df.select(pl.col("text").str.replace_many(["me"]))

    with pytest.raises(
        ShapeError,
        match="expected the same amount of patterns as replacement strings",
    ):
        s.str.replace_many(["a"], ["b", "c"])


def test_extract_all_count() -> None:
    df = pl.DataFrame({"foo": ["123 bla 45 asd", "xaz 678 910t", "boo", None]})
    assert (
        df.select(
            pl.col("foo").str.extract_all(r"a").alias("extract"),
            pl.col("foo").str.count_matches(r"a").alias("count"),
        ).to_dict(as_series=False)
    ) == {"extract": [["a", "a"], ["a"], [], None], "count": [2, 1, 0, None]}

    assert df["foo"].str.extract_all(r"a").dtype == pl.List
    assert df["foo"].str.count_matches(r"a").dtype == pl.UInt32


def test_count_matches_many() -> None:
    df = pl.DataFrame(
        {
            "foo": ["123 bla 45 asd", "xyz 678 910t", None, "boo"],
            "bar": [r"\d", r"[a-z]", r"\d", None],
        }
    )
    assert (
        df.select(
            pl.col("foo").str.count_matches(pl.col("bar")).alias("count")
        ).to_dict(as_series=False)
    ) == {"count": [5, 4, None, None]}

    assert df["foo"].str.count_matches(df["bar"]).dtype == pl.UInt32

    # Test broadcast.
    broad = df.select(
        pl.col("foo").str.count_matches(pl.col("bar").first()).alias("count"),
        pl.col("foo").str.count_matches(pl.col("bar").last()).alias("count_null"),
    )
    assert broad.to_dict(as_series=False) == {
        "count": [5, 6, None, 0],
        "count_null": [None, None, None, None],
    }
    assert broad.schema == {"count": pl.UInt32, "count_null": pl.UInt32}


def test_extract_all_many() -> None:
    df = pl.DataFrame(
        {
            "foo": ["ab", "abc", "abcd", "foo", None, "boo"],
            "re": ["a", "bc", "a.c", "a", "a", None],
        }
    )
    assert df["foo"].str.extract_all(df["re"]).to_list() == [
        ["a"],
        ["bc"],
        ["abc"],
        [],
        None,
        None,
    ]

    # Test broadcast.
    broad = df.select(
        pl.col("foo").str.extract_all(pl.col("re").first()).alias("a"),
        pl.col("foo").str.extract_all(pl.col("re").last()).alias("null"),
    )
    assert broad.to_dict(as_series=False) == {
        "a": [["a"], ["a"], ["a"], [], None, []],
        "null": [None] * 6,
    }
    assert broad.schema == {"a": pl.List(pl.String), "null": pl.List(pl.String)}


@pytest.mark.may_fail_cloud  # reason: zero-field struct
def test_extract_groups_empty() -> None:
    df = pl.DataFrame({"iso_code": ["ISO 80000-1:2009", "ISO/IEC/IEEE 29148:2018"]})

    assert df.select(pl.col("iso_code").str.extract_groups("")).to_dict(
        as_series=False
    ) == {"iso_code": [{}, {}]}

    q = df.lazy().select(pl.col("iso_code").str.extract_groups(""))
    assert q.collect_schema() == q.collect().schema


def test_extract_groups() -> None:
    def _named_groups_builder(pattern: str, groups: dict[str, str]) -> str:
        return pattern.format(
            **{name: f"(?<{name}>{value})" for name, value in groups.items()}
        )

    expected = {
        "authority": ["ISO", "ISO/IEC/IEEE"],
        "spec_num": ["80000", "29148"],
        "part_num": ["1", None],
        "revision_year": ["2009", "2018"],
    }

    pattern = _named_groups_builder(
        r"{authority}\s{spec_num}(?:-{part_num})?(?::{revision_year})",
        {
            "authority": r"^ISO(?:/[A-Z]+)*",
            "spec_num": r"\d+",
            "part_num": r"\d+",
            "revision_year": r"\d{4}",
        },
    )

    df = pl.DataFrame({"iso_code": ["ISO 80000-1:2009", "ISO/IEC/IEEE 29148:2018"]})

    assert (
        df.select(pl.col("iso_code").str.extract_groups(pattern))
        .unnest("iso_code")
        .to_dict(as_series=False)
        == expected
    )

    assert df.select(
        pl.col("iso_code").str.extract_groups(r"\A(ISO\S*).*?(\d+)")
    ).to_dict(as_series=False) == {
        "iso_code": [{"1": "ISO", "2": "80000"}, {"1": "ISO/IEC/IEEE", "2": "29148"}]
    }

    assert df.select(
        pl.col("iso_code").str.extract_groups(r"\A(ISO\S*).*?(?<year>\d+)\z")
    ).to_dict(as_series=False) == {
        "iso_code": [
            {"1": "ISO", "year": "2009"},
            {"1": "ISO/IEC/IEEE", "year": "2018"},
        ]
    }

    assert pl.select(
        pl.lit(r"foobar").str.extract_groups(r"(?<foo>.{3})|(?<bar>...)")
    ).to_dict(as_series=False) == {"literal": [{"foo": "foo", "bar": None}]}


def test_starts_ends_with() -> None:
    df = pl.DataFrame(
        {
            "a": ["hamburger_with_tomatoes", "nuts", "lollypop", None],
            "sub": ["ham", "ts", None, "anything"],
        }
    )

    assert df.select(
        pl.col("a").str.ends_with("pop").alias("ends_pop"),
        pl.col("a").str.ends_with(pl.lit(None)).alias("ends_None"),
        pl.col("a").str.ends_with(pl.col("sub")).alias("ends_sub"),
        pl.col("a").str.starts_with("ham").alias("starts_ham"),
        pl.col("a").str.starts_with(pl.lit(None)).alias("starts_None"),
        pl.col("a").str.starts_with(pl.col("sub")).alias("starts_sub"),
    ).to_dict(as_series=False) == {
        "ends_pop": [False, False, True, None],
        "ends_None": [None, None, None, None],
        "ends_sub": [False, True, None, None],
        "starts_ham": [True, False, False, None],
        "starts_None": [None, None, None, None],
        "starts_sub": [True, False, None, None],
    }


def test_json_path_match_type_4905() -> None:
    df = pl.DataFrame({"json_val": ['{"a":"hello"}', None, '{"a":"world"}']})
    assert df.filter(
        pl.col("json_val").str.json_path_match("$.a").is_in(["hello"])
    ).to_dict(as_series=False) == {"json_val": ['{"a":"hello"}']}


def test_decode_strict() -> None:
    df = pl.DataFrame(
        {"strings": ["0IbQvTc3", "0J%2FQldCf0JA%3D", "0J%2FRgNC%2B0YHRgtC%2B"]}
    )
    result = df.select(pl.col("strings").str.decode("base64", strict=False))
    expected = {"strings": [b"\xd0\x86\xd0\xbd77", None, None]}
    assert result.to_dict(as_series=False) == expected

    with pytest.raises(ComputeError):
        df.select(pl.col("strings").str.decode("base64", strict=True))


def test_split() -> None:
    df = pl.DataFrame({"x": ["a_a", None, "b", "c_c_c", ""]})
    out = df.select([pl.col("x").str.split("_")])

    expected = pl.DataFrame(
        [
            {"x": ["a", "a"]},
            {"x": None},
            {"x": ["b"]},
            {"x": ["c", "c", "c"]},
            {"x": [""]},
        ]
    )

    assert_frame_equal(out, expected)
    assert_frame_equal(df["x"].str.split("_").to_frame(), expected)

    out = df.select([pl.col("x").str.split("_", inclusive=True)])

    expected = pl.DataFrame(
        [
            {"x": ["a_", "a"]},
            {"x": None},
            {"x": ["b"]},
            {"x": ["c_", "c_", "c"]},
            {"x": []},
        ]
    )

    assert_frame_equal(out, expected)
    assert_frame_equal(df["x"].str.split("_", inclusive=True).to_frame(), expected)

    out = df.select([pl.col("x").str.split("")])

    expected = pl.DataFrame(
        [
            {"x": ["a", "_", "a"]},
            {"x": None},
            {"x": ["b"]},
            {"x": ["c", "_", "c", "_", "c"]},
            {"x": []},
        ]
    )

    assert_frame_equal(out, expected)
    assert_frame_equal(df["x"].str.split("").to_frame(), expected)

    out = df.select([pl.col("x").str.split("", inclusive=True)])

    expected = pl.DataFrame(
        [
            {"x": ["a", "_", "a"]},
            {"x": None},
            {"x": ["b"]},
            {"x": ["c", "_", "c", "_", "c"]},
            {"x": []},
        ]
    )

    assert_frame_equal(out, expected)
    assert_frame_equal(df["x"].str.split("", inclusive=True).to_frame(), expected)

    plan = (
        df.lazy()
        .select(
            a=pl.col("x").str.split(" ", inclusive=False),
            b=pl.col("x").str.split_exact(" ", 1, inclusive=False),
        )
        .explain()
    )

    assert "str.split(" in plan
    assert "str.split_exact(" in plan

    plan = (
        df.lazy()
        .select(
            a=pl.col("x").str.split(" ", inclusive=True),
            b=pl.col("x").str.split_exact(" ", 1, inclusive=True),
        )
        .explain()
    )

    assert "str.split_inclusive(" in plan
    assert "str.split_exact_inclusive(" in plan


def test_split_expr() -> None:
    df = pl.DataFrame(
        {
            "x": ["a_a", None, "b", "c*c*c", "dddd", ""],
            "by": ["_", "#", "^", "*", "", ""],
        }
    )
    out = df.select([pl.col("x").str.split(pl.col("by"))])
    expected = pl.DataFrame(
        [
            {"x": ["a", "a"]},
            {"x": None},
            {"x": ["b"]},
            {"x": ["c", "c", "c"]},
            {"x": ["d", "d", "d", "d"]},
            {"x": []},
        ]
    )
    assert_frame_equal(out, expected)

    out = df.select([pl.col("x").str.split(pl.col("by"), inclusive=True)])
    expected = pl.DataFrame(
        [
            {"x": ["a_", "a"]},
            {"x": None},
            {"x": ["b"]},
            {"x": ["c*", "c*", "c"]},
            {"x": ["d", "d", "d", "d"]},
            {"x": []},
        ]
    )
    assert_frame_equal(out, expected)


def test_split_exact() -> None:
    df = pl.DataFrame({"x": ["a_a", None, "b", "c_c", ""]})
    out = df.select([pl.col("x").str.split_exact("_", 2, inclusive=False)]).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", ""],
            "field_1": ["a", None, None, "c", None],
            "field_2": pl.Series([None, None, None, None, None], dtype=pl.String),
        }
    )

    assert_frame_equal(out, expected)
    out2 = df["x"].str.split_exact("_", 2, inclusive=False).to_frame().unnest("x")
    assert_frame_equal(out2, expected)

    out = df.select([pl.col("x").str.split_exact("_", 1, inclusive=True)]).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a_", None, "b", "c_", None],
            "field_1": ["a", None, None, "c", None],
        }
    )
    assert_frame_equal(out, expected)
    assert df["x"].str.split_exact("_", 1).dtype == pl.Struct
    assert df["x"].str.split_exact("_", 1, inclusive=False).dtype == pl.Struct

    out = df.select([pl.col("x").str.split_exact("", 1)]).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", None],
            "field_1": ["_", None, None, "_", None],
        }
    )
    assert_frame_equal(out, expected)

    out = df.select([pl.col("x").str.split_exact("", 1, inclusive=True)]).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", None],
            "field_1": ["_", None, None, "_", None],
        }
    )
    assert_frame_equal(out, expected)


def test_split_exact_expr() -> None:
    df = pl.DataFrame(
        {
            "x": ["a_a", None, "b", "c^c^c", "d#d", "eeee", ""],
            "by": ["_", "&", "$", "^", None, "", ""],
        }
    )

    out = df.select(
        pl.col("x").str.split_exact(pl.col("by"), 2, inclusive=False)
    ).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", None, "e", None],
            "field_1": ["a", None, None, "c", None, "e", None],
            "field_2": pl.Series(
                [None, None, None, "c", None, "e", None], dtype=pl.String
            ),
        }
    )

    assert_frame_equal(out, expected)

    out2 = df.select(
        pl.col("x").str.split_exact(pl.col("by"), 2, inclusive=True)
    ).unnest("x")

    expected2 = pl.DataFrame(
        {
            "field_0": ["a_", None, "b", "c^", None, "e", None],
            "field_1": ["a", None, None, "c^", None, "e", None],
            "field_2": pl.Series(
                [None, None, None, "c", None, "e", None], dtype=pl.String
            ),
        }
    )
    assert_frame_equal(out2, expected2)


def test_splitn() -> None:
    df = pl.DataFrame({"x": ["a_a", None, "b", "c_c_c", ""]})
    out = df.select([pl.col("x").str.splitn("_", 2)]).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", ""],
            "field_1": ["a", None, None, "c_c", None],
        }
    )

    assert_frame_equal(out, expected)
    assert_frame_equal(df["x"].str.splitn("_", 2).to_frame().unnest("x"), expected)

    out = df.select([pl.col("x").str.splitn("", 2)]).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", None],
            "field_1": ["_a", None, None, "_c_c", None],
        }
    )

    assert_frame_equal(out, expected)
    assert_frame_equal(df["x"].str.splitn("", 2).to_frame().unnest("x"), expected)


def test_splitn_expr() -> None:
    df = pl.DataFrame(
        {
            "x": ["a_a", None, "b", "c^c^c", "d#d", "eeee", ""],
            "by": ["_", "&", "$", "^", None, "", ""],
        }
    )

    out = df.select(pl.col("x").str.splitn(pl.col("by"), 2)).unnest("x")

    expected = pl.DataFrame(
        {
            "field_0": ["a", None, "b", "c", None, "e", None],
            "field_1": ["a", None, None, "c^c", None, "eee", None],
        }
    )

    assert_frame_equal(out, expected)


def test_titlecase() -> None:
    df = pl.DataFrame(
        {
            "quotes": [
                "'e.t. phone home'",
                "you talkin' to me?",
                "i feel the need--the need for speed",
                "to infinity,and BEYOND!",
                "say 'what' again!i dare you - I\u00a0double-dare you!",
                "What.we.got.here... is#failure#to#communicate",
                "welcome to my world",
                "double  space",
                "and\ta\t tab",
                "by jean-paul sartre, 'esq'",
                "SOMETIMES/life/gives/you/a/2nd/chance",
                "İstanbul",
                "İSTANBUL",
                "ΟΔΟΣ ΣΟΦΙΑΣ",
                "straße ßa",
                "ǆungla ǈ",
                "ﬁne ﬂow",
                "ᾳ ᾀa",
            ]
        }
    )

    with pytest.warns(PolarsInefficientMapWarning):
        assert_frame_equal(
            df.select(pl.col("quotes").str.to_titlecase()),
            df.select(pl.col("quotes").map_elements(lambda s: s.title())),
        )


def test_string_replace_with_nulls_10124() -> None:
    df = pl.DataFrame({"col1": ["S", "S", "S", None, "S", "S", "S", "S"]})

    assert df.select(
        pl.col("col1"),
        pl.col("col1").str.replace("S", "O", n=1).alias("n_1"),
        pl.col("col1").str.replace("S", "O", n=3).alias("n_3"),
    ).to_dict(as_series=False) == {
        "col1": ["S", "S", "S", None, "S", "S", "S", "S"],
        "n_1": ["O", "O", "O", None, "O", "O", "O", "O"],
        "n_3": ["O", "O", "O", None, "O", "O", "O", "O"],
    }


def test_string_extract_groups_lazy_schema_10305() -> None:
    df = pl.LazyFrame(
        data={
            "url": [
                "http://vote.com/ballon_dor?candidate=messi&ref=python",
                "http://vote.com/ballon_dor?candidate=weghorst&ref=polars",
                "http://vote.com/ballon_dor?error=404&ref=rust",
            ]
        }
    )
    pattern = r"candidate=(?<candidate>\w+)&ref=(?<ref>\w+)"
    df = df.select(captures=pl.col("url").str.extract_groups(pattern)).unnest(
        "captures"
    )

    assert df.collect_schema() == {"candidate": pl.String, "ref": pl.String}


def test_string_reverse() -> None:
    df = pl.DataFrame(
        {
            "text": [None, "foo", "bar", "i like pizza&#", None, "man\u0303ana"],
        }
    )
    expected = pl.DataFrame(
        [
            pl.Series(
                "text",
                [None, "oof", "rab", "#&azzip ekil i", None, "anan\u0303am"],
                dtype=pl.String,
            ),
        ]
    )

    result = df.select(pl.col("text").str.reverse())
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("dtype", [pl.Int8, pl.UInt16, pl.Int32, pl.Int64, pl.UInt64])
def test_string_from_code_point(dtype: pl.DataType) -> None:
    s = pl.Series("n", [65, None, 97, 0, 127], dtype=dtype)
    expected = pl.Series("n", ["A", None, "a", "\x00", "\x7f"])
    assert_series_equal(s.str.from_code_point(), expected)
    for engine in ("in-memory", "streaming"):
        out = s.to_frame().lazy().select(pl.col("n").str.from_code_point())
        assert_series_equal(out.collect(engine=engine).to_series(), expected)


def test_string_from_code_point_unicode() -> None:
    s = pl.Series([233, 8364, 128512, 0x10FFFF])
    assert s.str.from_code_point().to_list() == ["é", "€", "😀", "\U0010ffff"]
    assert pl.Series([], dtype=pl.Int64).str.from_code_point().dtype == pl.String
    assert pl.Series([None, None]).str.from_code_point().to_list() == [None, None]


def test_string_to_code_point() -> None:
    s = pl.Series("s", ["A", "é", "€uro", "😀", "", None])
    expected = pl.Series("s", [65, 233, 8364, 128512, None, None], dtype=pl.UInt32)
    assert_series_equal(s.str.to_code_point(), expected)
    for engine in ("in-memory", "streaming"):
        out = s.to_frame().lazy().select(pl.col("s").str.to_code_point())
        assert_series_equal(out.collect(engine=engine).to_series(), expected)
    assert pl.Series([None, None]).str.to_code_point().dtype == pl.UInt32
    first = ["A", "é", "€", "😀", None, None]
    assert s.str.to_code_point().str.from_code_point().to_list() == first


@pytest.mark.parametrize("value", [-1, 0x110000, 0xD800, 0xDFFF])
def test_string_from_code_point_invalid(value: int) -> None:
    with pytest.raises(ComputeError, match=f"invalid Unicode code point: {value}"):
        pl.Series([65, value]).str.from_code_point()


def test_string_from_code_point_beyond_int64() -> None:
    s = pl.Series([65, None, 2**63], dtype=pl.UInt64)
    with pytest.raises(ComputeError, match=f"invalid Unicode code point: {2**63}"):
        s.str.from_code_point()


def test_string_from_code_point_non_integer() -> None:
    for s in (pl.Series([65.0]), pl.Series(["65"]), pl.Series([True])):
        with pytest.raises(
            InvalidOperationError, match="expected an integer code point"
        ):
            s.str.from_code_point()


@pytest.mark.parametrize(
    ("data", "expected_data"),
    [
        (["", None, "a"], ["", None, "b"]),
        ([None, None, "a"], [None, None, "b"]),
        (["", "", ""], ["", "", ""]),
        ([None, None, None], [None, None, None]),
        (["a", "", None], ["b", "", None]),
    ],
)
def test_replace_lit_n_char_13385(
    data: list[str | None], expected_data: list[str | None]
) -> None:
    s = pl.Series(data, dtype=pl.String)
    res = s.str.replace("a", "b", literal=True)
    expected_s = pl.Series(expected_data, dtype=pl.String)
    assert_series_equal(res, expected_s)


def test_find_many_raises() -> None:
    df = pl.DataFrame({"values": ["discontent", "foobar"]})
    patterns = ["winter", "disco", "onte", "discontent"]
    with pytest.raises(
        ValueError, match="can not match overlapping patterns when leftmost == True"
    ):
        df.select(
            pl.col("values").str.find_many(patterns, leftmost=True, overlapping=True)
        )


def test_extract_many_raises() -> None:
    df = pl.DataFrame({"values": ["discontent", "foobar"]})
    patterns = ["winter", "disco", "onte", "discontent"]
    with pytest.raises(
        ValueError, match="can not match overlapping patterns when leftmost == True"
    ):
        df.select(
            pl.col("values").str.extract_many(patterns, leftmost=True, overlapping=True)
        )


def test_extract_many() -> None:
    df = pl.DataFrame({"values": ["discontent", "foobar"]})
    patterns = ["winter", "disco", "onte", "discontent"]
    assert df.with_columns(
        pl.col("values").str.extract_many(patterns, overlapping=False).alias("matches"),
        pl.col("values")
        .str.extract_many(patterns, overlapping=True)
        .alias("matches_overlapping"),
    ).to_dict(as_series=False) == {
        "values": ["discontent", "foobar"],
        "matches": [["disco"], []],
        "matches_overlapping": [["disco", "onte", "discontent"], []],
    }

    # many patterns
    df = pl.DataFrame(
        {
            "values": ["discontent", "rhapsody"],
            "patterns": [
                ["winter", "disco", "onte", "discontent"],
                ["rhap", "ody", "coalesce"],
            ],
        }
    )

    # extract_many
    assert df.select(pl.col("values").str.extract_many("patterns")).to_dict(
        as_series=False
    ) == {"values": [["disco"], ["rhap", "ody"]]}

    # find_many
    f1 = df.select(pl.col("values").str.find_many("patterns"))
    f2 = df["values"].str.find_many(df["patterns"])

    assert_series_equal(f1["values"], f2)
    assert f2.to_list() == [[0], [0, 5]]


def test_str_find_many_char_offsets() -> None:
    def find_many(values: list[str | None], patterns: Any, **kwargs: Any) -> pl.Series:
        return pl.Series("s", values).str.find_many(patterns, **kwargs)

    def expected(values: list[list[int] | None]) -> pl.Series:
        return pl.Series("s", values, dtype=pl.List(pl.UInt32))

    assert_series_equal(
        find_many(["héllo wörld", None], ["l", "ö"]), expected([[2, 3, 7, 9], None])
    )
    assert_series_equal(find_many(["𝕋a𝕋a"], ["a"]), expected([[1, 3]]))  # noqa: RUF001
    patterns = ["winter", "dïsco", "onte", "dïscontent"]
    assert_series_equal(find_many(["dïscontent"], patterns), expected([[0]]))
    assert_series_equal(
        find_many(["dïscontent"], patterns, overlapping=True), expected([[0, 4, 0]])
    )
    assert_series_equal(find_many(["héllo"], [""]), expected([[0, 1, 2, 3, 4, 5]]))
    assert_series_equal(
        find_many(["héllo"], ["L"], ascii_case_insensitive=True), expected([[2, 3]])
    )

    df = pl.DataFrame(
        {
            "s": ["héllo wörld", "𝕋a𝕋a", "dïscontent", None],  # noqa: RUF001
            "p": [["ö"], ["a", "𝕋"], None, ["a"]],  # noqa: RUF001
        }
    )
    out = df.select(
        per_row=pl.col("s").str.find_many(pl.col("p")),
        broadcast=pl.lit("héllo wörld").str.find_many(pl.col("p")),
    )
    expected_df = pl.DataFrame(
        {
            "per_row": [[7], [0, 1, 2, 3], None, None],
            "broadcast": [[7], [], None, []],
        },
        schema={"per_row": pl.List(pl.UInt32), "broadcast": pl.List(pl.UInt32)},
    )
    assert_frame_equal(out, expected_df)


def test_json_decode_raise_on_data_type_mismatch_13061() -> None:
    assert_series_equal(
        pl.Series(["null", "null"]).str.json_decode(infer_schema_length=1),
        pl.Series([None, None]),
    )

    with pytest.raises(ComputeError):
        pl.Series(["null", "1"]).str.json_decode(infer_schema_length=1)

    assert_series_equal(
        pl.Series(["null", "1"]).str.json_decode(infer_schema_length=2),
        pl.Series([None, 1]),
    )


def test_json_decode_struct_schema() -> None:
    with pytest.raises(ComputeError, match="extra field in struct data: b"):
        pl.Series([r'{"a": 1}', r'{"a": 2, "b": 2}']).str.json_decode(
            infer_schema_length=1
        )

    assert_series_equal(
        pl.Series([r'{"a": 1}', r'{"a": 2, "b": 2}']).str.json_decode(
            infer_schema_length=2
        ),
        pl.Series([{"a": 1, "b": None}, {"a": 2, "b": 2}]),
    )

    # If the schema was explicitly given, then we ignore extra fields.
    # TODO: There should be a `columns=` parameter to this.
    assert_series_equal(
        pl.Series([r'{"a": 1}', r'{"a": 2, "b": 2}']).str.json_decode(
            dtype=pl.Struct({"a": pl.Int64})
        ),
        pl.Series([{"a": 1}, {"a": 2}]),
    )


def test_escape_regex() -> None:
    df = pl.DataFrame({"text": ["abc", "def", None, "abc(\\w+)"]})
    result_df = df.with_columns(pl.col("text").str.escape_regex().alias("escaped"))
    expected_df = pl.DataFrame(
        {
            "text": ["abc", "def", None, "abc(\\w+)"],
            "escaped": ["abc", "def", None, "abc\\(\\\\w\\+\\)"],
        }
    )

    assert_frame_equal(result_df, expected_df)
    assert_series_equal(result_df["escaped"], expected_df["escaped"])


@pytest.mark.parametrize(
    ("form", "expected_data"),
    [
        ("NFC", ["01²", "ＫＡＤＯＫＡＷＡ"]),  # noqa: RUF001
        ("NFD", ["01²", "ＫＡＤＯＫＡＷＡ"]),  # noqa: RUF001
        ("NFKC", ["012", "KADOKAWA"]),
        ("NFKD", ["012", "KADOKAWA"]),
    ],
)
def test_string_normalize(form: Any, expected_data: list[str | None]) -> None:
    s = pl.Series(["01²", "ＫＡＤＯＫＡＷＡ"], dtype=pl.String)  # noqa: RUF001
    res = s.str.normalize(form)
    expected_s = pl.Series(expected_data, dtype=pl.String)
    assert_series_equal(res, expected_s)


def test_string_normalize_wrong_input() -> None:
    with pytest.raises(ValueError, match="`form` must be one of"):
        pl.Series(["01²"], dtype=pl.String).str.normalize("foobar")  # type: ignore[arg-type]


def test_to_integer_unequal_lengths_22034() -> None:
    s = pl.Series("a", ["1", "2", "3"], pl.String)
    with pytest.raises(pl.exceptions.ShapeError):
        s.str.to_integer(base=pl.Series([4, 5, 5, 4]))


def test_broadcast_self() -> None:
    s = pl.Series("a", ["3"], pl.String)
    with pytest.raises(
        pl.exceptions.ComputeError, match="strict integer parsing failed"
    ):
        s.str.to_integer(base=pl.Series([2, 2, 3, 4]))


def test_strptime_unequal_length_22018() -> None:
    s = pl.Series(["2020-01-01 01:00Z", "2020-01-01 02:00Z"])
    with pytest.raises(pl.exceptions.ShapeError):
        s.str.strptime(
            pl.Datetime, "%Y-%m-%d %H:%M%#z", ambiguous=pl.Series(["a", "b", "d"])
        )


@pytest.mark.parametrize("inclusive", [False, True])
def test_str_split_unequal_length_22018(inclusive: bool) -> None:
    with pytest.raises(pl.exceptions.ShapeError):
        pl.Series(["a-c", "x-y"]).str.split(
            pl.Series(["-", "/", "+"]), inclusive=inclusive
        )


def test_str_split_self_broadcast() -> None:
    assert_series_equal(
        pl.Series(["a-/c"]).str.split(pl.Series(["-", "/", "+"])),
        pl.Series([["a", "/c"], ["a-", "c"], ["a-/c"]]),
    )
    assert_series_equal(
        pl.Series([None], dtype=pl.String).str.split(pl.Series(["-", "/"])),
        pl.Series([None, None], dtype=pl.List(pl.String)),
    )


@pytest.mark.parametrize("inclusive", [False, True])
def test_str_split_self_broadcast_empty_separator(inclusive: bool) -> None:
    by = pl.Series(["", "b"])
    expected = pl.Series([["a", "b"], ["ab"] if inclusive else ["a", ""]])
    assert_series_equal(pl.Series(["ab"]).str.split(by, inclusive=inclusive), expected)
    assert_series_equal(
        pl.Series(["ab", "ab"]).str.split(by, inclusive=inclusive), expected
    )


def test_replace_many_mapping_in_list() -> None:
    assert_series_equal(
        pl.Series([["a", "b"]]).list.eval(
            pl.element().replace_strict({"a": 1, "b": 2})
        ),
        pl.Series([[1, 2]]),
    )


def test_str_replace_n_zero_23570() -> None:
    # more than 32 bytes
    abc_long = "abc " * 20 + "abc"
    df = pl.DataFrame(
        {"a": [abc_long, "abc abc abc", "abc ghi"], "b": ["jkl", "pqr", "xyz"]}
    )
    expected = df

    out = df.with_columns(pl.col("a").str.replace("abc", "XYZ", n=0))
    assert_frame_equal(out, expected)

    out = df.with_columns(pl.col("a").str.replace("abc", pl.col("b"), n=0))
    assert_frame_equal(out, expected)


def test_str_replace_null_19601() -> None:
    df = pl.DataFrame({"key": ["1", "2"], "1": ["---", None]})

    assert_frame_equal(
        df.select(result=pl.col("key").str.replace("1", pl.col("1"))),
        pl.DataFrame({"result": ["---", "2"]}),
    )


def test_str_json_decode_25237() -> None:
    s = pl.Series(['[{"a": 0, "b": 1}, {"b": 2}]'])

    dtypes = {s.str.json_decode().dtype for _ in range(20)}

    assert len(dtypes) == 1


def test_json_decode_decimal_25789() -> None:
    s = pl.Series(
        ['{"a": 1.23}', '{"a": 4.56}', '{"a": null}', '{"a": "30.1271239481230948"}']
    )
    result = s.str.json_decode(dtype=pl.Struct({"a": pl.Decimal(4, 2)}))
    expected = pl.Series(
        [{"a": 1.23}, {"a": 4.56}, {"a": None}, {"a": 30.13}],
        dtype=pl.Struct({"a": pl.Decimal(4, 2)}),
    )
    assert_series_equal(result, expected)

    with pytest.raises(
        ComputeError, match=r"error deserializing value.*30.127.* as Decimal\(3, 2\)"
    ):
        s.str.json_decode(dtype=pl.Struct({"a": pl.Decimal(3, 2)}))


def test_json_decode_array() -> None:
    dtype = pl.Array(pl.Int64, 2)
    lf = pl.LazyFrame({"json": ["[1,2]", None, "[3,null]"]})
    assert_frame_equal(
        lf.select(pl.col("json").str.json_decode(dtype)).collect(),
        pl.DataFrame({"json": [[1, 2], None, [3, None]]}, schema={"json": dtype}),
    )

    with pytest.raises(ComputeError, match="width"):
        pl.Series(["[1,2,3]"]).str.json_decode(dtype)


def test_json_decode_i128() -> None:
    s = pl.Series(
        [
            '{"a":170141183460469231731687303715884105723}',
            '{"a":null}',
            '{"a":-170141183460469231731687303715759193239}',
        ]
    )
    result = s.str.json_decode(dtype=pl.Struct({"a": pl.Int128}))
    expected = pl.Series(
        [{"a": 2**127 - 5}, {"a": None}, {"a": -(2**127) + 124912489}],
        dtype=pl.Struct({"a": pl.Int128}),
    )
    assert_series_equal(result, expected)


def test_json_decode_u128() -> None:
    s = pl.Series(['{"a":340282366920938463463374607431768211451}', '{"a":null}'])
    result = s.str.json_decode(dtype=pl.Struct({"a": pl.UInt128}))
    expected = pl.Series(
        [{"a": 2**128 - 5}, {"a": None}],
        dtype=pl.Struct({"a": pl.UInt128}),
    )
    assert_series_equal(result, expected)


@pytest.mark.parametrize("dtype", [pl.Enum(["bar", "foo"]), pl.Categorical])
def test_json_decode_categorical_enum(dtype: pl.DataType) -> None:
    s = pl.Series(['{"a":"foo"}', '{"a":"bar"}', '{"a":null}', '{"a":"foo"}'])
    result = s.str.json_decode(dtype=pl.Struct({"a": dtype}))
    expected = pl.Series(
        [{"a": "foo"}, {"a": "bar"}, {"a": None}, {"a": "foo"}],
        dtype=pl.Struct({"a": dtype}),
    )
    assert_series_equal(result, expected)


def test_str_split_regex() -> None:
    df = pl.DataFrame({"s": ["foo1bar", "foo99bar", "foo1bar2baz"]})

    out = df.select(split=pl.col("s").str.split(by=r"\d+", literal=False))
    expected = pl.DataFrame(
        {"split": [["foo", "bar"], ["foo", "bar"], ["foo", "bar", "baz"]]}
    )

    assert_frame_equal(out, expected)


def test_str_split_regex_inclusive() -> None:
    df = pl.DataFrame({"s": ["foo1bar", "foo99bar", "foo1bar2baz"]})

    out = df.select(
        split=pl.col("s").str.split(by=r"\d+", literal=False, inclusive=True)
    )
    expected = pl.DataFrame(
        {"split": [["foo1", "bar"], ["foo99", "bar"], ["foo1", "bar2", "baz"]]}
    )

    assert_frame_equal(out, expected)


def test_str_split_regex_expr() -> None:
    df = pl.DataFrame(
        {
            "s": ["foo1bar", "foo bar", "foo-bar baz"],
            "by": [r"\d", r"\s", r"-"],
        }
    )

    out = df.select(split=pl.col("s").str.split(by=pl.col("by"), literal=False))
    expected = pl.DataFrame(
        {"split": [["foo", "bar"], ["foo", "bar"], ["foo", "bar baz"]]}
    )

    assert_frame_equal(out, expected)


def test_str_split_regex_expr_inclusive() -> None:
    df = pl.DataFrame(
        {
            "s": ["foo1bar", "foo bar", "foo-bar baz"],
            "by": [r"\d", r"\s", r"-"],
        }
    )

    out = df.select(
        split=pl.col("s").str.split(by=pl.col("by"), literal=False, inclusive=True)
    )
    expected = pl.DataFrame(
        {"split": [["foo1", "bar"], ["foo ", "bar"], ["foo-", "bar baz"]]}
    )

    assert_frame_equal(out, expected)


def test_str_split_regex_invalid_pattern_strict_true() -> None:
    df = pl.DataFrame({"s": ["foo1bar", "abc", "123xyz"]})

    with pytest.raises(ComputeError):
        df.select(split=pl.col("s").str.split(by="(", literal=False, strict=True))


def test_str_split_regex_invalid_pattern_strict_false() -> None:
    df = pl.DataFrame({"s": ["foo1bar", "abc", "123xyz"]})

    out = df.select(split=pl.col("s").str.split(by="(", literal=False, strict=False))

    expected = pl.DataFrame(
        {
            "split": pl.Series(
                "split",
                [None, None, None],
                dtype=pl.List(pl.String),
            )
        }
    )

    assert_frame_equal(out, expected)


def test_str_split_regex_scalar_string_expr() -> None:
    df = pl.DataFrame({"by": [r"\d", r"\d+", r"bar"]})

    out = df.select(
        split=pl.lit("foo1bar2baz").str.split(by=pl.col("by"), literal=False)
    )

    expected = pl.DataFrame(
        {
            "split": [
                ["foo", "bar", "baz"],  # split by \d
                ["foo", "bar", "baz"],  # split by \d+
                ["foo1", "2baz"],  # split by "bar"
            ]
        }
    )

    assert_frame_equal(out, expected)


def test_str_concat_removed() -> None:
    s = pl.Series(["1", None, "2", None])
    with pytest.raises(
        AttributeRemovedError, match=re.escape("use `str.join` instead")
    ):
        s.str.concat()  # type: ignore[attr-defined]
    with pytest.raises(
        AttributeRemovedError, match=re.escape("use `str.join` instead")
    ):
        s.to_frame().select(pl.all().str.concat())  # type: ignore[attr-defined]


def test_contains_any_replace_many_imploded_patterns() -> None:
    # More rows than threads, so that a streaming morsel holds several rows.
    df = pl.DataFrame({"s": ["ab", "cd", "xy"] * 100, "p": ["a", "c", "q"] * 100})
    patterns = pl.col("p").unique(maintain_order=True).implode()
    out = df.lazy().select(
        pl.col("s").str.contains_any(patterns),
        r=pl.col("s").str.replace_many(patterns, pl.lit(["A", "C", "Q"])),
    )
    expected = pl.DataFrame(
        {"s": [True, True, False] * 100, "r": ["Ab", "Cd", "xy"] * 100}
    )
    assert_frame_equal(out.collect(), expected)


@pytest.mark.parametrize("height", [1, 3])
def test_contains_any_replace_many_patterns_per_row_raises(height: int) -> None:
    df = pl.DataFrame({"s": ["ab"] * height, "p": [["a"]] * height})
    with pytest.raises(ShapeError, match="'patterns' must be a scalar value"):
        df.lazy().select(pl.col("s").str.contains_any(pl.col("p"))).collect()
    with pytest.raises(ShapeError, match="'patterns' must be a scalar value"):
        df.lazy().select(pl.col("s").str.replace_many(pl.col("p"), ["b"])).collect()


def test_find_many_null_patterns_broadcast() -> None:
    null = pl.lit(None, dtype=pl.List(pl.String))
    df = pl.DataFrame({"s": ["ab", "cd"]}).with_columns(p=null)
    out = df.lazy().select(
        e=pl.col("s").str.extract_many("p"),
        f=pl.col("s").str.find_many("p"),
        c=pl.col("s").str.contains_any(null),
        r=pl.col("s").str.replace_many(null, ["x"]),
    )
    expected = pl.DataFrame(
        {"e": [None, None], "f": [None, None], "c": [None, None], "r": [None, None]},
        schema={
            "e": pl.List(pl.String),
            "f": pl.List(pl.UInt32),
            "c": pl.Boolean,
            "r": pl.String,
        },
    )
    assert_frame_equal(out.collect(), expected)

    null_str = pl.lit(None, dtype=pl.String)
    result = df.select(
        e=null_str.str.extract_many(pl.col("s").str.split("")),
        f=null_str.str.find_many(pl.col("s").str.split("")),
    )
    expected = pl.DataFrame(
        {"e": [None, None], "f": [None, None]},
        schema={"e": pl.List(pl.String), "f": pl.List(pl.UInt32)},
    )
    assert_frame_equal(result, expected)


def test_str_extract_and_split_per_row_pattern() -> None:
    s = pl.Series(["a1b22", "xx", None, "c333d", "e4"])
    pat = pl.Series([r"(\d+)", r"(\d)", r"(\d)", None, r"([a-z])"])
    expected = [
        None
        if v is None or p is None
        else (m.group(1) if (m := re.search(p, v)) else None)
        for v, p in zip(s, pat, strict=True)
    ]
    assert s.str.extract(pat).to_list() == expected
    assert pl.Series(["a1b22"]).str.extract(pat).to_list() == ["1", "1", "1", None, "a"]

    df = pl.DataFrame({"s": ["a,b;c", "d;e", None], "p": [",", ";", ","]})
    out = df.select(pl.col("s").str.split(pl.col("p"), literal=False))
    assert out["s"].to_list() == [["a", "b;c"], ["d", "e"], None]


@pytest.mark.parametrize("by", [",", "é", ", "])
def test_str_split_single_char_matches_str(by: str) -> None:
    values = ["a,b,,c", "", None, "aé, bé, c", ",,", "no delimiter"]
    s = pl.Series(values)
    assert s.str.split(by).to_list() == [
        None if v is None else v.split(by) for v in values
    ]

    def split_inclusive(v: str) -> list[str]:
        parts, start = [], 0
        while (i := v.find(by, start)) != -1:
            parts.append(v[start : i + len(by)])
            start = i + len(by)
        if start < len(v):
            parts.append(v[start:])
        return parts

    assert s.str.split(by, inclusive=True).to_list() == [
        None if v is None else split_inclusive(v) for v in values
    ]

    def pad(parts: list[str], n: int) -> list[str | None]:
        return [*parts, *[None] * (n - len(parts))][:n]  # type: ignore[list-item]

    out = s.str.split_exact(by, 1).struct.unnest()
    assert out.rows() == [
        (None, None) if v is None else tuple(pad(v.split(by), 2)) for v in values
    ]
    out = s.str.splitn(by, 2).struct.unnest()
    assert out.rows() == [
        (None, None) if v is None else tuple(pad(v.split(by, 1), 2)) for v in values
    ]


def test_str_strip_long_strings() -> None:
    values = [
        "  a long string with spaces at both ends  ",
        "xxshortxx",
        None,
        "",
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        "prefix-and-then-some-more-text-suffix",
    ]
    s = pl.Series(values).slice(0)
    sliced = pl.Series(["dropped", *values]).slice(1)
    for ser in [s, sliced]:
        assert ser.str.strip_chars().to_list() == [
            None if v is None else v.strip() for v in values
        ]
        assert ser.str.strip_chars("x").to_list() == [
            None if v is None else v.strip("x") for v in values
        ]
        assert ser.str.strip_chars_start(" ap").to_list() == [
            None if v is None else v.lstrip(" ap") for v in values
        ]
        assert ser.str.strip_chars_end("x s").to_list() == [
            None if v is None else v.rstrip("x s") for v in values
        ]
        assert ser.str.strip_prefix("prefix-and-").to_list() == [
            None if v is None else v.removeprefix("prefix-and-") for v in values
        ]
        assert ser.str.strip_suffix("-more-text-suffix").to_list() == [
            None if v is None else v.removesuffix("-more-text-suffix") for v in values
        ]

    s = pl.Series(["ab", "ac"]).set_sorted()
    out = s.str.strip_chars_end("c")
    assert out.to_list() == ["ab", "a"]
    assert not out.flags["SORTED_ASC"]
