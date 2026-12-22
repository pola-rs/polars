from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

import polars as pl
from polars.exceptions import (
    ArgumentRemovedError,
    ComputeError,
    InvalidOperationError,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import EngineType


@pytest.fixture(scope="module")
def str_mapping() -> dict[str | None, str]:
    return {
        "CA": "Canada",
        "DE": "Germany",
        "FR": "France",
        None: "Not specified",
    }


def test_replace_str_to_str(str_mapping: dict[str | None, str]) -> None:
    df = pl.DataFrame({"country_code": ["FR", None, "ES", "DE"]})
    result = df.select(replaced=pl.col("country_code").replace(str_mapping))
    expected = pl.DataFrame({"replaced": ["France", "Not specified", "ES", "Germany"]})
    assert_frame_equal(result, expected)


def test_replace_enum() -> None:
    dtype = pl.Enum(["a", "b", "c", "d"])
    s = pl.Series(["a", "b", "c"], dtype=dtype)
    old = ["a", "b"]
    new = pl.Series(["c", "d"], dtype=dtype)

    result = s.replace(old, new)

    expected = pl.Series(["c", "d", "c"], dtype=dtype)
    assert_series_equal(result, expected)


def test_replace_enum_to_str() -> None:
    dtype = pl.Enum(["a", "b", "c", "d"])
    s = pl.Series(["a", "b", "c"], dtype=dtype)

    result = s.replace({"a": "c", "b": "d"})

    expected = pl.Series(["c", "d", "c"], dtype=dtype)
    assert_series_equal(result, expected)


def test_replace_cat_to_cat(str_mapping: dict[str | None, str]) -> None:
    lf = pl.LazyFrame(
        {"country_code": ["FR", None, "ES", "DE"]},
        schema={"country_code": pl.Categorical},
    )
    old = pl.Series(["CA", "DE", "FR", None], dtype=pl.Categorical)
    new = pl.Series(
        ["Canada", "Germany", "France", "Not specified"], dtype=pl.Categorical
    )

    result = lf.select(replaced=pl.col("country_code").replace(old, new))

    expected = pl.LazyFrame(
        {"replaced": ["France", "Not specified", "ES", "Germany"]},
        schema_overrides={"replaced": pl.Categorical},
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_replace_categorical_absent_old_adds_no_categories(
    category_mapping: pl.Categories, engine: EngineType
) -> None:
    cats = category_mapping
    dtype = pl.Categorical(cats)
    lf = pl.LazyFrame({"s": ["a", "b"]}, schema={"s": dtype})

    absent, unused, new = (f"{name}-{uuid4()}" for name in ("absent", "unused", "new"))
    enum_old = pl.Series([absent, "a"], dtype=pl.Enum([absent, "a"]))
    cat_old = enum_old.cast(pl.Categorical(pl.Categories.random()))
    pl.Series([f"seed_{i}" for i in range(20)], dtype=dtype)
    known_absent = pl.Series(["known_absent"], dtype=dtype)

    for expr, expected in [
        (pl.col("s").replace("a", new), [new, "b"]),
        (pl.col("s").replace(absent, unused), ["a", "b"]),
        (pl.col("s").replace([absent, "b"], "a"), ["a", "a"]),
        (pl.col("s").replace([absent, "a"], [unused, "b"]), ["b", "b"]),
        (pl.col("s").replace(enum_old, [unused, "b"]), ["b", "b"]),
        (pl.col("s").replace(cat_old, [unused, "b"]), ["b", "b"]),
        (pl.col("s").replace(known_absent, unused), ["a", "b"]),
        (pl.col("s").replace(["known_absent", "a"], [unused, "b"]), ["b", "b"]),
        (pl.col("s").replace(None, unused), ["a", "b"]),
    ]:
        result = lf.select(expr).collect(engine=engine)
        assert_frame_equal(result, pl.DataFrame({"s": expected}, schema={"s": dtype}))

    lfr = lf.select(pl.col("s").replace([absent, "a"], ["x", "y", "z"]))
    with pytest.raises(InvalidOperationError, match="must have the same length"):
        lfr.collect(engine=engine)

    with pytest.raises(ComputeError, match="to cat is not supported"):
        # `new` values are still checked when their keys can't match.
        lf.select(pl.col("s").replace(absent, 5)).collect(engine=engine)

    with pytest.raises(InvalidOperationError, match="from `str` to `enum` failed"):
        lf.select(
            pl.col("s").replace_strict(
                {"a": "x", "b": "x", absent: "bad"}, return_dtype=pl.Enum(["x"])
            )
        ).collect(engine=engine)

    assert absent not in cats
    assert unused not in cats


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_replace_enum_absent_old_raises(engine: EngineType) -> None:
    lf = pl.LazyFrame({"s": ["a", "b"]}, schema={"s": pl.Enum(["a", "b", "c"])})
    for expr in [
        pl.col("s").replace("absent", "a"),
        pl.col("s").replace(["absent", "b"], "a"),
        pl.col("s").replace({"absent": "a", "b": "a"}),
        pl.col("s").replace_strict({"absent": "x", "a": "y", "b": "z"}, default="d"),
    ]:
        with pytest.raises(
            InvalidOperationError, match="conversion from `str` to `enum` failed"
        ):
            lf.select(expr).collect(engine=engine)


def test_replace_invalid_old_dtype() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    mapping = {"a": 10, "b": 20}
    with pytest.raises(
        InvalidOperationError, match="conversion from `str` to `i64` failed"
    ):
        lf.select(pl.col("a").replace(mapping)).collect()


def test_replace_int_to_int() -> None:
    df = pl.DataFrame({"int": [None, 1, None, 3]}, schema={"int": pl.Int16})
    mapping = {1: 5, 3: 7}
    result = df.select(replaced=pl.col("int").replace(mapping))
    expected = pl.DataFrame(
        {"replaced": [None, 5, None, 7]}, schema={"replaced": pl.Int16}
    )
    assert_frame_equal(result, expected)


def test_replace_int_to_int_keep_dtype() -> None:
    df = pl.DataFrame({"int": [None, 1, None, 3]}, schema={"int": pl.Int16})
    old = [1, 3]
    new = pl.Series([5, 7], dtype=pl.Int16)

    result = df.select(replaced=pl.col("int").replace(old, new))
    expected = pl.DataFrame(
        {"replaced": [None, 5, None, 7]}, schema={"replaced": pl.Int16}
    )
    assert_frame_equal(result, expected)


def test_replace_int_to_str() -> None:
    df = pl.DataFrame({"int": [None, 1, None, 3]}, schema={"int": pl.Int16})
    mapping = {1: "b", 3: "d"}
    with pytest.raises(
        InvalidOperationError, match="conversion from `str` to `i16` failed"
    ):
        df.select(replaced=pl.col("int").replace(mapping))


def test_replace_int_to_str_with_null() -> None:
    df = pl.DataFrame({"int": [None, 1, None, 3]}, schema={"int": pl.Int16})
    mapping = {1: "b", 3: "d", None: "e"}
    with pytest.raises(
        InvalidOperationError, match="conversion from `str` to `i16` failed"
    ):
        df.select(replaced=pl.col("int").replace(mapping))


def test_replace_empty_mapping() -> None:
    df = pl.DataFrame({"int": [None, 1, None, 3]}, schema={"int": pl.Int16})
    mapping: dict[Any, Any] = {}
    result = df.select(pl.col("int").replace(mapping))
    assert_frame_equal(result, df)


def test_replace_mapping_different_dtype_str_int() -> None:
    df = pl.DataFrame({"int": [None, "1", None, "3"]})
    mapping = {1: "b", 3: "d"}

    result = df.select(pl.col("int").replace(mapping))
    expected = pl.DataFrame({"int": [None, "b", None, "d"]})
    assert_frame_equal(result, expected)


def test_replace_mapping_different_dtype_map_none() -> None:
    df = pl.DataFrame({"int": [None, "1", None, "3"]})
    mapping = {1: "b", 3: "d", None: "e"}
    result = df.select(pl.col("int").replace(mapping))
    expected = pl.DataFrame({"int": ["e", "b", "e", "d"]})
    assert_frame_equal(result, expected)


def test_replace_mapping_different_dtype_str_float() -> None:
    df = pl.DataFrame({"int": [None, "1", None, "3"]})
    mapping = {1.0: "b", 3.0: "d"}

    result = df.select(pl.col("int").replace(mapping))
    assert_frame_equal(result, df)


# https://github.com/pola-rs/polars/issues/7132
def test_replace_str_to_str_replace_all() -> None:
    df = pl.DataFrame({"text": ["abc"]})
    mapping = {"abc": "123"}
    result = df.select(pl.col("text").replace(mapping).str.replace_all("1", "-"))
    expected = pl.DataFrame({"text": ["-23"]})
    assert_frame_equal(result, expected)


@pytest.fixture(scope="module")
def int_mapping() -> dict[int, int]:
    return {1: 11, 2: 22, 3: 33, 4: 44, 5: 55}


def test_replace_int_to_int1(int_mapping: dict[int, int]) -> None:
    s = pl.Series([-1, 22, None, 44, -5])
    result = s.replace(int_mapping)
    expected = pl.Series([-1, 22, None, 44, -5])
    assert_series_equal(result, expected)


def test_replace_int_to_int4(int_mapping: dict[int, int]) -> None:
    s = pl.Series([-1, 22, None, 44, -5])
    result = s.replace(int_mapping)
    expected = pl.Series([-1, 22, None, 44, -5])
    assert_series_equal(result, expected)


# https://github.com/pola-rs/polars/issues/12728
def test_replace_str_to_int2() -> None:
    s = pl.Series(["a", "b"])
    mapping = {"a": 1, "b": 2}
    result = s.replace(mapping)
    expected = pl.Series(["1", "2"])
    assert_series_equal(result, expected)


def test_replace_str_to_bool_without_default() -> None:
    s = pl.Series(["True", "False", "False", None])
    mapping = {"True": True, "False": False}
    result = s.replace(mapping)
    expected = pl.Series(["true", "false", "false", None])
    assert_series_equal(result, expected)


def test_replace_old_new() -> None:
    s = pl.Series([1, 2, 2, 3])
    result = s.replace(2, 9)
    expected = s = pl.Series([1, 9, 9, 3])
    assert_series_equal(result, expected)


def test_replace_old_new_many_to_one() -> None:
    s = pl.Series([1, 2, 2, 3])
    result = s.replace([2, 3], 9)
    expected = s = pl.Series([1, 9, 9, 9])
    assert_series_equal(result, expected)


def test_replace_old_new_mismatched_lengths() -> None:
    s = pl.Series([1, 2, 2, 3, 4])
    with pytest.raises(InvalidOperationError):
        s.replace([2, 3, 4], [8, 9])


def test_replace_fast_path_one_to_one() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 2, 3]})
    result = lf.select(pl.col("a").replace(2, 100))
    expected = pl.LazyFrame({"a": [1, 100, 100, 3]})
    assert_frame_equal(result, expected)


def test_replace_fast_path_one_null_to_one() -> None:
    # https://github.com/pola-rs/polars/issues/13391
    lf = pl.LazyFrame({"a": [1, None]})
    result = lf.select(pl.col("a").replace(None, 100))
    expected = pl.LazyFrame({"a": [1, 100]})
    assert_frame_equal(result, expected)


def test_replace_fast_path_many_with_null_to_one() -> None:
    lf = pl.LazyFrame({"a": [1, 2, None]})
    result = lf.select(pl.col("a").replace([1, None], 100))
    expected = pl.LazyFrame({"a": [100, 2, 100]})
    assert_frame_equal(result, expected)


def test_replace_fast_path_many_to_one() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 2, 3]})
    result = lf.select(pl.col("a").replace([2, 3], 100))
    expected = pl.LazyFrame({"a": [1, 100, 100, 100]})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ([2, 2], 100),
        ([2, 2], [100, 200]),
        ([2, 2], [100, 100]),
    ],
)
def test_replace_duplicates_old(old: list[int], new: int | list[int]) -> None:
    s = pl.Series([1, 2, 3, 2, 3])
    with pytest.raises(
        InvalidOperationError,
        match="`old` input for `replace` must not contain duplicates",
    ):
        s.replace(old, new)


def test_replace_duplicates_new() -> None:
    s = pl.Series([1, 2, 3, 2, 3])
    result = s.replace([1, 2], [100, 100])
    expected = s = pl.Series([100, 100, 3, 100, 3])
    assert_series_equal(result, expected)


def test_replace_return_dtype_removed() -> None:
    def msg(qualname: str) -> str:
        return (
            re.escape(
                f"the argument 'return_dtype' for '{qualname}' was deprecated in "
            )
            + ".*"
            + re.escape("Use `replace_strict` instead to set a return data type while")
        )

    s = pl.Series([1, 2, 3])
    with pytest.raises(ArgumentRemovedError, match=msg("Series.replace")):
        s.replace(1, 10, return_dtype=pl.Int8)  # type: ignore[call-arg]

    e = pl.col("a")
    with pytest.raises(ArgumentRemovedError, match=msg("Expr.replace")):
        e.replace(1, 10, return_dtype=pl.Int8)  # type: ignore[call-arg]


def test_replace_default_removed() -> None:
    s = pl.Series([1, 2, 3])
    with pytest.raises(
        ArgumentRemovedError,
        match=re.escape("Use `replace_strict` instead to set a default while "),
    ):
        s.replace(1, 10, default=None)  # type: ignore[call-arg]


def test_replace_single_argument_not_mapping() -> None:
    df = pl.DataFrame({"a": ["a", "b", "c"]})
    with pytest.raises(
        TypeError,
        match="`new` argument is required if `old` argument is not a Mapping type",
    ):
        df.select(pl.col("a").replace("b"))


@pytest.mark.parametrize("height", [1, 3])
@pytest.mark.parametrize(
    "values",
    [
        pl.col("l"),
        pl.col("l").head(1),
        pl.lit(pl.Series([[1]])),
        pl.lit(pl.Series([[1]])).list.drop_nulls(),
    ],
)
def test_replace_list_of_values_per_row_raises(height: int, values: pl.Expr) -> None:
    # Even a list that has one row at runtime must be a scalar in the plan.
    df = pl.DataFrame({"a": [1] * height, "l": [[1]] * height})
    with pytest.raises(ShapeError, match="'old' must be a scalar value in `replace`"):
        df.lazy().select(pl.col("a").replace(values, 9)).collect()
    with pytest.raises(
        ShapeError, match="'new' must be a scalar value in `replace_strict`"
    ):
        df.lazy().select(pl.col("a").replace_strict(1, values)).collect()


def test_replace_list_input_with_column_values() -> None:
    df = pl.DataFrame(
        {"x": [[1], [2], [1]], "y": [[1], [5], [7]], "z": [[10], [50], [70]]}
    )
    out = df.lazy().select(
        r=pl.col("x").replace(pl.col("y"), pl.col("z")),
        s=pl.col("x").replace_strict(
            pl.col("y"), pl.col("z"), default=None, return_dtype=pl.List(pl.Int64)
        ),
    )
    expected = pl.DataFrame(
        {"r": [[10], [2], [10]], "s": [[10], None, [10]]},
        schema={"r": pl.List(pl.Int64), "s": pl.List(pl.Int64)},
    )
    with pytest.warns(DeprecationWarning, match="flat expression"):
        assert_frame_equal(out.collect(), expected)


def test_replace_flat_expression_deprecated() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "k": [3, 1, 0], "v": [30, 10, 0]})
    a = pl.col("a")

    with pytest.warns(
        DeprecationWarning,
        match="`replace` with a flat expression as `old` and `new`",
    ):
        out = df.select(a.replace(pl.col("k"), pl.col("v")))
    assert out.to_series().to_list() == [10, 2, 30]

    with pytest.warns(
        DeprecationWarning,
        match="`replace_strict` with a flat expression as `old` uses",
    ):
        out = df.select(a.replace_strict(pl.col("k").head(2), 99, default=-1))
    assert out.to_series().to_list() == [99, -1, 99]

    with pytest.warns(
        DeprecationWarning, match="`replace` with a flat expression as `new` uses"
    ):
        out = df.select(a.replace([3, 1, 0], pl.col("v")))
    assert out.to_series().to_list() == [10, 2, 30]

    # A list of values, a literal and a single value are not ambiguous.
    old, new = pl.col("k").implode(), pl.col("v").implode()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for expr in [
            a.replace(old, new),
            a.replace_strict(old, new, default=-1),
            a.replace(pl.Series([3, 1, 0]), pl.Series([30, 10, 0])),
            a.replace([3, 1, 0], [30, 10, 0]),
            a.replace({3: 30, 1: 10}),
            a.replace(3, 30),
            a.replace(pl.col("k").max(), pl.col("v").max()),
        ]:
            assert df.select(expr).to_series().item(2) == 30
    assert not caught


def test_replace_strict_list_input_infers_dtype_from_new() -> None:
    lf = pl.LazyFrame({"x": [[1], [2], [1]]})
    old = pl.lit([[1], [2]])
    out = lf.select(
        a=pl.col("x").replace_strict(old, pl.lit([10, 20])),
        b=pl.col("x").replace_strict(old, pl.lit(10, dtype=pl.Int64)),
    )
    expected = pl.DataFrame({"a": [10, 20, 10], "b": [10, 10, 10]})
    assert out.collect_schema() == expected.schema
    assert_frame_equal(out.collect(), expected)
