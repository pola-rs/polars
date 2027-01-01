import itertools
from typing import Any

import pytest

import polars as pl
from polars.exceptions import ShapeError
from polars.testing import assert_series_equal


def test_zip_with_all_true_mask() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5, 6])
    mask = pl.Series([True, True, True])

    result = s1.zip_with(mask, s2)
    assert_series_equal(result, s1)


def test_zip_with_all_false_mask() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5, 6])
    mask = pl.Series([False, False, False])

    result = s1.zip_with(mask, s2)
    assert_series_equal(result, s2)


def test_zip_with_mixed_mask() -> None:
    s1 = pl.Series([1, 2, 3, 4, 5])
    s2 = pl.Series([5, 4, 3, 2, 1])
    mask = pl.Series([True, False, True, False, True])

    result = s1.zip_with(mask, s2)
    expected = pl.Series([1, 4, 3, 2, 5])
    assert_series_equal(result, expected)


def test_zip_with_series_comparison() -> None:
    s1 = pl.Series([1, 2, 3, 4, 5])
    s2 = pl.Series([5, 4, 3, 2, 1])

    result = s1.zip_with(s1 < s2, s2)
    expected = pl.Series([1, 2, 3, 2, 1])
    assert_series_equal(result, expected)


def test_zip_with_null_values() -> None:
    s1 = pl.Series([1, None, 3, 4])
    s2 = pl.Series([5, 6, None, 8])
    mask = pl.Series([True, True, False, False])

    result = s1.zip_with(mask, s2)
    expected = pl.Series([1, None, None, 8])
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("s1", "mask", "s2"),
    [
        (pl.Series([1, 2, 3]), pl.Series([True, False, True]), pl.Series([4, 5])),
        # A struct without fields has no field zips to check the lengths.
        (pl.Series([{}] * 3), pl.Series([True, False, True]), pl.Series([{}] * 2)),
        # A unit-length mask selects a whole side.
        (pl.Series([{"a": 1}] * 3), pl.Series([True]), pl.Series([{"a": 2}] * 2)),
        # Aligning multi-chunk inputs assumes equal lengths.
        (
            pl.Series([{"a": 1}] * 3),
            pl.concat([pl.Series([True])] * 2, rechunk=False),
            pl.Series([{"a": 2}] * 3),
        ),
    ],
    ids=["int", "struct-no-fields", "unit-mask", "multi-chunk-mask"],
)
def test_zip_with_length_mismatch(
    s1: pl.Series, mask: pl.Series, s2: pl.Series
) -> None:
    with pytest.raises(ShapeError):
        s1.zip_with(mask, s2)


def test_zip_with_bad_input_type() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5, 6])
    mask = pl.Series([True, False, True])

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'Series'.* not 'DataFrame'",
    ):
        s1.zip_with(mask, pl.DataFrame(s2))  # type: ignore[arg-type]

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'Series'.* not 'LazyFrame'",
    ):
        s1.zip_with(mask, pl.DataFrame(s2).lazy())  # type: ignore[arg-type]

    class DummySeriesSubclass(pl.Series):
        pass

    s1 = DummySeriesSubclass(s1)
    s2 = DummySeriesSubclass(s2)
    mask = DummySeriesSubclass(mask)

    s1.zip_with(mask, s2)


@pytest.mark.parametrize("n", [2, 63, 64, 65, 130, 330])
@pytest.mark.parametrize("offset", [0, 3])
@pytest.mark.parametrize(
    ("dtype", "scalar_value", "row_values"),
    [
        (pl.List(pl.Int64), [7, None], [None, [], [1], [2, 3], [4, None, 6]]),
        (pl.List(pl.Int64), [], [None, [], [1], [2, 3]]),
        (
            pl.List(pl.String),
            ["a string longer than twelve bytes", None],
            [None, [], ["x"], ["y", "z"]],
        ),
        # one sublist: the inner list builder also repeats in bulk
        (pl.List(pl.List(pl.Int64)), [[1, None]], [None, [], [[2]], [[3], None]]),
        (pl.List(pl.List(pl.Int64)), [None], [None, [], [[2]], [[3], None]]),
        (pl.List(pl.List(pl.Int64)), [[1], None, []], [None, [[2]], [[3], None]]),
    ],
)
def test_zip_with_list_scalar(
    n: int,
    offset: int,
    dtype: pl.DataType,
    scalar_value: list[Any],
    row_values: list[Any],
) -> None:
    # runs of several rows repeat the scalar in bulk (long runs cross mask
    # words, and the longest fill whole words with one value)
    mask_values: list[bool] = []
    runs = zip(
        itertools.cycle([True, False]),
        itertools.cycle([1, 2, 5, 70, 3, 1, 140, 140]),
    )
    while len(mask_values) < n + offset:
        value, length = next(runs)
        mask_values += [value] * length

    rows = [row_values[i % len(row_values)] for i in range(n + offset)]
    mask = pl.Series(mask_values[: n + offset]).slice(offset)
    full = pl.Series(rows, dtype=dtype).slice(offset)
    scalar = pl.Series([scalar_value], dtype=dtype)
    other = pl.Series([row_values[-1]], dtype=dtype)

    pairs = list(zip(mask.to_list(), full.to_list(), strict=True))
    for left, right, expected in [
        (scalar, full, [scalar_value if m else r for m, r in pairs]),
        (full, scalar, [r if m else scalar_value for m, r in pairs]),
        (scalar, other, [scalar_value if m else row_values[-1] for m, _ in pairs]),
    ]:
        result = left.zip_with(mask, right)
        assert result.dtype == dtype
        assert result.to_list() == expected


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("values", "n_chunks"), [([*range(31), None], 1), ([], 1), ([1], 2)]
)
def test_zip_with_struct_list_scalar_fragmented_mask(
    reverse: bool, values: list[int | None], n_chunks: int
) -> None:
    dtype = pl.Struct({"a": pl.List(pl.Int64)})
    scalar = pl.Series([{"a": values}], dtype=dtype)
    full = pl.Series([{"a": [1]}, None, {"a": None}, {"a": [4]}], dtype=dtype)
    mask = pl.concat([pl.Series([True, None]), pl.Series([False, False])])
    result = (
        full.zip_with(~mask.fill_null(False), scalar)
        if reverse
        else scalar.zip_with(mask, full)
    )
    expected = pl.Series([scalar[0], None, {"a": None}, {"a": [4]}], dtype=dtype)
    assert_series_equal(result, expected)
    # Numeric lists rechunk the mask and broadcast the scalar into one chunk; singleton
    # lists keep the mask's chunks (expanding the scalar is faster for them).
    assert result.n_chunks() == n_chunks
