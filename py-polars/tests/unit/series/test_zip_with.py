import itertools
from typing import Any

import pytest

import polars as pl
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


def test_zip_with_length_mismatch() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5])
    mask = pl.Series([True, False, True])

    with pytest.raises(pl.exceptions.ShapeError):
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
