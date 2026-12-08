import numpy as np
import pytest

import polars as pl


def test_list_constructor_strictness() -> None:
    with pytest.raises(TypeError, match="setting `strict=False`"):
        pl.Series([[1], ["two"]], strict=True)


def test_series_constructor_strictness_lossy() -> None:
    # float values silently truncated to int despite strict=True
    s = pl.Series([1.5, 2.5])
    with pytest.raises(TypeError, match="without data loss"):
        pl.Series(s, dtype=pl.Int64, strict=True)
    with pytest.raises(TypeError, match="without data loss"):
        pl.Series(np.array([1.5, 2.5]), dtype=pl.Int64, strict=True)


def test_series_constructor_strictness_non_lossy_ok() -> None:
    # lossless conversions and strict=False keep working
    assert pl.Series(pl.Series([1.0, 2.0]), dtype=pl.Int64, strict=True).to_list() == [
        1,
        2,
    ]
    assert pl.Series(np.array([1.5, 2.5]), dtype=pl.Int64, strict=False).to_list() == [
        1,
        2,
    ]
