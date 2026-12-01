from time import perf_counter

import pytest

import polars as pl


def _with_columns_time(num_columns: int, repeats: int = 3) -> float:
    df1 = pl.DataFrame({f"col_{i}": [0] for i in range(num_columns)})
    df2 = pl.DataFrame({f"feature_{i}": [0] for i in range(num_columns)})

    best = float("inf")
    for _ in range(repeats):
        t = perf_counter()
        df1.with_columns(df2)
        best = min(best, perf_counter() - t)
    return best


@pytest.mark.slow
def test_with_columns_quadratic_19503() -> None:
    # Scaling the number of columns by `k` multiplies the runtime by about `k`
    # if `with_columns` is linear and by about `k**2` if it is quadratic. The
    # threshold `k**1.5` leaves a margin of `k**0.5` on both sides.
    small, k = 1_000, 32
    _with_columns_time(small)  # Warm-up.
    ratio = _with_columns_time(small * k) / _with_columns_time(small)

    if ratio > k**1.5:
        raise AssertionError(ratio)
