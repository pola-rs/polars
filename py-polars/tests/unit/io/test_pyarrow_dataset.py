from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.dataset as ds
import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from polars._typing import ClosedInterval, TimeUnit
    from tests.conftest import PlMonkeyPatch


def helper_dataset_test(
    file_path: Path,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    batch_size: int | None = None,
    n_expected: int | None = None,
    check_predicate_pushdown: bool = False,
) -> None:
    dset = ds.dataset(file_path, format="ipc")
    q = pl.scan_ipc(file_path).pipe(query)

    expected = q.collect()
    out = pl.scan_pyarrow_dataset(dset, batch_size=batch_size).pipe(query).collect()
    assert_frame_equal(out, expected)
    if n_expected is not None:
        assert len(out) == n_expected

    if check_predicate_pushdown:
        assert "FILTER" not in q.explain()


@pytest.mark.write_disk
def test_pyarrow_dataset_source(df: pl.DataFrame, tmp_path: Path) -> None:
    file_path = tmp_path / "small.ipc"
    df.write_ipc(file_path, compat_level=pl.CompatLevel.oldest())

    helper_dataset_test(
        file_path,
        lambda lf: lf.filter("bools").select("bools", "floats", "date"),
        n_expected=1,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(~pl.col("bools")).select("bools", "floats", "date"),
        n_expected=2,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("int_nulls").is_null()).select(
            "bools", "floats", "date"
        ),
        n_expected=1,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("int_nulls").is_not_null()).select(
            "bools", "floats", "date"
        ),
        n_expected=2,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter((pl.col("int") > 1) ^ (pl.col("floats") > 2.0)).select(
            "bools", "floats", "date"
        ),
        n_expected=1,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(
            (pl.col("int_nulls") < 3) ^ (pl.col("floats") > 2.5)
        ).select("bools", "floats", "date"),
        n_expected=2,
        check_predicate_pushdown=True,
    )
    # `^` over integers is bitwise, and is left to Polars.
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter((pl.col("int") ^ 1) > 2).select("bools", "floats", "date"),
        n_expected=1,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(
            pl.col("int_nulls").is_not_null() == pl.col("bools")
        ).select("bools", "floats", "date"),
        n_expected=0,
        check_predicate_pushdown=True,
    )
    # this equality on a column with nulls fails as pyarrow has different
    # handling kleene logic. We leave it for now and document it in the function.
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("int") == 10).select(
            "bools", "floats", "int_nulls"
        ),
        n_expected=0,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("int") != 10).select(
            "bools", "floats", "int_nulls"
        ),
        n_expected=3,
        check_predicate_pushdown=True,
    )

    closed_intervals: list[ClosedInterval] = ["both", "left", "right", "none"]
    for closed, n_expected in zip(closed_intervals, [3, 2, 2, 1], strict=True):

        def query(lf: pl.LazyFrame, closed: ClosedInterval = closed) -> pl.LazyFrame:
            return lf.filter(pl.col("int").is_between(1, 3, closed=closed)).select(
                "bools", "floats", "date"
            )

        helper_dataset_test(
            file_path,
            query,
            n_expected=n_expected,
            check_predicate_pushdown=True,
        )
    # this predicate is not supported by pyarrow
    # check if we still do it on our side
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("floats").sum().over("date") == 10).select(
            "bools", "floats", "date"
        ),
        n_expected=0,
    )
    # temporal types
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("date") < date(1972, 1, 1)).select(
            "bools", "floats", "date"
        ),
        n_expected=1,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(
            pl.col("datetime") > datetime(1970, 1, 1, second=13)
        ).select("bools", "floats", "date"),
        n_expected=1,
        check_predicate_pushdown=True,
    )
    # not yet supported in pyarrow
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("time") >= time(microsecond=100)).select(
            "bools", "time", "date"
        ),
        n_expected=3,
        check_predicate_pushdown=True,
    )
    # pushdown is_in
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("int").is_in([1, 3, 20])).select(
            "bools", "floats", "date"
        ),
        n_expected=2,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(
            pl.col("date").is_in([date(1973, 8, 17), date(1973, 5, 19)])
        ).select("bools", "floats", "date"),
        n_expected=2,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(
            pl.col("datetime").is_in(
                [
                    datetime(1970, 1, 1, 0, 0, 12, 341234),
                    datetime(1970, 1, 1, 0, 0, 13, 241324),
                ]
            )
        ).select("bools", "floats", "date"),
        n_expected=2,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("int").is_in(list(range(120)))).select(
            "bools", "floats", "date"
        ),
        n_expected=3,
        check_predicate_pushdown=True,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("cat").is_in([])).select("bools", "floats", "date"),
        n_expected=0,
    )
    helper_dataset_test(
        file_path,
        lambda lf: lf.select(pl.exclude("enum")),
        batch_size=2,
        n_expected=3,
    )

    # direct filter
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.Series([True, False, True])).select(
            "bools", "floats", "date"
        ),
        n_expected=2,
    )

    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("bools") & pl.col("int").is_in([1, 2])).select(
            "bools", "floats"
        ),
        n_expected=1,
        check_predicate_pushdown=True,
    )


def test_pyarrow_dataset_partial_predicate_pushdown(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    df = pl.DataFrame({"a": [1, 2, 3], "b": [10.0, 20.0, 30.0]})
    file_path = tmp_path / "0"
    df.write_parquet(file_path)
    dset = ds.dataset(file_path, format="parquet")

    # col("a") > 1 is convertible; col("a") * col("b") > 25 is not (the mixed
    # dtypes put a cast in the way, and casts have no lowering).
    # The optimizer pushes both terms into the scan's SELECTION, so our
    # MintermIter-based partial conversion should push the convertible part.
    q = pl.scan_pyarrow_dataset(dset).filter(
        (pl.col("a") > 1) & (pl.col("a") * pl.col("b") > 25)
    )

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    # partial predicate was pushed to pyarrow
    binop_pred = "converted pyarrow predicate: <pyarrow.compute.Expression (a > 1)>"
    assert binop_pred in capture

    resid_pred = 'residual predicate: Some((col("a").cast(Float64) * col("b")) > 25.0)'
    assert resid_pred in capture
    # Verify: correctness
    expected = (
        df.lazy().filter((pl.col("a") > 1) & (pl.col("a") * pl.col("b") > 25)).collect()
    )
    assert_frame_equal(result, expected)


def test_pyarrow_dataset_arithmetic_predicate_pushdown(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    # Exactly-equivalent `Float64` arithmetic pushes fully, without a residual.
    # `>` and `>=` also match NaN, which Polars orders above all values. Parity is
    # required throughout.
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, float("nan")], "b": [10.0] * 4})
    dset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))

    for pred, expected_expr in [
        (pl.col("a") * 2 < 4.0, "(multiply_checked(a, 2) < 4)"),
        (pl.col("a") + pl.col("b") == 12.0, "(add_checked(a, b) == 12)"),
        (pl.col("b") - pl.col("a") <= 8.0, "(subtract_checked(b, a) <= 8)"),
        (
            pl.col("a") * 2 > 4.0,
            "((multiply_checked(a, 2) > 4) or is_nan(multiply_checked(a, 2)))",
        ),
        (
            pl.col("a") + pl.col("b") > 25.0,
            "((add_checked(a, b) > 25) or is_nan(add_checked(a, b)))",
        ),
        (
            pl.col("b") - pl.col("a") >= 18.0,
            "((subtract_checked(b, a) >= 18) or is_nan(subtract_checked(b, a)))",
        ),
    ]:
        q = pl.scan_pyarrow_dataset(dset).filter(pred)

        capfd.readouterr()
        result = q.collect()
        capture = capfd.readouterr().err

        assert (
            f"converted pyarrow predicate: <pyarrow.compute.Expression {expected_expr}>"
            in capture
        )
        assert "residual predicate: None" in capture
        assert_frame_equal(result, df.filter(pred))

    # Anything else stays in the engine: integer overflow raises where Polars
    # wraps, `/ 0` raises where Polars yields `inf`/`NaN`, and
    # `Float32`/temporal/large-integer operands round differently (or error).
    # Pushing any of these would turn matching rows into errors or drop them.
    cases = [
        # Integer overflow: wraps in Polars, raises in PyArrow.
        (pl.DataFrame({"a": [2**63 - 1]}), pl.col("a") + 1 < 0),
        # Division by zero: `inf` in Polars, raises in PyArrow.
        (
            pl.DataFrame({"a": [1.0], "b": [0.0]}),
            pl.col("a") / pl.col("b") > 1.0,
        ),
        # Plain integer division, and integers inexact as `double`.
        (pl.DataFrame({"a": [1, 2, 3, 7]}), pl.col("a") / 2 > 1.4),
        (pl.DataFrame({"a": [2**53 + 1]}), pl.col("a") / 2 > 0),
        # `Float32` division rounds in `f32`, not `f64`.
        (
            pl.DataFrame({"a": [1.0]}, schema={"a": pl.Float32}),
            pl.col("a") / 3 == pl.lit(1 / 3, dtype=pl.Float32),
        ),
        # `Date + Duration` truncates to `Date` in Polars only.
        (
            pl.DataFrame(
                {
                    "x": [date(2024, 1, 1)],
                    "d": [timedelta(hours=1)],
                    "y": [date(2024, 1, 1)],
                }
            ),
            (pl.col("x") + pl.col("d")) == pl.col("y"),
        ),
    ]

    for df, pred in cases:
        dset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
        q = pl.scan_pyarrow_dataset(dset).filter(pred)

        capfd.readouterr()
        result = q.collect()
        capture = capfd.readouterr().err

        assert "residual predicate: None" not in capture
        assert_frame_equal(result, df.filter(pred))


def test_pyarrow_dataset_is_in_predicate_pushdown(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    df = pl.DataFrame({"id": [1, 2, 3, 4, 5], "val": [10, 20, 30, 40, 50]})
    dset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))

    pred = pl.col("id").is_in([1, 3])
    expected = pl.DataFrame({"id": [1, 3], "val": [10, 30]})
    q = pl.scan_pyarrow_dataset(dset).filter(pred)

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    isin_pred = 'predicate node: col("id").is_in([[1, 3]])'
    assert isin_pred in capture

    resid_pred = "residual predicate: None"
    assert resid_pred in capture

    assert_frame_equal(result, expected)
    assert_frame_equal(df.filter(pred), expected)

    pred = pl.col("id").is_in(range(1, 4))
    expected = pl.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30]})
    q = pl.scan_pyarrow_dataset(dset).filter(pred)

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "0")

    isin_pred = 'predicate node: col("id").is_in([[1, 2, 3]])'
    assert isin_pred in capture

    resid_pred = "residual predicate: None"
    assert resid_pred in capture

    assert_frame_equal(result, expected)
    assert_frame_equal(df.filter(pred), expected)


def test_pyarrow_dataset_is_in_predicate_pushdown_nulls_equality(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    df = pl.DataFrame({"id": [1, 2, 3, 4, None], "val": [10, 20, 30, 40, 50]})
    dset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))

    pred = pl.col("id").is_in([1, None, 3])
    expected = pl.DataFrame({"id": [1, 3], "val": [10, 30]})
    q = pl.scan_pyarrow_dataset(dset).filter(pred)

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    assert (
        "converted pyarrow predicate: <pyarrow.compute.Expression is_in(id" in capture
    )
    assert "1," in capture
    assert "3" in capture

    resid_pred = "residual predicate: None"
    assert "residual predicate: None" in capture

    assert_frame_equal(result, expected)
    assert_frame_equal(df.filter(pred), expected)

    pred = pl.col("id").is_in([1, None, 3], nulls_equal=True)
    expected = pl.DataFrame({"id": [1, 3, None], "val": [10, 30, 50]})
    q = pl.scan_pyarrow_dataset(dset).filter(pred)

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    assert "<pyarrow.compute.Expression is_in(id" in capture
    assert "null," in capture
    assert "residual predicate: None" in capture

    assert_frame_equal(result, expected)
    assert_frame_equal(df.filter(pred), expected)

    pred = pl.col("id").is_in(pl.lit(None, dtype=pl.List(pl.Int64)))
    expected = df.clear()
    q = pl.scan_pyarrow_dataset(dset).filter(pred)

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    assert "residual predicate: None" not in capture

    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(df.filter(pred), expected)

    pred = pl.col("id").is_in(pl.Series([None], dtype=pl.List(pl.Int64)))
    expected = df.clear()
    q = pl.scan_pyarrow_dataset(dset).filter(pred)

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "0")

    assert "residual predicate: None" not in capture

    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(df.filter(pred), expected)


def test_pyarrow_dataset_is_in_predicate_pushdown_null_and_zero_30531() -> None:
    df = pl.DataFrame({"k": [None, 2, 3], "f": [-0.0, 0.0, None]})
    lf = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )

    assert_frame_equal(
        lf.filter(~pl.col("k").is_in([2, 5])).collect(),
        pl.DataFrame({"k": [3], "f": [None]}, schema=df.schema),
    )
    assert_frame_equal(
        lf.filter(pl.col("f").is_in([0.0])).collect(),
        pl.DataFrame({"k": [None, 2], "f": [-0.0, 0.0]}, schema=df.schema),
    )
    assert_frame_equal(
        lf.filter(pl.col("f").is_in([-0.0])).collect(),
        pl.DataFrame({"k": [None, 2], "f": [-0.0, 0.0]}, schema=df.schema),
    )
    assert_frame_equal(
        lf.filter(~pl.col("k").is_in(pl.Series([], dtype=pl.Int64))).collect(),
        pl.DataFrame({"k": [2, 3], "f": [0.0, None]}, schema=df.schema),
    )
    assert_frame_equal(
        lf.filter(~pl.col("k").is_in(pl.lit(None, dtype=pl.List(pl.Int64)))).collect(),
        df.clear(),
    )
    assert_frame_equal(
        lf.filter(pl.col("f").is_in([-0.0, None], nulls_equal=True)).collect(),
        df,
    )

    df = pl.DataFrame({"f": [-0.0, 0.0, 1.0]}, schema={"f": pl.Float32})
    lf = pl.scan_pyarrow_dataset(ds.dataset(df.to_arrow()))
    assert_frame_equal(
        lf.filter(pl.col("f").is_in([0.0])).collect(),
        pl.DataFrame({"f": [-0.0, 0.0]}, schema=df.schema),
    )


# Filters and row counts seen by `_RecordingDataset` (a module global: the scan
# pickles its dataset, so a copy of it would not record into this one).
_ARROW_CALLS: list[tuple[str, int]] = []


class _RecordingDataset:
    """Dataset that records the Arrow filter and the number of rows it yields."""

    def __init__(self, dataset: ds.Dataset) -> None:
        self.dataset = dataset
        self.schema = dataset.schema

    def to_batches(self, **kwargs: Any) -> Iterator[pa.RecordBatch]:
        rows = 0
        filter_ = str(kwargs.get("filter"))
        for batch in self.dataset.to_batches(**kwargs):
            rows += batch.num_rows
            yield batch
        _ARROW_CALLS.append((filter_, rows))


def _scan_recording(df: pl.DataFrame) -> pl.LazyFrame:
    dataset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    return pl.scan_pyarrow_dataset(_RecordingDataset(dataset))  # type: ignore[arg-type]


def test_pyarrow_dataset_is_in_nan_list() -> None:
    import struct

    # PyArrow's `isin` matches only NaNs of the same bit pattern, Polars every NaN.
    stored_nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    negative_nan = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0]
    nan = float("nan")
    values = [stored_nan, negative_nan, nan, -1.0, 0.0, -0.0, 1.0, 2.0, None]
    other = pl.col("id") == 100
    lists: list[list[float | None]] = [
        [nan],
        [nan, 1.0],
        [nan, 0.0],
        [nan, -0.0],
        [nan, None],
        [None, 1.0, nan],
        [nan, nan],
    ]
    for dtype in (pl.Float64, pl.Float32):
        df = pl.DataFrame(
            {"f": pl.Series(values, dtype=dtype), "id": range(len(values))}
        )
        lf = _scan_recording(df)
        for items in lists:
            haystack = pl.Series(items, dtype=dtype)
            for nulls_equal in (False, True):
                member = pl.col("f").is_in(haystack.implode(), nulls_equal=nulls_equal)
                for predicate in (member, ~member, member | other, ~(member | other)):
                    _ARROW_CALLS.clear()
                    assert_frame_equal(
                        lf.filter(predicate).collect(), df.filter(predicate)
                    )
                    # Without null matching the membership reaches Arrow. With it
                    # the list is kept in Polars (the result is checked either way).
                    if not nulls_equal:
                        assert _ARROW_CALLS[-1][0] != "None", (dtype, items, predicate)


def test_pyarrow_dataset_is_in_float16() -> None:
    # PyArrow has no `is_in` kernel for half floats.
    df = pl.DataFrame(
        {"f": pl.Series([float("nan"), -1.0, 0.0, 1.0, 2.0, None], dtype=pl.Float16)}
    )
    dataset = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )
    nan = float("nan")
    for values in ([1.0, 2.0], [nan, 1.0], [nan, None]):
        # The list is also widened to a wider float type than the column.
        for dtype in (pl.Float16, pl.Float32, pl.Float64):
            haystack = pl.Series(values, dtype=dtype).implode()
            predicate = pl.col("f").is_in(haystack)
            assert_frame_equal(
                dataset.filter(predicate).collect(), df.filter(predicate)
            )
            assert_frame_equal(
                dataset.filter(~predicate).collect(), df.filter(~predicate)
            )


def test_pyarrow_dataset_is_in_float16_empty_after_null_removal() -> None:
    df = pl.DataFrame(
        {"f": pl.Series([float("nan"), 1.0, None], dtype=pl.Float16), "id": range(3)}
    )
    lf = _scan_recording(df)
    nulls = pl.Series([None], dtype=pl.Float16).implode()
    for predicate in (
        pl.col("f").is_in(nulls),
        pl.col("f").is_in(pl.Series([], dtype=pl.Float16).implode()),
    ):
        _ARROW_CALLS.clear()
        assert lf.filter(predicate).collect().is_empty()
        # Arrow gets `false` and hands back no rows.
        assert _ARROW_CALLS == [("false", 0)]

    # Null values match each other here: Arrow has no half float kernel for that.
    predicate = pl.col("f").is_in(nulls, nulls_equal=True)
    assert_frame_equal(lf.filter(predicate).collect(), df.filter(predicate))
    predicate = ~pl.col("f").is_in(nulls)
    assert_frame_equal(lf.filter(predicate).collect(), df.filter(predicate))


def test_pyarrow_dataset_comm_subplan_elim(tmp_path: Path) -> None:
    df0 = pl.DataFrame({"a": [1, 2, 3]})

    df1 = pl.DataFrame({"a": [1, 2]})

    file_path_0 = tmp_path / "0.parquet"
    file_path_1 = tmp_path / "1.parquet"

    df0.write_parquet(file_path_0)
    df1.write_parquet(file_path_1)

    ds0 = ds.dataset(file_path_0, format="parquet")
    ds1 = ds.dataset(file_path_1, format="parquet")

    lf0 = pl.scan_pyarrow_dataset(ds0)
    lf1 = pl.scan_pyarrow_dataset(ds1)

    assert_frame_equal(
        lf0.join(lf1, on="a", how="inner").collect(),
        pl.DataFrame({"a": [1, 2]}),
        check_row_order=False,
    )


def test_pyarrow_dataset_predicate_verbose_log(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    df = pl.DataFrame({"a": [1, 2, 3]})
    file_path_0 = tmp_path / "0"

    df.write_parquet(file_path_0)
    dset = ds.dataset(file_path_0, format="parquet")

    q = pl.scan_pyarrow_dataset(dset).filter(pl.col("a") < 3)

    capfd.readouterr()
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 2]}))
    capture = capfd.readouterr().err

    assert (
        "[SENSITIVE]: python_scan_predicate: "
        'predicate node: col("a") < 3, '
        "converted pyarrow predicate: <pyarrow.compute.Expression (a < 3)>, "
        "residual predicate: None"
    ) in capture

    q = pl.scan_pyarrow_dataset(dset).filter(pl.col("a").cast(pl.String) < "3")

    capfd.readouterr()
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 2]}))
    capture = capfd.readouterr().err

    assert (
        "[SENSITIVE]: python_scan_predicate: "
        'predicate node: col("a").strict_cast(String) < "3", '
        "converted pyarrow predicate: <conversion failed>, "
        'residual predicate: Some(col("a").strict_cast(String) < "3")'
    ) in capture


@pytest.mark.write_disk
def test_pyarrow_dataset_python_scan(tmp_path: Path) -> None:
    df = pl.DataFrame({"x": [0, 1, 2, 3]})
    file_path = tmp_path / "0.parquet"
    df.write_parquet(file_path)

    dataset = ds.dataset(file_path)
    lf = pl.scan_pyarrow_dataset(dataset)
    out = lf.collect(engine="streaming")

    assert_frame_equal(df, out)


def test_pyarrow_dataset_allow_pyarrow_filter_false() -> None:
    df = pl.DataFrame({"item": ["foo", "bar", "baz"], "price": [10.0, 20.0, 30.0]})
    dataset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))

    # basic scan without filter
    result = pl.scan_pyarrow_dataset(dataset, allow_pyarrow_filter=False).collect()
    assert_frame_equal(result, df)

    # with filter (predicate should be applied by Polars, not PyArrow)
    result = (
        pl.scan_pyarrow_dataset(dataset, allow_pyarrow_filter=False)
        .filter(pl.col("price") > 15)
        .collect()
    )

    expected = pl.DataFrame({"item": ["bar", "baz"], "price": [20.0, 30.0]})
    assert_frame_equal(result, expected)

    # check user-specified `batch_size` doesn't error (ref: #25316)
    result = (
        pl.scan_pyarrow_dataset(dataset, allow_pyarrow_filter=False, batch_size=1000)
        .filter(pl.col("price") > 15)
        .collect()
    )
    assert_frame_equal(result, expected)

    # check `allow_pyarrow_filter=True` still works
    result = (
        pl.scan_pyarrow_dataset(dataset, allow_pyarrow_filter=True)
        .filter(pl.col("price") > 15)
        .collect()
    )
    assert_frame_equal(result, expected)


def test_scan_pyarrow_dataset_filter_with_timezone_26029() -> None:
    table = pa.table(
        {
            "valid_from": [
                datetime(2025, 8, 26, 10, 0, 0, tzinfo=UTC),
                datetime(2025, 8, 26, 11, 0, 0, tzinfo=UTC),
            ],
            "valid_to": [
                datetime(2025, 8, 26, 12, 0, 0, tzinfo=UTC),
                datetime(2025, 8, 26, 13, 0, 0, tzinfo=UTC),
            ],
            "value": [1, 2],
        }
    )
    dataset = ds.dataset(table)

    lower_bound_time = datetime(2025, 8, 26, 11, 30, 0, tzinfo=UTC)
    lf = pl.scan_pyarrow_dataset(dataset).filter(
        (pl.col("valid_from") <= lower_bound_time)
        & (pl.col("valid_to") > lower_bound_time)
    )

    assert_frame_equal(lf.collect(), pl.DataFrame(table))


def _pyarrow_scan_matches_eager(
    df: pl.DataFrame,
    predicate: pl.Expr,
    capfd: pytest.CaptureFixture[str] | None = None,
) -> None:
    dataset = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )
    for expr in (predicate, ~predicate):
        if capfd is not None:
            capfd.readouterr()
        result = dataset.filter(expr).collect()
        if capfd is not None:
            log = capfd.readouterr().err
            assert "converted pyarrow predicate: <pyarrow.compute.Expression " in log
            assert "residual predicate: None" in log
        assert_frame_equal(result, df.filter(expr))


def test_pyarrow_dataset_zoned_literal_is_the_same_instant(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    ny = "America/New_York"
    df = pl.DataFrame(
        {
            "ts": pl.Series(
                [
                    datetime(2024, 1, 2, 16),
                    datetime(2024, 1, 2, 17),
                    datetime(2024, 3, 10, 6),  # 01:00 EST, before the DST change
                    datetime(2024, 3, 10, 7),  # 03:00 EDT, the next local hour
                ]
            )
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(ny)
        }
    )
    literals = [
        datetime(2024, 1, 2, 12, tzinfo=ZoneInfo(ny)),
        datetime(2024, 3, 10, 3, tzinfo=ZoneInfo(ny)),
    ]
    for literal in literals:
        _pyarrow_scan_matches_eager(df, pl.col("ts") == literal, capfd)
        _pyarrow_scan_matches_eager(df, pl.col("ts") < literal, capfd)
    _pyarrow_scan_matches_eager(df, pl.col("ts").is_in(literals), capfd)


@pytest.mark.parametrize(
    ("unit", "value"), [("us", 253_402_387_200_000_000), ("ns", 1)]
)
def test_pyarrow_dataset_zoned_literal_preserves_arrow_value(
    unit: TimeUnit,
    value: int,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    # The first instant is outside Python datetime's year range, the second
    # is between two whole microseconds.
    dtype = pl.Datetime(unit, "America/New_York")
    df = pl.DataFrame({"ts": pl.Series([0, value, None], dtype=dtype)})
    column = pl.col("ts")
    _pyarrow_scan_matches_eager(df, column == pl.lit(value, dtype), capfd)
    haystack = pl.Series([value, None], dtype=dtype)
    _pyarrow_scan_matches_eager(
        df, column.is_in(pl.lit(haystack).implode(), nulls_equal=True), capfd
    )


@pytest.mark.parametrize("zone", [None, "UTC"])
def test_pyarrow_dataset_arrow_seconds_comparisons_use_imported_values(
    zone: str | None,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    # This Arrow value imports as 0 ms, so Arrow cannot compare the raw seconds
    # directly or safely promote them to milliseconds.
    table = pa.table(
        {
            "t": pa.array([2**61, 1, 2, None], type=pa.timestamp("s", zone)),
            "id": [0, 1, 2, 3],
        }
    )
    scan = pl.scan_pyarrow_dataset(ds.dataset(table))
    df = pl.from_arrow(table)
    dtype = pl.Datetime("ms", zone)
    column = pl.col("t")
    zero = pl.lit(0, dtype)
    one_second = pl.lit(1000, dtype)
    large_bound = pl.lit(253_402_300_800_001, dtype)
    for predicate in (
        column == zero,
        column < one_second,
        column < large_bound,
        column.is_between(zero, one_second),
        column.is_in(pl.lit(pl.Series([0], dtype=dtype)).implode()),
    ):
        capfd.readouterr()
        result = scan.filter(predicate).collect()
        assert (
            "converted pyarrow predicate: <conversion failed>" in capfd.readouterr().err
        )
        assert_frame_equal(result, df.filter(predicate))

    predicate = (column < large_bound) & (pl.col("id") > 0)
    result = scan.filter(predicate).collect()
    assert "converted pyarrow predicate: <pyarrow.compute.Expression (id > 0)>" in (
        capfd.readouterr().err
    )
    assert_frame_equal(result, df.filter(predicate))

    result = scan.filter(column.is_null()).collect()
    log = capfd.readouterr().err
    assert "converted pyarrow predicate: <pyarrow.compute.Expression is_null(t" in log
    assert "residual predicate: None" in log
    assert_frame_equal(result, df.filter(column.is_null()))


class _TimestampExtension(pa.ExtensionType):
    def __init__(self, storage_type: pa.DataType) -> None:
        super().__init__(storage_type, "tests.timestamp")

    def __arrow_ext_serialize__(self) -> bytes:
        return b""

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> _TimestampExtension:
        return cls(storage_type)


@pytest.mark.parametrize("unit", ["ms", "us"])
def test_pyarrow_dataset_extension_timestamp_zoned_comparisons_stay_in_polars(
    unit: TimeUnit,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    # PyArrow has no kernel comparing an extension type to its timestamp storage.
    storage = pa.array([1, 2, 3, None], type=pa.timestamp(unit, "UTC"))
    ext = pa.ExtensionArray.from_storage(_TimestampExtension(storage.type), storage)
    table = pa.table({"t": ext, "id": [0, 1, 2, 3]})
    scan = pl.scan_pyarrow_dataset(ds.dataset(table))
    df = pl.from_arrow(table)
    one = pl.lit(1, pl.Datetime(unit, "UTC"))
    for predicate in (pl.col("t") == one, pl.col("t") > one, pl.col("t").is_null()):
        capfd.readouterr()
        result = scan.filter(predicate).collect()
        assert_frame_equal(result, df.filter(predicate))
    # The id predicate is still pushed next to the guarded comparison.
    predicate = (pl.col("t") > one) & (pl.col("id") > 0)
    capfd.readouterr()
    result = scan.filter(predicate).collect()
    log = capfd.readouterr().err
    assert "converted pyarrow predicate: <pyarrow.compute.Expression (id > 0)>" in log
    assert_frame_equal(result, df.filter(predicate))


def test_pyarrow_dataset_extension_date_comparisons_stay_in_polars() -> None:
    class DateExtension(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.date32(), "tests.date")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(
            cls, storage_type: pa.DataType, serialized: bytes
        ) -> DateExtension:
            return cls()

    storage = pa.array([date(2024, 1, 1), date(2024, 1, 2), None], pa.date32())
    table = pa.table(
        {"d": pa.ExtensionArray.from_storage(DateExtension(), storage), "id": [0, 1, 2]}
    )
    scan = pl.scan_pyarrow_dataset(ds.dataset(table))
    df = pl.from_arrow(table)
    for predicate in (
        pl.col("d") == date(2024, 1, 2),
        pl.col("d") > date(2024, 1, 1),
    ):
        assert_frame_equal(scan.filter(predicate).collect(), df.filter(predicate))


@pytest.mark.parametrize("unit", ["ms", "us"])
def test_pyarrow_dataset_extension_timestamp_unzoned_comparisons_stay_in_polars(
    unit: TimeUnit,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    storage = pa.array([1, 2, 3, None], type=pa.timestamp(unit))
    ext = pa.ExtensionArray.from_storage(_TimestampExtension(storage.type), storage)
    table = pa.table({"t": ext, "id": [0, 1, 2, 3]})
    scan = pl.scan_pyarrow_dataset(ds.dataset(table))
    df = pl.from_arrow(table)
    one = pl.lit(1, pl.Datetime(unit))
    for predicate in (pl.col("t") == one, pl.col("t") > one, pl.col("t").is_null()):
        result = scan.filter(predicate).collect()
        assert_frame_equal(result, df.filter(predicate))
    predicate = (pl.col("t") > one) & (pl.col("id") > 0)
    capfd.readouterr()
    result = scan.filter(predicate).collect()
    log = capfd.readouterr().err
    assert "converted pyarrow predicate: <pyarrow.compute.Expression (id > 0)>" in log
    assert_frame_equal(result, df.filter(predicate))


def test_scan_pyarrow_dataset_filter_slice_order() -> None:
    table = pa.table(
        {
            "index": [0, 1, 2],
            "year": [2025, 2026, 2026],
            "month": [0, 0, 0],
        }
    )
    dataset = ds.dataset(table)

    q = pl.scan_pyarrow_dataset(dataset).head(2).filter(pl.col("year") == 2026)

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"index": 1, "year": 2026, "month": 0}),
    )

    import pyarrow.compute as pc

    import polars.io.pyarrow_dataset.anonymous_scan

    # Test post-filter in engine: this tests the correct result.
    # Head is applied in scan_pyarrow, filter is applied in engine.
    assert_frame_equal(
        pl.scan_pyarrow_dataset(dataset).head(2).filter(pl.col.year == 2026).collect(),
        pl.DataFrame({"index": 1, "year": 2026, "month": 0}),
    )

    year_eq_2026 = pc.field("year") == 2026

    # Test post-filter in engine: this tests that the filter is not applied pyarrow.
    assert_frame_equal(
        polars.io.pyarrow_dataset.anonymous_scan._scan_pyarrow_dataset_impl(
            dataset,
            n_rows=2,
            predicate=year_eq_2026,
            with_columns=None,
        )[0].__next__(),
        pl.DataFrame({"index": [0, 1], "year": [2025, 2026], "month": [0, 0]}),
    )

    # Head is applied in _scan_pyarrow
    assert_frame_equal(
        pl.concat(
            polars.io.pyarrow_dataset.anonymous_scan._scan_pyarrow_dataset_impl(
                dataset,
                n_rows=1,
                predicate=None,
                with_columns=None,
                allow_pyarrow_filter=False,
            )[0]
        ),
        pl.DataFrame({"index": 0, "year": 2025, "month": 0}),
    )

    assert not polars.io.pyarrow_dataset.anonymous_scan._scan_pyarrow_dataset_impl(
        dataset,
        n_rows=0,
        predicate=year_eq_2026,
        with_columns=None,
        allow_pyarrow_filter=False,
    )[1]


@pytest.mark.write_disk
def test_arrow_predicate_conversions(tmp_path: Path) -> None:
    """Test that various arrow predicates are correctly converted and pushed down."""
    # Create test data with various data types
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "value": [10, 20, 30, 40, 50],
            "name": ["a", "b", "c", "d", "e"],
            "is_active": [True, False, True, False, True],
        }
    )

    file_path = tmp_path / "test_predicates.ipc"
    # array_filter can't handle string_view
    df.write_ipc(file_path, compat_level=pl.CompatLevel.oldest())

    # Test simple equality comparison
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("id") == 2),
        n_expected=1,
        check_predicate_pushdown=True,
    )

    # Test greater than comparison
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("value") > 25),
        n_expected=3,
        check_predicate_pushdown=True,
    )

    # Test less than or equal comparison
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("value") <= 20),
        n_expected=2,
        check_predicate_pushdown=True,
    )

    # Test boolean column filter
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(pl.col("is_active")),
        n_expected=3,
        check_predicate_pushdown=True,
    )

    # Test NOT filter
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter(~pl.col("is_active")),
        n_expected=2,
        check_predicate_pushdown=True,
    )

    # Test AND logic
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter((pl.col("id") > 2) & (pl.col("value") < 45)),
        n_expected=2,
        check_predicate_pushdown=True,
    )

    # Test OR logic
    helper_dataset_test(
        file_path,
        lambda lf: lf.filter((pl.col("id") == 1) | (pl.col("id") == 5)),
        n_expected=2,
        check_predicate_pushdown=True,
    )

    # Test is_null
    df_with_nulls = pl.DataFrame(
        {
            "id": [1, 2, None, 4],
            "value": [10, None, 30, 40],
        }
    )
    file_path_nulls = tmp_path / "test_nulls.ipc"
    df_with_nulls.write_ipc(file_path_nulls)

    helper_dataset_test(
        file_path_nulls,
        lambda lf: lf.filter(pl.col("id").is_null()),
        n_expected=1,
        check_predicate_pushdown=True,
    )

    helper_dataset_test(
        file_path_nulls,
        lambda lf: lf.filter(pl.col("id").is_not_null()),
        n_expected=3,
        check_predicate_pushdown=True,
    )


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pl.Float64, [None, 1.0, float("nan"), 3.0]),
        (pl.UInt64, [None, 0, 2**64 - 1]),
        (pl.Null, [None, None]),
    ],
)
@pytest.mark.parametrize(
    ("predicate", "pyarrow_repr"),
    [
        (pl.col("value").is_nan(), "is_nan(value)"),
        (pl.col("value").is_not_nan(), "invert(is_nan(value))"),
    ],
)
def test_pyarrow_dataset_nan_predicate_pushdown(
    dtype: type[pl.DataType],
    values: list[float | int | None],
    predicate: pl.Expr,
    pyarrow_repr: str,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    df = pl.DataFrame({"value": pl.Series(values, dtype=dtype)})
    dset = ds.dataset(df.to_arrow())

    capfd.readouterr()
    actual = pl.scan_pyarrow_dataset(dset).filter(predicate).collect()
    capture = capfd.readouterr().err

    assert (
        f"converted pyarrow predicate: <pyarrow.compute.Expression {pyarrow_repr}>, "
        "residual predicate: None"
    ) in capture
    assert_frame_equal(actual, df.filter(predicate))


@pytest.mark.parametrize("method", ["is_nan", "is_not_nan"])
def test_pyarrow_dataset_nan_decimal_rejected(method: str) -> None:
    df = pl.DataFrame({"value": pl.Series([None, 1, 2], dtype=pl.Decimal(10, 1))})
    dset = ds.dataset(df.to_arrow())
    predicate = getattr(pl.col("value"), method)()

    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match=rf"`{method}` operation not supported for dtype `decimal",
    ):
        pl.scan_pyarrow_dataset(dset).filter(predicate).collect()


def test_pyarrow_dataset_millisecond_literal_does_not_wrap(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    # Multiplying this value by 1000 wraps to 1000 us, or 1 ms.
    value = 2**61 + 1
    dtype = pl.Datetime("ms")
    df = pl.DataFrame({"t": pl.Series([1, value, None], dtype=dtype)})
    _pyarrow_scan_matches_eager(df, pl.col("t") == pl.lit(value, dtype), capfd)
    haystack = pl.Series([value, None], dtype=dtype)
    _pyarrow_scan_matches_eager(
        df, pl.col("t").is_in(pl.lit(haystack).implode(), nulls_equal=True), capfd
    )


@pytest.mark.parametrize(("unit", "first_tick"), [("us", 1_000), ("ns", 1_000_000)])
def test_pyarrow_dataset_millisecond_literal_against_finer_column(
    unit: TimeUnit,
    first_tick: int,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    df = pl.DataFrame(
        {
            "t": pl.Series(
                [first_tick, first_tick + 1, 2 * first_tick], dtype=pl.Datetime(unit)
            )
        }
    )
    # The comparison includes the entire first millisecond, even for a
    # nanosecond column. An unrepresentable literal must compare without overflow.
    col = pl.col("t")
    dtype = pl.Datetime("ms")
    _pyarrow_scan_matches_eager(df, col == pl.lit(1, dtype), capfd)
    _pyarrow_scan_matches_eager(df, col == pl.lit(2**61 + 1, dtype))


@pytest.mark.parametrize(
    ("arrow_type", "values", "member"),
    [
        # Arrow date64 stores whole days. 10000-01-01 midnight must not match
        # the millisecond after it.
        (pa.date64(), [253_402_300_800_000, None], 253_402_300_800_001),
        # Polars imports this many seconds as 0 ms after the i64 scaling wraps.
        (pa.timestamp("s"), [2**61, 1, None], 0),
    ],
)
def test_pyarrow_dataset_normalized_millisecond_membership(
    arrow_type: pa.DataType,
    values: list[int | None],
    member: int,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    table = pa.table({"t": pa.array(values, type=arrow_type)})
    haystack = pl.Series([member, None], dtype=pl.Datetime("ms"))
    predicate = pl.col("t").is_in(pl.lit(haystack).implode(), nulls_equal=True)
    df = pl.from_arrow(table)
    scan = pl.scan_pyarrow_dataset(ds.dataset(table))
    for expr in (predicate, ~predicate):
        capfd.readouterr()
        result = scan.filter(expr).collect()
        log = capfd.readouterr().err
        assert "converted pyarrow predicate: <conversion failed>" in log
        assert_frame_equal(result, df.filter(expr))


@pytest.mark.write_disk
@pytest.mark.parametrize("zone", [None, "UTC"])
def test_pyarrow_dataset_native_millisecond_membership_pruning(
    zone: str | None,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    dtype = pl.Datetime("ms", zone)
    df = pl.DataFrame({"t": pl.Series([1, 2, 3, 4], dtype=dtype)})
    path = tmp_path / "timestamps.parquet"
    df.write_parquet(path, row_group_size=1)
    dataset = ds.dataset(path, format="parquet")

    arrow_dtype = pa.timestamp("ms", zone)
    arrow_predicate = ds.field("t").isin(pa.array([3], type=arrow_dtype))
    fragment = next(dataset.get_fragments())
    assert isinstance(fragment, ds.ParquetFileFragment)
    assert fragment.num_row_groups == 4
    groups = fragment.split_by_row_group(filter=arrow_predicate)
    assert [group.id for subfragment in groups for group in subfragment.row_groups] == [
        2
    ]

    haystack = pl.Series([3], dtype=dtype)
    predicate = pl.col("t").is_in(pl.lit(haystack).implode())
    result = pl.scan_pyarrow_dataset(dataset).filter(predicate).collect()
    log = capfd.readouterr().err
    expected_predicate = repr(arrow_predicate).replace("\n", " ")
    assert f"converted pyarrow predicate: {expected_predicate}" in log
    assert "residual predicate: None" in log
    assert_frame_equal(result, df.slice(2, 1))


def test_pyarrow_dataset_streaming_source() -> None:
    df = pl.DataFrame({"item": ["foo", "bar", "baz"], "price": [10.0, 20.0, 30.0]})
    dataset = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )
    assert "streaming-python-scan" in dataset.select(pl.all()).show_graph(
        engine="streaming", plan_stage="physical", raw_output=True
    )


def test_pyarrow_dataset_residual_predicate() -> None:
    df = pl.DataFrame({"item": ["doo", None, "baz", None], "price": [1, 2, 3, 4]})
    dataset = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )

    # The first expression is not convertible to pyarrow
    assert dataset.filter(
        pl.col("item").str.head(2).is_in(["do"]) & (pl.col("price") <= 2)
    ).collect().to_dict(as_series=False) == {"item": ["doo"], "price": [1]}


def test_pyarrow_dataset_is_in_other_time_zone(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    # 01:00 UTC and 02:00 in Amsterdam are the same instant. The haystack is
    # converted to the column's zone, so pyarrow compares like dtypes.
    df = pl.DataFrame(
        {"t": pl.Series([datetime(2020, 1, 1, 1)]).dt.replace_time_zone("UTC")}
    )
    dset = ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    haystack = pl.Series([datetime(2020, 1, 1, 2)]).dt.replace_time_zone(
        "Europe/Amsterdam"
    )
    q = pl.scan_pyarrow_dataset(dset).filter(
        pl.col("t").is_in(pl.lit(haystack).implode())
    )

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    assert "value_set=timestamp[us, tz=UTC]" in capture
    assert "residual predicate: None" in capture
    assert_frame_equal(result, df)


def test_pyarrow_dataset_categorical_literal() -> None:
    df = pl.DataFrame({"s": ["a", "b"]})
    dataset = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )

    for dtype in [pl.Categorical(), pl.Enum(["a", "b"])]:
        for predicate in [
            pl.col("s") == pl.lit("a", dtype),
            pl.col("s") < pl.lit("b", dtype),
        ]:
            assert_frame_equal(dataset.filter(predicate).collect(), df.head(1))


def _pyarrow_pushed(
    df: pl.DataFrame, predicate: pl.Expr, capfd: pytest.CaptureFixture[str]
) -> bool:
    dataset = pl.scan_pyarrow_dataset(
        ds.dataset(df.to_arrow(compat_level=pl.CompatLevel.oldest()))
    )
    capfd.readouterr()
    result = dataset.filter(predicate).collect()
    capture = capfd.readouterr().err
    assert_frame_equal(result, df.filter(predicate))
    return "residual predicate: None" in capture


def test_pyarrow_dataset_zone_mismatch_raises_like_polars() -> None:
    df = pl.DataFrame({"ts": pl.Series([datetime(2024, 1, 2, 17)])}).with_columns(
        pl.col("ts").dt.replace_time_zone("UTC")
    )
    literal = datetime(2024, 1, 2, 12, tzinfo=ZoneInfo("America/New_York"))
    dataset = pl.scan_pyarrow_dataset(ds.dataset(df.to_arrow()))
    with pytest.raises(pl.exceptions.SchemaError):
        df.filter(pl.col("ts") == literal)
    with pytest.raises(pl.exceptions.SchemaError):
        dataset.filter(pl.col("ts") == literal).collect()


def test_pyarrow_dataset_float_comparisons_order_nan_like_polars(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    nan = float("nan")
    inf = float("inf")
    df = pl.DataFrame(
        {"f": [nan, -0.0, 0.0, 1.0, None, inf, -inf], "i": [1, 2, 3, 4, 5, 6, 7]},
        schema={"f": pl.Float64, "i": pl.Int64},
    )
    f = pl.col("f")

    # Comparisons with a number or NaN literal, on either side, are pushed in a form
    # that matches Polars (NaN is the largest value and equal to itself) for NaN, null
    # and numbers, also under `~`.
    for c in [0.0, inf, nan]:
        for pred in [
            f < c,
            f <= c,
            f == c,
            f != c,
            f > c,
            f >= c,
            pl.lit(c) < f,
            pl.lit(c) <= f,
            pl.lit(c) == f,
            pl.lit(c) != f,
            pl.lit(c) > f,
            pl.lit(c) >= f,
        ]:
            _pyarrow_scan_matches_eager(df, pred)
            assert _pyarrow_pushed(df, pred, capfd), pred

    df32 = df.with_columns(pl.col("f").cast(pl.Float32))
    for pred in [f > 0.5, f >= nan, f < nan, f == nan, f != nan, f > nan, f <= nan]:
        _pyarrow_scan_matches_eager(df32, pred)
        assert _pyarrow_pushed(df32, pred, capfd), pred

    # `is_between` with non-NaN bounds is false for NaN in every closed mode.
    closed_modes: list[ClosedInterval] = ["both", "left", "right", "none"]
    for closed in closed_modes:
        pred = f.is_between(0.0, 1.0, closed=closed)
        _pyarrow_scan_matches_eager(df, pred)
        assert _pyarrow_pushed(df, pred, capfd), pred

    # Everything else with a float operand stays in the engine.
    for pred in [f.is_between(0.0, nan), f < pl.col("f")]:
        _pyarrow_scan_matches_eager(df, pred)
        assert not _pyarrow_pushed(df, pred, capfd), pred


def test_pyarrow_predicate_string_float_comparisons_match_polars() -> None:
    nan = float("nan")
    inf = float("inf")
    df = pl.DataFrame(
        {"f": [nan, -0.0, 0.0, 1.0, None, inf, -inf]}, schema={"f": pl.Float64}
    )
    table = df.to_arrow(compat_level=pl.CompatLevel.oldest())
    f = pl.col("f")

    def string_filter(pred: pl.Expr) -> pl.DataFrame:
        text = pred._pyexpr.to_pyarrow_predicate(df.schema, list_limit=None)
        assert text is not None, pred
        return pl.DataFrame(table.filter(eval(text, {"pa": pa})))

    # `inf` has no Python literal, so only 0.0 and NaN are rendered.
    for c in [0.0, nan]:
        for pred in [
            f > c,
            f >= c,
            f < c,
            f <= c,
            f == c,
            f != c,
            pl.lit(c) < f,
            pl.lit(c) >= f,
        ]:
            assert_frame_equal(string_filter(pred), df.filter(pred))
            assert_frame_equal(string_filter(~pred), df.filter(~pred))

    # A NaN bound is not a Python literal.
    pred = f.is_between(0.0, nan)
    assert pred._pyexpr.to_pyarrow_predicate(df.schema, list_limit=None) is None


def test_pyarrow_predicate_string_float_column_comparison_declined() -> None:
    schema = {"a": pl.Float64, "b": pl.Float64}
    a, b = pl.col("a"), pl.col("b")

    # PyArrow never matches NaN, so neither side can be pushed down unless the
    # other is a non-NaN literal.
    for pred in [a > b, a >= b, b < a, a == b, a != b]:
        assert pred._pyexpr.to_pyarrow_predicate(schema, list_limit=None) is None


def test_pyarrow_dataset_integer_bitwise_stays_in_polars() -> None:
    df = pl.DataFrame({"i": [1, 2, 3, 4, 5]})
    for predicate in [
        (pl.col("i") & 1) == 1,
        (pl.col("i") | 1) == 3,
        (~pl.col("i")) == -2,
    ]:
        _pyarrow_scan_matches_eager(df, predicate)


def test_pyarrow_predicate_string_integer_bitwise_declined() -> None:
    schema = {"k": pl.Int64, "b": pl.Boolean}
    k, b = pl.col("k"), pl.col("b")

    # PyArrow's boolean kernels reject integers, so these stay in Polars.
    for pred in [(k & 1) == 1, (k | 0) > 2, ~k == -2, (k & k) == 1]:
        assert pred._pyexpr.to_pyarrow_predicate(schema, list_limit=None) is None, pred
    for pred in [b & b, b | (k > 1), ~b]:
        assert pred._pyexpr.to_pyarrow_predicate(schema, list_limit=None) is not None
