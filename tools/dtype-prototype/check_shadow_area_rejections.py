from datetime import date, datetime, timedelta

import polars as pl
import pytest
from area_rejections import entries
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414
from shadow_exceptions import _key, known_exception


def _assert_reviewed(shadow_report, operation):
    (record,) = [r for r in shadow_report()["records"] if r["operation"] == operation]
    reference = known_exception(record)
    assert reference is not None, record
    assert [reason for reason, entry in entries() if _key(entry) == _key(record)] == [
        reference
    ], record
    assert record["phase"] == "planned"
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["actual"] is None


def test_zero_step_with_computed_int_range_start(shadow_report):
    q = pl.LazyFrame({"a": [1]}).select(pl.int_range(pl.col("a").first(), 10, 0))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="step must not be zero"
    ):
        q.collect()
    _assert_reviewed(shadow_report, "int_range")


@pytest.mark.parametrize(
    "operation", ["business_day_count", "add_business_days", "is_business_day"]
)
def test_empty_business_week(shadow_report, operation):
    day = date(2020, 1, 1)
    frame = pl.DataFrame({"start": [day], "end": [day], "date": [day], "n": [2]})
    mask = [False] * 7
    if operation == "business_day_count":
        expr = pl.business_day_count("start", "end", week_mask=mask)
    elif operation == "add_business_days":
        expr = pl.col("start").dt.add_business_days("n", week_mask=mask)
    else:
        expr = pl.col("date").dt.is_business_day(week_mask=mask)
    with pytest.raises(
        pl.exceptions.ComputeError, match="must have at least one business day"
    ):
        frame.select(expr)
    _assert_reviewed(shadow_report, operation)


def test_business_day_offset_cannot_start_from_duration(shadow_report):
    frame = pl.DataFrame(
        {"start": [timedelta(days=1)]}, schema={"start": pl.Duration("us")}
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="expected date or datetime"
    ):
        frame.select(
            result=pl.col("start").dt.add_business_days(2, week_mask=[True] * 7)
        )
    _assert_reviewed(shadow_report, "add_business_days")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("name", "value", "dtype", "kind"),
    [
        ("a", datetime(2021, 1, 1), pl.Datetime("us"), "datetime"),
        ("", date(2020, 2, 28), pl.Date, "date"),
    ],
)
def test_temporal_pow_has_no_numeric_domain(
    shadow_report, name, value, dtype, kind, reverse
):
    series = pl.Series(name, [value], dtype=dtype)
    position = "exponent" if reverse else "base"
    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match=rf"`pow`.*`{kind}[^`]*` as {position}",
    ):
        (2**series) if reverse else (series**2)
    _assert_reviewed(shadow_report, "pow")


def test_null_pow_exponent_dtype_is_not_an_integer_exponent(shadow_report):
    series = pl.Series("", [1], dtype=pl.Int64)
    with pytest.raises(pl.exceptions.InvalidOperationError, match="`null` as exponent"):
        series ** pl.lit(None)
    _assert_reviewed(shadow_report, "pow")


@pytest.mark.parametrize(
    ("method", "value"), [("sin", "1"), ("cosh", date(1990, 2, 28))]
)
def test_trigonometric_dtype_rejection(shadow_report, method, value):
    series = pl.Series("a", [value])
    with pytest.raises(pl.exceptions.InvalidOperationError):
        getattr(series, method)()
    _assert_reviewed(shadow_report, method)


@pytest.mark.parametrize("closed", ["left", "none"])
def test_rolling_rank_needs_right_edge(shadow_report, closed):
    frame = pl.DataFrame({"values": [1], "dt": [datetime(2020, 1, 1)]})
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="closed on the right side"
    ):
        frame.select(rank=pl.col("values").rolling_rank_by("dt", "2d", closed=closed))
    _assert_reviewed(shadow_report, "rolling_rank_by")


def test_rolling_index_does_not_accept_int16(shadow_report):
    frame = pl.DataFrame({"a": [1], "b": [4]}, schema={"a": pl.Int16, "b": pl.Int64})
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="unsupported data type: i16"
    ):
        frame.select(pl.col("b").rolling_min_by("a", "2i"))
    _assert_reviewed(shadow_report, "rolling_min_by")


@pytest.mark.parametrize("method", ["min", "sum"])
def test_rolling_count_window_does_not_accept_date_index(shadow_report, method):
    frame = pl.DataFrame({"a": [4], "b": [date(2020, 1, 1)]})
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="may not be a parsed integer"
    ):
        if method == "min":
            frame.select(pl.col("a").rolling_min_by("b", "2i"))
        else:
            frame.with_columns(pl.col("a").rolling_sum_by("b", "2i", closed="left"))
    _assert_reviewed(shadow_report, f"rolling_{method}_by")


def test_negative_rolling_window_size(shadow_report):
    frame = pl.LazyFrame({"ts": [datetime(2020, 1, 1)], "value": [1]})
    q = frame.select(pl.col("value").rolling_min_by("ts", "-1d", closed="left"))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="must be strictly positive"
    ):
        q.collect()
    _assert_reviewed(shadow_report, "rolling_min_by")


def test_area_rejections_are_keyed_to_exact_outcomes():
    cases = list(entries())
    assert len({_key(r) for _, r in cases}) == len(cases)
    for reason, record in cases:
        assert known_exception(record) == reason
        for edits in (
            {"root_count": 2},
            {"source": "schema", "engine": "schema", "error": None},
            {"phase": "returned", "actual": record["planned"], "error": None},
            {"inputs": [*record["inputs"], {"int": "99"}]},
            {"parameters": record["parameters"] | {"changed_control": True}},
            {"aliases": ["changed_alias"]},
            {"scope": "group_by"},
            {"error": "SchemaMismatch"},
        ):
            assert known_exception(record | edits) is None
