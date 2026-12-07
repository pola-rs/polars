from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_temporal_matches(report, expected):
    for key in ("schema_records", "records"):
        query = report["schemas" if key == "schema_records" else "collects"]
        records = {r["output"]: r for r in report[key] if r["query"] == query}
        assert records.keys() == expected.keys()
        for name, metadata in expected.items():
            record = records[name]
            assert record["family"] == "temporal"
            assert record["oracle"] == record["planned"] == metadata
            assert record["plan_matches"] is True
            if key == "records":
                assert record["actual"] == metadata
                assert record["actual_matches"] is True


def test_calendar_and_clock_widths(shadow_report):
    frame = pl.LazyFrame({"d": [date(2024, 2, 29)], "t": [time(13, 14, 15, 123456)]})
    d, t = pl.col("d").dt, pl.col("t").dt
    fields = {
        "millennium": (d.millennium(), pl.Int32, "Int32", 3),
        "century": (d.century(), pl.Int32, "Int32", 21),
        "year": (d.year(), pl.Int32, "Int32", 2024),
        "iso_year": (d.iso_year(), pl.Int32, "Int32", 2024),
        "leap": (d.is_leap_year(), pl.Boolean, "Boolean", True),
        "quarter": (d.quarter(), pl.Int8, "Int8", 1),
        "month": (d.month(), pl.Int8, "Int8", 2),
        "days_in_month": (d.days_in_month(), pl.Int8, "Int8", 29),
        "week": (d.week(), pl.Int8, "Int8", 9),
        "weekday": (d.weekday(), pl.Int8, "Int8", 4),
        "day": (d.day(), pl.Int8, "Int8", 29),
        "ordinal": (d.ordinal_day(), pl.Int16, "Int16", 60),
        "date": (d.date(), pl.Date, "Date", date(2024, 2, 29)),
        "hour": (t.hour(), pl.Int8, "Int8", 13),
        "minute": (t.minute(), pl.Int8, "Int8", 14),
        "second": (t.second(), pl.Int8, "Int8", 15),
        "millisecond": (t.millisecond(), pl.Int32, "Int32", 123),
        "microsecond": (t.microsecond(), pl.Int32, "Int32", 123456),
        "nanosecond": (t.nanosecond(), pl.Int32, "Int32", 123456000),
        "time": (t.time(), pl.Time, "Time", time(13, 14, 15, 123456)),
        "formatted": (d.to_string("iso"), pl.String, "String", "2024-02-29"),
    }
    query = frame.select(**{name: expr for name, (expr, _, _, _) in fields.items()})
    assert query.collect_schema() == {
        name: dtype for name, (_, dtype, _, _) in fields.items()
    }
    assert query.collect().row(0, named=True) == {
        name: value for name, (_, _, _, value) in fields.items()
    }
    report = shadow_report()
    assert_temporal_matches(report, {name: v[2] for name, v in fields.items()})
    assert report["records"][-1]["parameters"] == {"format": "iso"}


def test_calendar_transforms_and_series_literal(shadow_report):
    query = pl.LazyFrame({"d": [date(2024, 2, 16)], "month": ["1mo"]}).select(
        truncated=pl.col("d").dt.truncate("1mo"),
        rounded=pl.col("d").dt.round("1mo"),
        offset=pl.col("d").dt.offset_by(pl.col("month")),
        month_start=pl.col("d").dt.month_start(),
        month_end=pl.col("d").dt.month_end(),
        replaced=pl.col("d").dt.replace(day=29, hour=200),
        combined=pl.col("d").dt.combine(pl.lit(pl.Series([time(2, 30)])), "ms"),
    )
    expected = dict.fromkeys(
        ("truncated", "rounded", "offset", "month_start", "month_end", "replaced"),
        pl.Date,
    )
    expected["combined"] = pl.Datetime("ms")
    assert query.collect_schema() == expected
    assert query.collect().row(0, named=True) == {
        "truncated": date(2024, 2, 1),
        "rounded": date(2024, 3, 1),
        "offset": date(2024, 3, 16),
        "month_start": date(2024, 2, 1),
        "month_end": date(2024, 2, 29),
        "replaced": date(2024, 2, 29),
        "combined": datetime(2024, 2, 16, 2, 30),
    }
    report = shadow_report()
    metadata = dict.fromkeys(expected, "Date")
    metadata["combined"] = {"Datetime": ["ms", None]}
    assert_temporal_matches(report, metadata)
    replace, combine = report["records"][-2:]
    assert replace["inputs"][3] == {"int": "29"}
    assert replace["inputs"][4] == {"int": "200"}
    assert combine["inputs"][1] == {"series": "Time"}
    assert combine["parameters"] == {"time_unit": "ms"}


def test_duration_constructor_and_total_modes(shadow_report):
    frame = pl.LazyFrame({"seconds": [1.5]})
    duration = pl.duration(seconds="seconds", time_unit="ms")
    query = frame.select(
        duration=duration,
        whole=duration.dt.total_seconds(),
        fractional=duration.dt.total_seconds(fractional=True),
        nanos=duration.dt.cast_time_unit("ns"),
    )
    assert query.collect_schema() == {
        "duration": pl.Duration("ms"),
        "whole": pl.Int64,
        "fractional": pl.Float64,
        "nanos": pl.Duration("ns"),
    }
    assert query.collect().row(0) == (
        timedelta(milliseconds=1500),
        1,
        1.5,
        timedelta(milliseconds=1500),
    )
    report = shadow_report()
    assert_temporal_matches(
        report,
        {
            "duration": {"Duration": "ms"},
            "whole": "Int64",
            "fractional": "Float64",
            "nanos": {"Duration": "ns"},
        },
    )
    duration, whole, fractional, nanos = report["records"]
    assert duration["inputs"][0] == {"int": "0"}
    assert duration["parameters"] == {"time_unit": "ms"}
    assert whole["parameters"] == {"fractional": False}
    assert fractional["parameters"] == {"fractional": True}
    assert nanos["parameters"] == {"time_unit": "ns"}


def test_named_time_zones_and_wall_clock(shadow_report):
    ny = ZoneInfo("America/New_York")
    paris = ZoneInfo("Europe/Paris")
    source = datetime(2024, 7, 1, 8, 15, tzinfo=ny)
    frame = pl.LazyFrame(
        {"ts": [source]}, schema={"ts": pl.Datetime("ms", "America/New_York")}
    )
    ts = pl.col("ts").dt
    query = frame.select(
        converted=ts.convert_time_zone("Europe/Paris"),
        naive=ts.replace_time_zone(None, non_existent="null"),
        scaled=ts.cast_time_unit("us"),
        utc_offset=ts.base_utc_offset(),
        dst_offset=ts.dst_offset(),
        date=ts.date(),
        time=ts.time(),
        replaced=ts.replace(minute=29),
    )
    assert query.collect_schema() == {
        "converted": pl.Datetime("ms", "Europe/Paris"),
        "naive": pl.Datetime("ms"),
        "scaled": pl.Datetime("us", "America/New_York"),
        "utc_offset": pl.Duration("ms"),
        "dst_offset": pl.Duration("ms"),
        "date": pl.Date,
        "time": pl.Time,
        "replaced": pl.Datetime("ms", "America/New_York"),
    }
    assert query.collect().row(0) == (
        datetime(2024, 7, 1, 14, 15, tzinfo=paris),
        datetime(2024, 7, 1, 8, 15),
        source,
        timedelta(hours=-5),
        timedelta(hours=1),
        date(2024, 7, 1),
        time(8, 15),
        datetime(2024, 7, 1, 8, 29, tzinfo=ny),
    )
    report = shadow_report()
    assert_temporal_matches(
        report,
        {
            "converted": {"Datetime": ["ms", "Europe/Paris"]},
            "naive": {"Datetime": ["ms", None]},
            "scaled": {"Datetime": ["us", "America/New_York"]},
            "utc_offset": {"Duration": "ms"},
            "dst_offset": {"Duration": "ms"},
            "date": "Date",
            "time": "Time",
            "replaced": {"Datetime": ["ms", "America/New_York"]},
        },
    )
    converted, naive, *_ = (
        r for r in report["records"] if r["query"] == report["collects"]
    )
    assert converted["parameters"] == {"time_zone": "Europe/Paris"}
    assert naive["parameters"] == {"time_zone": None, "non_existent": "null"}


def test_datetime_constructor_unaliased(shadow_report):
    query = pl.LazyFrame({"year": [2024]}, schema={"year": pl.Int16}).select(
        pl.datetime(
            "year",
            2,
            29,
            time_unit="ms",
            time_zone="Europe/Paris",
        )
    )
    assert query.collect_schema() == {"year": pl.Datetime("ms", "Europe/Paris")}
    assert query.collect().item() == datetime(
        2024, 2, 29, tzinfo=ZoneInfo("Europe/Paris")
    )
    report = shadow_report()
    assert_temporal_matches(report, {"year": {"Datetime": ["ms", "Europe/Paris"]}})
    (record,) = report["records"]
    assert record["parameters"] == {"time_unit": "ms", "time_zone": "Europe/Paris"}
    assert record["inputs"][1:3] == [{"int": "2"}, {"int": "29"}]


def test_boundary_counts_and_timestamp(shadow_report):
    frame = pl.LazyFrame(
        {
            "start": [date(1970, 1, 2)],
            "end": [datetime(1970, 2, 1)],
            "before": [time(12, 59, 59)],
            "after": [time(13)],
            "missing": [None],
        },
        schema={
            "start": pl.Date,
            "end": pl.Datetime("ms"),
            "before": pl.Time,
            "after": pl.Time,
            "missing": pl.Null,
        },
    )
    query = frame.select(
        months=pl.date_diff("start", "end", "month"),
        hours=pl.date_diff("before", "after", "hour"),
        missing=pl.date_diff("missing", "end", "day"),
        timestamp=pl.col("start").dt.timestamp("ms"),
    )
    expected = dict.fromkeys(("months", "hours", "missing", "timestamp"), pl.Int64)
    assert query.collect_schema() == expected
    assert query.collect().row(0) == (1, 1, None, 86_400_000)
    report = shadow_report()
    assert_temporal_matches(report, dict.fromkeys(expected, "Int64"))
    months, hours, _, timestamp = report["records"]
    assert months["operation"] == hours["operation"] == "date_diff"
    assert months["parameters"] == {"unit": "month"}
    assert hours["parameters"] == {"unit": "hour"}
    assert timestamp["operation"] == "dt.timestamp(ms)"
    assert timestamp["parameters"] == {"time_unit": "ms"}


def test_unsupported_is_not_rejection(shadow_report):
    frame = pl.LazyFrame({"day": [date(1970, 1, 2)], "ticks": [1]})
    query = frame.select(
        custom=pl.col("day").dt.to_string("%F"),
        physical=pl.col("ticks").dt.timestamp("ms"),
        combined=pl.col("day").dt.combine(pl.col("ticks"), "ms"),
    )
    assert query.collect_schema() == {
        "custom": pl.String,
        "physical": pl.Int64,
        "combined": pl.Datetime("ms"),
    }
    assert query.collect().row(0) == (
        "1970-01-02",
        1,
        datetime(1970, 1, 2, microsecond=1000),
    )
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert [r["output"] for r in records] == ["custom", "physical", "combined"]
        for r in records:
            assert r["oracle"] is None
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["plan_matches"] is None and r["actual_matches"] is None


def test_invalid_cast_time_unit_has_no_planned_field(shadow_report):
    query = pl.LazyFrame({"d": [date(2024, 1, 1)]}).select(
        pl.col("d").dt.cast_time_unit("ms")
    )
    with pytest.raises(
        pl.exceptions.PolarsError, match="expected duration or datetime"
    ):
        query.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["phase"] == "planning" and record["planned"] is None


def test_invalid_dtype_can_pass_legacy_planning(shadow_report):
    query = pl.LazyFrame({"x": [1]}).select(pl.col("x").dt.year())
    with pytest.raises(pl.exceptions.PolarsError, match="not supported"):
        query.collect()
    (record,) = shadow_report()["records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] == "Int32"
    assert record["phase"] == "planned" and record["actual"] is None


@pytest.mark.parametrize(
    ("left", "right", "unit", "error"),
    [
        (time(1), time(2), "day", pl.exceptions.InvalidOperationError),
        (1, 2, "day", pl.exceptions.InvalidOperationError),
        (date(2024, 1, 1), time(2), "hour", pl.exceptions.SchemaError),
    ],
)
def test_date_diff_invalid_domains_get_planned_field(
    shadow_report, left, right, unit, error
):
    with pytest.raises(error):
        pl.select(pl.date_diff(pl.lit(left), pl.lit(right), unit))
    (r,) = shadow_report()["records"]
    assert r["operation"] == "date_diff" and r["parameters"] == {"unit": unit}
    assert r["diagnostic_kind"] == "Invalid" and r["planned"] == "Int64"
    assert r["phase"] == "planned" and r["actual"] is None
