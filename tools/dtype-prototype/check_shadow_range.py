from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_range(report, variant, name, parameters):
    for lane in ("schema_records", "records"):
        (record,) = report[lane]
        assert record["operation"] == variant[0]
        assert record["family"] == "range"
        assert record["source_path"] == f"Expr.Function.Range.{variant[1]}"
        assert record["output"] == name
        assert record["diagnostic_kind"] is None
        assert record["plan_matches"] is True
        assert record["actual_matches"] is (True if lane == "records" else None)
        assert {k: record["parameters"][k] for k in parameters} == parameters
        if lane == "records":
            assert record["plan_actual_matches"] is True


def test_int_range_static_dtype_and_step(shadow_report):
    q = pl.LazyFrame({"unused": [0]}).select(
        pl.int_range(0, 5, 2, dtype=pl.UInt32).alias("out")
    )
    assert q.collect_schema() == {"out": pl.UInt32}
    out = q.collect()["out"]
    assert out.dtype == pl.UInt32 and out.to_list() == [0, 2, 4]
    assert_range(shadow_report(), ("int_range", "IntRange"), "out", {"step": 2})


def test_int_ranges_keeps_start_name_and_per_row_step(shadow_report):
    q = pl.LazyFrame({"start": [0, 2], "stop": [4, 5], "step": [2, 1]}).select(
        pl.int_ranges("start", "stop", "step", dtype=pl.UInt32)
    )
    expected = pl.List(pl.UInt32)
    assert q.collect_schema() == {"start": expected}
    out = q.collect()["start"]
    assert out.dtype == expected and out.to_list() == [[0, 2], [2, 3, 4]]
    assert_range(shadow_report(), ("int_ranges", "IntRanges"), "start", {})


def test_linear_space_is_not_a_list(shadow_report):
    q = pl.LazyFrame({"unused": [0]}).select(out=pl.linear_space(0, 4, 3))
    assert q.collect_schema() == {"out": pl.Float64}
    out = q.collect()["out"]
    assert out.dtype == pl.Float64 and out.to_list() == [0.0, 2.0, 4.0]
    assert_range(shadow_report(), ("linear_space", "LinearSpace"), "out", {})


@pytest.mark.parametrize("as_array", [False, True])
def test_linear_spaces_width_and_float32(as_array, shadow_report):
    lf = pl.LazyFrame(
        {"start": [0.0, 2.0], "stop": [4.0, 6.0], "samples": [3, 2]},
        schema={"start": pl.Float32, "stop": pl.Float32, "samples": pl.Int32},
    )
    samples = 3 if as_array else pl.col("samples")
    q = lf.select(pl.linear_spaces("start", "stop", samples, as_array=as_array))
    expected = pl.Array(pl.Float32, 3) if as_array else pl.List(pl.Float32)
    assert q.collect_schema() == {"start": expected}
    out = q.collect()["start"]
    assert out.dtype == expected
    assert out.to_list() == [
        [0.0, 2.0, 4.0],
        [2.0, 4.0, 6.0] if as_array else [2.0, 6.0],
    ]
    report = shadow_report()
    assert_range(
        report,
        ("linear_spaces", "LinearSpaces"),
        "start",
        {"array_width": 3 if as_array else None},
    )
    assert len(report["records"][0]["inputs"]) == (2 if as_array else 3)


@pytest.mark.parametrize(
    ("operation", "variant", "start", "end", "interval", "options", "dtype", "values"),
    [
        (
            "date_range",
            "DateRange",
            date(2024, 1, 1),
            date(2024, 1, 2),
            "1d",
            {},
            pl.Date,
            [date(2024, 1, 1), date(2024, 1, 2)],
        ),
        (
            "datetime_range",
            "DatetimeRange",
            date(2024, 1, 1),
            date(2024, 1, 1),
            "1ns",
            {},
            pl.Datetime("ns"),
            [datetime(2024, 1, 1)],
        ),
        (
            "time_range",
            "TimeRange",
            time(10),
            time(11),
            "1h",
            {},
            pl.Time,
            [time(10), time(11)],
        ),
        (
            "date_ranges",
            "DateRanges",
            date(2024, 1, 1),
            date(2024, 1, 2),
            "1d",
            {},
            pl.List(pl.Date),
            [[date(2024, 1, 1), date(2024, 1, 2)]],
        ),
        (
            "datetime_ranges",
            "DatetimeRanges",
            date(2024, 1, 1),
            date(2024, 1, 1),
            "1h",
            {"time_unit": "ms", "time_zone": "UTC"},
            pl.List(pl.Datetime("ms", "UTC")),
            [[datetime(2024, 1, 1, tzinfo=ZoneInfo("UTC"))]],
        ),
        (
            "time_ranges",
            "TimeRanges",
            time(10),
            time(11),
            "1h",
            {},
            pl.List(pl.Time),
            [[time(10), time(11)]],
        ),
    ],
)
def test_temporal_range_leaf(
    operation, variant, start, end, interval, options, dtype, values, shadow_report
):
    is_plural = operation.endswith("s")
    frame = pl.LazyFrame({"start": [start], "end": [end]})
    operands = (pl.col("start"), pl.col("end")) if is_plural else (start, end)
    expr = getattr(pl, operation)(*operands, interval=interval, **options)
    q = frame.select(expr if is_plural else expr.alias("out"))
    name = "start" if is_plural else "out"
    assert q.collect_schema() == {name: dtype}
    out = q.collect()[name]
    assert out.dtype == dtype and out.to_list() == values
    parameters = (
        {} if operation.startswith("time") else {"arg_type": "StartEndInterval"}
    )
    assert_range(shadow_report(), (operation, variant), name, parameters | options)


def test_int_range_rejects_non_integer_output_dtype_at_planning(shadow_report):
    q = pl.LazyFrame({"unused": [0]}).select(out=pl.int_range(0, 4, dtype=pl.String))
    with pytest.raises(pl.exceptions.PolarsError, match="non-integer"):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["source_path"] == "Expr.Function.Range.IntRange"
    assert record["diagnostic_kind"] == "Invalid"
    assert record["phase"] == "planning" and record["oracle"] is None


def test_integer_range_computed_target_is_an_explicit_gap(shadow_report):
    lf = pl.LazyFrame(
        {"start": [0], "stop": [3]}, schema={"start": pl.Int32, "stop": pl.Int32}
    )
    q = lf.select(
        out=pl.int_ranges("start", "stop", dtype=pl.dtype_of(pl.col("start")))
    )
    expected = pl.List(pl.Int32)
    assert q.collect_schema() == {"out": expected}
    out = q.collect()["out"]
    assert out.dtype == expected and out.to_list() == [[0, 1, 2]]
    (record,) = shadow_report()["records"]
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None and record["plan_actual_matches"] is True


def test_dynamic_zero_step_is_execution_only(shadow_report):
    q = pl.LazyFrame({"start": [0], "end": [2], "step": [0]}).select(
        out=pl.int_ranges("start", "end", "step")
    )
    assert q.collect_schema() == {"out": pl.List(pl.Int64)}
    with pytest.raises(pl.exceptions.PolarsError, match="step must not be zero"):
        q.collect()
    (record,) = shadow_report()["records"]
    assert record["phase"] == "planned" and record["actual"] is None
    assert record["diagnostic_kind"] is None and record["plan_matches"] is True
