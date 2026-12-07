from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _cast_roots(report, source="records"):
    return {r["output"]: r for r in report[source] if r["source_path"] == "Expr.Cast"}


@pytest.mark.parametrize("strict", [True, False])
def test_date_cast_tags_utc_midnight_instead_of_localizing(shadow_report, strict):
    ny = ZoneInfo("America/New_York")
    frame = pl.LazyFrame({"d": [date(1969, 12, 31), date(1970, 1, 1), None]})
    d = pl.col("d")
    q = frame.select(
        naive=d.cast(pl.Datetime("us"), strict=strict),
        tagged=d.cast(pl.Datetime("ms", str(ny)), strict=strict),
        localized=d.cast(pl.Datetime("us")).dt.replace_time_zone(str(ny)),
    )
    expected = {
        "naive": pl.Datetime("us"),
        "tagged": pl.Datetime("ms", str(ny)),
        "localized": pl.Datetime("us", str(ny)),
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "naive": [datetime(1969, 12, 31), datetime(1970, 1, 1), None],
        "tagged": [
            datetime(1969, 12, 30, 19, tzinfo=ny),
            datetime(1969, 12, 31, 19, tzinfo=ny),
            None,
        ],
        "localized": [
            datetime(1969, 12, 31, tzinfo=ny),
            datetime(1970, 1, 1, tzinfo=ny),
            None,
        ],
    }

    report = shadow_report()
    for source in ("schema_records", "records"):
        casts = _cast_roots(report, source)
        assert casts.keys() == {"naive", "tagged"}
        for name, metadata in (
            ("naive", {"Datetime": ["us", None]}),
            ("tagged", {"Datetime": ["ms", str(ny)]}),
        ):
            r = casts[name]
            assert r["inputs"] == [{"column": "d", "dtype": "Date"}]
            assert r["parameters"] == {
                "target": metadata,
                "options": "strict" if strict else "non_strict",
            }
            assert r["oracle"] == r["planned"] == metadata
            assert r["plan_matches"] is True
            if source == "records":
                assert r["actual_matches"] is True


def test_zoned_datetime_cast_preserves_instant_and_floors_utc_day(shadow_report):
    ny = ZoneInfo("America/New_York")
    amsterdam = ZoneInfo("Europe/Amsterdam")
    ts = [
        datetime(1970, 1, 1, 23, 30, tzinfo=ny),
        datetime(1969, 12, 31, 18, 59, 59, 999999, tzinfo=ny),
    ]
    expr = pl.col("ts")
    q = pl.LazyFrame({"ts": ts}, schema={"ts": pl.Datetime("us", str(ny))}).select(
        utc_day=expr.cast(pl.Date),
        naive_ms=expr.cast(pl.Datetime("ms")),
        other_zone_ms=expr.cast(pl.Datetime("ms", str(amsterdam))),
        wall=expr.dt.replace_time_zone(None),
        converted=expr.dt.convert_time_zone(str(amsterdam)),
    )
    result = q.collect()
    assert result.schema == {
        "utc_day": pl.Date,
        "naive_ms": pl.Datetime("ms"),
        "other_zone_ms": pl.Datetime("ms", str(amsterdam)),
        "wall": pl.Datetime("us"),
        "converted": pl.Datetime("us", str(amsterdam)),
    }
    assert result.to_dict(as_series=False) == {
        "utc_day": [date(1970, 1, 2), date(1969, 12, 31)],
        "naive_ms": [
            datetime(1970, 1, 2, 4, 30),
            datetime(1969, 12, 31, 23, 59, 59, 999000),
        ],
        "other_zone_ms": [
            datetime(1970, 1, 2, 5, 30, tzinfo=amsterdam),
            datetime(1970, 1, 1, 0, 59, 59, 999000, tzinfo=amsterdam),
        ],
        "wall": [
            datetime(1970, 1, 1, 23, 30),
            datetime(1969, 12, 31, 18, 59, 59, 999999),
        ],
        "converted": [
            datetime(1970, 1, 2, 5, 30, tzinfo=amsterdam),
            datetime(1970, 1, 1, 0, 59, 59, 999999, tzinfo=amsterdam),
        ],
    }
    casts = _cast_roots(shadow_report())
    assert casts.keys() == {"utc_day", "naive_ms", "other_zone_ms"}
    assert all(
        r["actual_matches"] is True and r["plan_matches"] is True
        for r in casts.values()
    )


@pytest.mark.parametrize(
    ("source_dtype", "target_dtype", "values", "valid", "metadata"),
    [
        (
            pl.Date,
            pl.Datetime("ns", "UTC"),
            [date(1970, 1, 2), date(2500, 1, 1), None],
            datetime(1970, 1, 2, tzinfo=ZoneInfo("UTC")),
            {"Datetime": ["ns", "UTC"]},
        ),
        (
            pl.Duration("us"),
            pl.Duration("ns"),
            [timedelta(milliseconds=1), timedelta(days=200_000), None],
            timedelta(milliseconds=1),
            {"Duration": "ns"},
        ),
    ],
)
def test_temporal_overflow_is_a_value_failure(
    shadow_report, source_dtype, target_dtype, values, valid, metadata
):
    frame = pl.LazyFrame({"v": values}, schema={"v": source_dtype})
    strict = frame.select(out=pl.col("v").cast(target_dtype))
    assert strict.collect_schema() == {"out": target_dtype}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion from"):
        strict.collect()

    non_strict = frame.select(
        out=pl.col("v").cast(target_dtype, strict=False)
    ).collect()
    assert non_strict.schema == {"out": target_dtype}
    assert non_strict["out"].to_list() == [valid, None, None]
    fail, nullable = shadow_report()["records"]
    assert fail["oracle"] == nullable["oracle"] == metadata
    assert fail["diagnostic_kind"] is None and fail["plan_matches"] is True
    assert fail["phase"] == "planned" and fail["actual"] is None
    assert fail["error"] == "InvalidOperation"
    assert nullable["actual_matches"] is True


def test_duration_cast_truncates_negative_values_toward_zero(shadow_report):
    frame = pl.LazyFrame(
        {"d": [timedelta(microseconds=-1500), timedelta(microseconds=1500)]},
        schema={"d": pl.Duration("us")},
    )
    out = frame.select(d=pl.col("d").cast(pl.Duration("ms"))).collect()
    assert out["d"].to_list() == [timedelta(milliseconds=-1), timedelta(milliseconds=1)]
    (r,) = shadow_report()["records"]
    assert r["oracle"] == {"Duration": "ms"} and r["actual_matches"] is True


def test_temporal_cast_keeps_recursive_struct_name_checks(shadow_report):
    frame = pl.LazyFrame(
        {"s": [[{"d": date(1970, 1, 2), "n": 7}]]},
        schema={"s": pl.List(pl.Struct({"d": pl.Date, "n": pl.Int16}))},
    )
    ordered = pl.List(pl.Struct({"d": pl.Datetime("ms"), "n": pl.Int16}))
    reordered = pl.List(pl.Struct({"n": pl.Int16, "d": pl.Datetime("ms")}))
    expr = pl.col("s")
    result = frame.select(
        ordered=expr.cast(ordered),
        by_name=expr.cast(reordered, strict=False),
    ).collect()
    assert result.schema == {"ordered": ordered, "by_name": reordered}
    value = [[{"d": datetime(1970, 1, 2), "n": 7}]]
    assert result.to_dict(as_series=False) == {"ordered": value, "by_name": value}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="same field names"):
        frame.select(bad=expr.cast(reordered, strict=True)).collect()
    ok, by_name, bad = shadow_report()["records"]
    assert ok["actual_matches"] is True and by_name["actual_matches"] is True
    assert bad["diagnostic_kind"] == "Invalid" and bad["oracle"] is None
