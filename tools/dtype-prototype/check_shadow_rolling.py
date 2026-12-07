from datetime import date, datetime
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_fixed_rolling_dtype_and_options(shadow_report):
    q = pl.LazyFrame(
        {"n": [3, 1, 1, 4], "f": [1.0, 3.0, 5.0, 7.0], "b": [True, False, True, True]},
        schema={"n": pl.UInt8, "f": pl.Float32, "b": pl.Boolean},
    ).select(
        total=pl.col("n").rolling_sum(2, min_samples=1),
        minimum=pl.col("n").rolling_min(2, min_samples=1),
        mean=pl.col("f").rolling_mean(3, min_samples=1, center=True),
        median=pl.col("n").rolling_median(2, min_samples=1),
        variance=pl.col("f").rolling_var(2, min_samples=1, ddof=0),
        count=pl.col("b").rolling_sum(2, min_samples=1),
        average_rank=pl.col("n").rolling_rank(2, min_samples=1),
        dense_rank=pl.col("n").rolling_rank(2, "dense", min_samples=1),
    )
    index = pl.get_index_type()
    expected = {
        "total": pl.Int64,
        "minimum": pl.UInt8,
        "mean": pl.Float32,
        "median": pl.Float64,
        "variance": pl.Float32,
        "count": index,
        "average_rank": pl.Float64,
        "dense_rank": index,
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "total": [3, 4, 2, 5],
        "minimum": [3, 1, 1, 1],
        "mean": [2.0, 3.0, 5.0, 6.0],
        "median": [3.0, 2.0, 1.0, 2.5],
        "variance": [0.0, 1.0, 1.0, 1.0],
        "count": [1, 1, 1, 2],
        "average_rank": [1.0, 1.0, 1.5, 2.0],
        "dense_rank": [1, 1, 1, 2],
    }
    report = shadow_report()
    for source in ["schema_records", "records"]:
        r = {r["output"]: r for r in report[source]}
        assert r.keys() == expected.keys()
        assert r["total"]["operation"] == "rolling_sum"
        assert r["total"]["parameters"] == {
            "window_size": 2,
            "min_samples": 1,
            "center": False,
            "weights": None,
            "fn_params": None,
        }
        assert r["mean"]["parameters"]["center"] is True
        assert r["median"]["operation"] == "rolling_quantile"
        assert r["median"]["parameters"]["fn_params"] == {
            "quantile": 0.5,
            "interpolation": "linear",
        }
        assert r["variance"]["parameters"]["fn_params"] == {"ddof": 0}
        assert r["dense_rank"]["parameters"]["fn_params"] == {
            "method": "dense",
            "seed": None,
        }
        assert all(record["plan_matches"] is True for record in r.values())
    assert all(r["actual_matches"] is True for r in report["records"])


def test_rolling_by_integer_index_keeps_value_name(shadow_report):
    q = pl.LazyFrame(
        {"value": [30, 10, 20, 40], "idx": [2, 0, 1, None]},
        schema={"value": pl.Int16, "idx": pl.UInt32},
    ).select(
        pl.col("value").rolling_sum_by("idx", "2i"),
        rank=pl.col("value").rolling_rank_by("idx", "2i", method="dense"),
    )
    result = q.collect()
    assert result.schema == {"value": pl.Int64, "rank": pl.get_index_type()}
    assert result.to_dict(as_series=False) == {
        "value": [50, 10, 30, None],
        "rank": [2, 1, 2, None],
    }
    total, rank = shadow_report()["records"]
    assert total["operation"] == "rolling_sum_by" and total["output"] == "value"
    assert total["inputs"] == [
        {"column": "value", "dtype": "Int16"},
        {"column": "idx", "dtype": "UInt32"},
    ]
    assert total["parameters"]["window_size"] == {
        "months": 0,
        "weeks": 0,
        "days": 0,
        "nanoseconds": 2,
        "parsed_int": True,
        "negative": False,
    }
    assert total["parameters"]["closed"] == "right"
    assert rank["operation"] == "rolling_rank_by"
    assert rank["parameters"]["fn_params"]["method"] == "dense"
    assert total["actual_matches"] is True and rank["actual_matches"] is True


def test_rolling_by_temporal_index_with_zone(shadow_report):
    tz = ZoneInfo("Europe/Amsterdam")
    frame = pl.LazyFrame(
        {
            "date": [date(2026, 1, day) for day in [1, 3, 5]],
            "stamp": [datetime(2026, 1, day, 12, tzinfo=tz) for day in [1, 2, 3]],
        }
    )
    q = frame.select(out=pl.col("date").rolling_mean_by("stamp", "2d", closed="right"))
    assert q.collect_schema() == {"out": pl.Datetime("us")}
    assert q.collect()["out"].to_list() == [datetime(2026, 1, d) for d in [1, 2, 4]]
    (r,) = shadow_report()["records"]
    assert r["inputs"][1] == {
        "column": "stamp",
        "dtype": {"Datetime": ["us", "Europe/Amsterdam"]},
    }
    assert r["oracle"] == {"Datetime": ["us", None]}
    assert r["parameters"]["window_size"]["days"] == 2
    assert r["parameters"]["window_size"]["parsed_int"] is False
    assert r["actual_matches"] is True


def test_weighted_rolling_is_an_explicit_coverage_gap(shadow_report):
    q = pl.LazyFrame({"n": [2, 4, 6]}, schema={"n": pl.Int32}).select(
        out=pl.col("n").rolling_sum(2, weights=[0.5, 0.5])
    )
    assert q.collect_schema() == {"out": pl.Float64}
    assert q.collect()["out"].to_list() == [None, 3.0, 5.0]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "rolling_sum"
    assert r["parameters"]["weights"] == [0.5, 0.5]
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Float64"


def test_rolling_by_extrema_and_moments_have_deterministic_witnesses(shadow_report):
    value = pl.col("value")
    frame = pl.LazyFrame(
        {"idx": [0, 1, 2], "value": [2, 6, 4]}, schema_overrides={"value": pl.Int16}
    )
    q = frame.select(
        MinBy=value.rolling_min_by("idx", "2i"),
        MaxBy=value.rolling_max_by("idx", "2i"),
        QuantileBy=value.rolling_quantile_by(
            "idx", "2i", quantile=0.5, interpolation="linear"
        ),
        VarBy=value.rolling_var_by("idx", "2i", ddof=0),
        StdBy=value.rolling_std_by("idx", "2i", ddof=0),
    )
    expected = {
        "MinBy": pl.Int16,
        "MaxBy": pl.Int16,
        "QuantileBy": pl.Float64,
        "VarBy": pl.Float64,
        "StdBy": pl.Float64,
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.rows() == [
        (2, 2, 2.0, 0.0, 0.0),
        (2, 6, 4.0, 4.0, 2.0),
        (4, 6, 5.0, 1.0, 1.0),
    ]
    records = shadow_report()["records"]
    assert [r["source_path"] for r in records] == [
        f"Expr.Function.RollingExprBy.{name}" for name in expected
    ]
    for r in records:
        assert r["oracle"] == str(expected[r["output"]])
        assert r["plan_matches"] is True and r["actual_matches"] is True


def test_rolling_by_rejects_mismatched_index_units(shadow_report):
    q = pl.LazyFrame({"n": [1, 2], "date": [date(2026, 2, d) for d in [1, 2]]}).select(
        out=pl.col("n").rolling_sum_by("date", "2i")
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="parsed integer"):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "rolling_sum_by"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None and r["actual"] is None
    assert r["parameters"]["window_size"]["parsed_int"] is True
