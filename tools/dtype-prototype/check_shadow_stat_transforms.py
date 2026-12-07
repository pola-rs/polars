from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_interpolation_width_and_coordinate_operand(shadow_report):
    q = pl.LazyFrame(
        {"y": [1, None, None, 7], "coord": [0, 1, 3, 6]},
        schema={"y": pl.Int32, "coord": pl.UInt32},
    ).select(
        linear=pl.col("y").interpolate(),
        nearest=pl.col("y").interpolate("nearest"),
        by=pl.col("y").interpolate_by("coord"),
    )
    expected = {"linear": pl.Float64, "nearest": pl.Int32, "by": pl.Float64}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "linear": [1.0, 3.0, 5.0, 7.0],
        "nearest": [1, 1, 7, 7],
        "by": [1.0, 2.0, 4.0, 7.0],
    }
    linear, nearest, by = shadow_report()["records"]
    assert linear["operation"] == nearest["operation"] == "interpolate"
    assert linear["parameters"] == {"method": "linear"}
    assert nearest["parameters"] == {"method": "nearest"}
    assert by["operation"] == "interpolate_by"
    assert by["inputs"][1] == {"column": "coord", "dtype": "UInt32"}
    assert all(r["actual_matches"] is True for r in (linear, nearest, by))


def test_ewm_values_and_temporal_half_life(shadow_report):
    tz = ZoneInfo("Europe/Amsterdam")
    frame = pl.LazyFrame(
        {
            "n": [2, 4, 6],
            "f": [2.0, 4.0, 6.0],
            "stamp": [datetime(2026, 1, 1, 0, 0, s, tzinfo=tz) for s in [0, 1, 2]],
        },
        schema_overrides={"n": pl.Int32, "f": pl.Float32},
    )
    q = frame.select(
        mean=pl.col("n").ewm_mean(alpha=0.5, adjust=False),
        sum=pl.col("f").ewm_sum(alpha=0.5),
        std=pl.col("f").ewm_std(alpha=0.5),
        var=pl.col("n").ewm_var(alpha=0.5),
        mean_by=pl.col("f").ewm_mean_by("stamp", half_life="1s"),
        sum_by=pl.col("n").ewm_sum_by("stamp", half_life="1s"),
    )
    result = q.collect()
    assert result.schema == {
        "mean": pl.Float64,
        "sum": pl.Float32,
        "std": pl.Float32,
        "var": pl.Float64,
        "mean_by": pl.Float32,
        "sum_by": pl.Float64,
    }
    assert result["mean"].to_list() == result["mean_by"].to_list() == [2.0, 3.0, 4.5]
    assert result["sum"].to_list() == result["sum_by"].to_list() == [2.0, 5.0, 8.5]
    records = shadow_report()["records"]
    assert [r["operation"] for r in records] == [
        "ewm_mean",
        "ewm_sum",
        "ewm_std",
        "ewm_var",
        "ewm_mean_by",
        "ewm_sum_by",
    ]
    assert records[0]["parameters"]["alpha"] == 0.5
    assert records[0]["parameters"]["adjust"] is False
    assert records[4]["parameters"]["half_life"]["nanoseconds"] == 10**9
    assert records[4]["inputs"][1]["dtype"] == {"Datetime": ["us", "Europe/Amsterdam"]}
    assert all(r["actual_matches"] is True for r in records)


def test_hist_optional_fields_and_bins_as_series(shadow_report):
    bins = pl.Series("edges", [0, 2, 4])
    q = pl.LazyFrame({"n": [1, 2, 3, 4]}).select(
        counts=pl.col("n").hist(bins=bins),
        detail=pl.col("n").hist(
            bins=bins, include_category=True, include_breakpoint=True
        ),
    )
    index = pl.get_index_type()
    expected = {
        "counts": index,
        "detail": pl.Struct(
            {"breakpoint": pl.Float64, "category": pl.Categorical(), "count": index}
        ),
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result["counts"].to_list() == [2, 2]
    assert result["detail"].struct.field("breakpoint").to_list() == [2.0, 4.0]
    assert result["detail"].struct.field("count").to_list() == [2, 2]
    count, detail = (r for r in shadow_report()["records"] if r["operation"] == "hist")
    assert count["operation"] == detail["operation"] == "hist"
    assert detail["inputs"][1] == {"series": "Int64"}
    assert detail["parameters"] == {
        "bin_count": None,
        "include_category": True,
        "include_breakpoint": True,
    }
    assert count["actual_matches"] is True and detail["actual_matches"] is True


def test_cut_enum_and_qcut_categorical_are_different_domains(shadow_report):
    x = pl.col("n")
    with pytest.deprecated_call():
        cut = x.cut([2.0], labels=["lo", "hi"], include_breaks=True)
    with pytest.deprecated_call():
        qcut = x.qcut([0.5], labels=["lo", "hi"], include_breaks=True)
    q = pl.LazyFrame({"n": [1, 2, 3]}).select(cut=cut, qcut=qcut)
    result = q.collect()
    assert result.schema == {
        "cut": pl.Struct({"breakpoint": pl.Float64, "category": pl.Enum(["lo", "hi"])}),
        "qcut": pl.Struct({"breakpoint": pl.Float64, "category": pl.Categorical()}),
    }
    assert result.to_dict(as_series=False) == {
        name: [
            {"breakpoint": 2.0, "category": "lo"},
            {"breakpoint": 2.0, "category": "lo"},
            {"breakpoint": float("inf"), "category": "hi"},
        ]
        for name in ("cut", "qcut")
    }
    report = shadow_report()
    fixed, quantiles = (
        r for r in report["records"] if r["query"] == report["collects"]
    )
    assert fixed["operation"] == "cut" and quantiles["operation"] == "qcut"
    assert fixed["oracle"]["Struct"][1] == ["category", {"Enum": ["lo", "hi"]}]
    assert "Categorical" in quantiles["oracle"]["Struct"][1][1]
    assert fixed["actual_matches"] is True and quantiles["actual_matches"] is True


def test_binning_identities_and_interval_boundaries(shadow_report):
    frame = pl.LazyFrame({"n": [0, 2, 4, 6]})
    x = pl.col("n")
    q = frame.select(
        by_breaks=x.bin_intervals(
            [2], labels=False, include_intervals=True, right_closed=True
        ),
        by_count=x.bin_intervals(2, labels=False),
        quantiles=x.bin_quantiles([0.5], labels=False, right_closed=True),
        ranks=x.bin_ranks(2, labels=["lo", "hi"]),
    )
    result = q.collect()
    assert result.schema == {
        "by_breaks": pl.Struct({"bin": pl.UInt32, "left": pl.Int64, "right": pl.Int64}),
        "by_count": pl.UInt32,
        "quantiles": pl.UInt32,
        "ranks": pl.Enum(["lo", "hi"]),
    }
    assert result.to_dict(as_series=False) == {
        "by_breaks": [
            {"bin": 0, "left": None, "right": 2},
            {"bin": 0, "left": None, "right": 2},
            {"bin": 1, "left": 2, "right": None},
            {"bin": 1, "left": 2, "right": None},
        ],
        "by_count": [0, 0, 1, 1],
        "quantiles": [0, 0, 1, 1],
        "ranks": ["lo", "lo", "hi", "hi"],
    }
    report = shadow_report()
    breaks, count, quantiles, ranks = (
        r for r in report["records"] if r["query"] == report["collects"]
    )
    assert [r["operation"] for r in (breaks, count, quantiles, ranks)] == [
        "bin_intervals.breaks",
        "bin_intervals.count",
        "bin_quantiles",
        "bin_ranks",
    ]
    assert breaks["parameters"]["spec"] == {
        "kind": "breaks",
        "len": 1,
        "dtype": "Int64",
    }
    assert count["parameters"]["spec"] == {"kind": "count", "count": 2}
    assert quantiles["parameters"]["spec"] == {"kind": "explicit", "fractions": [0.5]}
    assert ranks["parameters"]["labels"] == ["lo", "hi"]
    assert all(r["actual_matches"] is True for r in (breaks, count, quantiles, ranks))


def test_bin_bounds_are_not_backfilled_after_breakpoint_cast(shadow_report):
    q = pl.LazyFrame({"n": [1, 4]}, schema={"n": pl.Int16}).select(
        out=pl.col("n").bin_intervals([2.5], labels=False, include_intervals=True)
    )
    result = q.collect()
    assert result.schema == {
        "out": pl.Struct({"bin": pl.UInt32, "left": pl.Float64, "right": pl.Float64})
    }
    (r,) = shadow_report()["records"]
    assert r["operation"] == "bin_intervals.breaks"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None and r["plan_actual_matches"] is True


def test_run_length_encoding_field_names_and_id_shape(shadow_report):
    enum = pl.Enum(["a", "b"])
    frame = pl.LazyFrame({"n": ["a", "a", None, None, "b"]}, schema={"n": enum})
    runs = frame.select(out=pl.col("n").rle()).collect()
    ids = frame.select(out=pl.col("n").rle_id()).collect()
    index = pl.get_index_type()
    assert runs.schema == {"out": pl.Struct({"len": index, "value": enum})}
    assert runs["out"].to_list() == [
        {"len": 2, "value": "a"},
        {"len": 2, "value": None},
        {"len": 1, "value": "b"},
    ]
    assert ids.schema == {"out": index}
    assert ids["out"].to_list() == [0, 0, 1, 1, 2]
    lengths, run_ids = shadow_report()["records"]
    assert lengths["operation"] == "rle" and run_ids["operation"] == "rle_id"
    assert lengths["oracle"] == {
        "Struct": [["len", str(index)], ["value", {"Enum": ["a", "b"]}]]
    }
    assert lengths["actual_matches"] is True and run_ids["actual_matches"] is True
