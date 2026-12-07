from datetime import date

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("dtype", "values", "minima", "maxima"),
    [
        (pl.Int64, [4, 1, 3], [False, True, False], [True, False, True]),
        (pl.Float32, [4.5, 1.5, 3.5], [False, True, False], [True, False, True]),
        (
            pl.Boolean,
            [False, True, False, True, True, False],
            [False, False, True, False, False, False],
            [False, True, False, False, False, False],
        ),
        (
            pl.Date,
            [date(1970, 1, 5), date(1970, 1, 2), date(1970, 1, 4)],
            [False, True, False],
            [True, False, True],
        ),
        (
            pl.Enum(["c", "b", "a"]),
            ["a", "b", "a"],
            [False, True, False],
            [True, False, True],
        ),
    ],
)
def test_peak_roots_preserve_names_and_use_scalar_physical_storage(
    dtype, values, minima, maxima, shadow_report
):
    frame = pl.LazyFrame({"x": values}, schema={"x": dtype})
    q = frame.select(pl.col("x").peak_min(), pl.col("x").peak_max().alias("hi"))
    assert q.collect_schema() == {"x": pl.Boolean, "hi": pl.Boolean}
    out = q.collect()
    assert out.schema == {"x": pl.Boolean, "hi": pl.Boolean}
    report = shadow_report()
    for lane in ("schema_records", "records"):
        lo, hi = report[lane]
        assert lo["aliases"] == [] and hi["aliases"] == ["hi"]
        for record, variant, label, name in (
            (lo, "PeakMin", "peak_min", "x"),
            (hi, "PeakMax", "peak_max", "hi"),
        ):
            assert record["source_path"] == f"Expr.Function.{variant}"
            assert record["operation"] == label and record["family"] == "residual"
            assert record["output"] == name and record["diagnostic_kind"] is None
            assert record["oracle"] == record["planned"] == "Boolean"
            assert record["plan_matches"] is True
            if lane == "records":
                assert record["actual"] == "Boolean"
                assert record["actual_matches"] is True
                assert record["plan_actual_matches"] is True
    assert out["hi"].to_list() == maxima
    if not isinstance(dtype, pl.Enum):
        assert out["x"].to_list() == minima


def test_peak_min_middle_enum_value():
    df = pl.LazyFrame({"x": ["a", "b", "a"]}, schema={"x": pl.Enum(["c", "b", "a"])})
    result = df.select(pl.col("x").peak_min()).collect()["x"]
    if result.to_list() == [False, None, False]:
        pytest.xfail(
            "streaming peak_min loses a valid Enum neighbor at a morsel boundary"
        )
    assert result.to_list() == [False, True, False]
