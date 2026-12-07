import pytest
from dtype_shadow import shadow_report as shadow_report

import polars as pl


@pytest.mark.parametrize("eager", [False, True])
def test_with_columns_replaces_input_with_wider_result(shadow_report, eager):
    df = pl.DataFrame(
        {"n": [2], "other": [9]}, schema={"n": pl.Int32, "other": pl.Int64}
    )
    frame = df if eager else df.lazy()
    result = frame.with_columns(n=pl.col("n") + pl.col("other"))
    if not eager:
        assert result.collect_schema()["n"] == pl.Int64
        result = result.collect()
    assert result.schema == {"n": pl.Int64, "other": pl.Int64}
    (r,) = shadow_report()["records"]
    assert r["scope"] == "with_columns"
    assert r["inputs"][0] == {"column": "n", "dtype": "Int32"}
    assert r["oracle"] == "Int64" and r["actual_matches"] is True


def test_typed_float_literal_keeps_its_dtype(shadow_report):
    q = pl.LazyFrame({"a": [1.0, 2.0]}, schema={"a": pl.Float32}).select(
        out=pl.cov("a", pl.lit(2.0, dtype=pl.Float64))
    )
    assert q.collect().schema == {"out": pl.Float64}
    (r,) = shadow_report()["records"]
    assert r["inputs"][1] == {"typed": "Float64"}
    assert r["plan_matches"] is True and r["actual_matches"] is True
