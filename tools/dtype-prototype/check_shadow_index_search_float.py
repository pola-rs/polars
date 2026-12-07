import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("dtype", "value", "original"),
    [(pl.Float32, 1.5, "1.5"), (pl.Float64, 16_777_217.0, "16777217")],
)
def test_index_of_exact_weak_float(shadow_report, dtype, value, original):
    q = pl.LazyFrame({"x": [None, value, 0.0, value]}, schema={"x": dtype}).select(
        hit=pl.col("x").index_of(value),
        miss=pl.col("x").index_of(pl.lit(2.5).alias("needle")),
        typed=pl.col("x").index_of(pl.lit(value, dtype=dtype)),
    )
    index = pl.get_index_type()
    expected = dict.fromkeys(["hit", "miss", "typed"], index)
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "hit": [1],
        "miss": [None],
        "typed": [1],
    }

    report = shadow_report()
    for source in ("schema_records", "records"):
        records = {r["output"]: r for r in report[source]}
        assert records.keys() == expected.keys()
        assert records["hit"]["inputs"][1] == {"float": original}
        assert records["miss"]["inputs"][1] == {"float": "2.5", "aliases": ["needle"]}
        assert records["typed"]["inputs"][1] == {"typed": dtype.__name__}
        for r in records.values():
            assert r["source_path"] == "Expr.Function.IndexOf"
            assert r["oracle"] == r["planned"] == str(index)
            assert r["diagnostic_kind"] is None
    assert all(r["actual_matches"] is True for r in report["records"])


def test_index_of_weak_nonfinite_into_float_series(shadow_report):
    series = pl.Series("x", [0.0, float("nan"), float("inf")], dtype=pl.Float32)
    assert series.index_of(float("nan")) == 1
    assert series.index_of(float("inf")) == 2
    records = shadow_report()["records"]
    assert [r["inputs"] for r in records] == [
        [{"series": "Float32"}, {"float": "NaN"}],
        [{"series": "Float32"}, {"float": "inf"}],
    ]
    assert all(r["actual_matches"] is True for r in records)


def test_index_of_inexact_float32_rounding_stays_unsupported(shadow_report):
    lf = pl.LazyFrame({"x": [None, 16_777_216.0]}, schema={"x": pl.Float32})
    result = lf.select(out=pl.col("x").index_of(16_777_217.0)).collect()
    assert result.schema == {"out": pl.get_index_type()}
    assert result["out"].to_list() == [1]
    (r,) = shadow_report()["records"]
    assert r["inputs"][1] == {"float": "16777217"}
    assert r["oracle"] is None and r["diagnostic_kind"] == "Unsupported"


def test_index_of_exact_typed_float64_does_not_narrow(shadow_report):
    q = pl.LazyFrame({"x": [None, 1.5]}, schema={"x": pl.Float32}).select(
        out=pl.col("x").index_of(pl.lit(1.5, dtype=pl.Float64))
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="cannot cast losslessly"
    ):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["inputs"][1] == {"typed": "Float64"}
    assert r["oracle"] is None and r["diagnostic_kind"] == "Unsupported"
    assert r["planned"] is None
