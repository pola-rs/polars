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


@pytest.mark.parametrize(
    ("narrow", "wide", "small"),
    [
        (pl.Float32, pl.Float64, 2.0**-149),
        (pl.Float16, pl.Float32, 2.0**-24),
        (pl.Float16, pl.Float64, 2.0**-24),
    ],
)
def test_index_of_typed_float_widens_without_losing_values(
    shadow_report, narrow, wide, small
):
    q = pl.LazyFrame(
        {"x": [0.0, small, float("nan"), small]}, schema={"x": wide}
    ).select(
        hit=pl.col("x").index_of(pl.lit(small, dtype=narrow)),
        nan=pl.col("x").index_of(pl.lit(float("nan"), dtype=narrow)),
        miss=pl.col("x").index_of(pl.lit(1.5, dtype=narrow)),
    )
    index = pl.get_index_type()
    result = q.collect()
    assert result.schema == dict.fromkeys(["hit", "nan", "miss"], index)
    assert result.to_dict(as_series=False) == {
        "hit": [1],
        "nan": [2],
        "miss": [None],
    }
    records = shadow_report()["records"]
    assert len(records) == 3
    for r in records:
        assert r["inputs"] == [
            {"column": "x", "dtype": wide.__name__},
            {"typed": narrow.__name__},
        ]
        assert r["oracle"] == r["planned"] == r["actual"] == str(index)
        assert r["diagnostic_kind"] is None


def test_index_of_widens_typed_needle_in_list_eval(shadow_report):
    q = pl.LazyFrame(
        {"x": [[0.0, 1.5, 1.5], [0.0, 2.0]]}, schema={"x": pl.List(pl.Float64)}
    ).select(pl.col("x").list.eval(pl.element().index_of(pl.lit(1.5, pl.Float32))))
    index = pl.get_index_type()
    result = q.collect()
    assert result.schema == {"x": pl.List(index)}
    assert result["x"].to_list() == [[1], [None]]
    (r,) = shadow_report()["records"]
    _, body = r["inputs"]
    assert body["operation"] == "index_of"
    assert body["inputs"] == [
        {"binding": "element", "dtype": "Float64"},
        {"typed": "Float32"},
    ]
    assert body["oracle"] == str(index)
    assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("narrow", "wide"),
    [
        (pl.Float32, pl.Float64),
        (pl.Float16, pl.Float32),
        (pl.Float16, pl.Float64),
    ],
)
def test_index_of_exact_typed_float_does_not_narrow(shadow_report, narrow, wide):
    q = pl.LazyFrame({"x": [None, 1.5]}, schema={"x": narrow}).select(
        out=pl.col("x").index_of(pl.lit(1.5, dtype=wide))
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="cannot cast losslessly"
    ):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["inputs"][1] == {"typed": wide.__name__}
    assert r["oracle"] is None and r["diagnostic_kind"] == "Invalid"
    assert r["planned"] is None
