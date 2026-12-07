import polars as pl
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_abs_dynamic_and_typed_integer_have_distinct_float32_contexts(shadow_report):
    frame = pl.LazyFrame({"f": [1.0, 3.0]}, schema={"f": pl.Float32})
    f = pl.col("f")
    q = frame.select(
        dynamic=pl.lit(2).abs() + f,
        dynamic_right=f + pl.lit(-2).abs(),
        explicit=pl.lit(2, dtype=pl.Int32).abs() + f,
    )
    expected = {
        "dynamic": pl.Float32,
        "dynamic_right": pl.Float32,
        "explicit": pl.Float64,
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.rows() == [(3.0, 3.0, 3.0), (5.0, 5.0, 5.0)]

    report = shadow_report()
    for lane in ("schema_records", "records"):
        dynamic, dynamic_right, explicit = report[lane]
        for r, position, original, dtype in (
            (dynamic, 0, {"int": "2"}, "Float32"),
            (dynamic_right, 1, {"int": "-2"}, "Float32"),
            (explicit, 0, {"typed": "Int32"}, "Float64"),
        ):
            assert r["operation"] == "add"
            abs_node = r["inputs"][position]
            assert abs_node["operation"] == "abs" and abs_node["inputs"] == [original]
            assert abs_node["oracle"] == "Int32"
            assert r["inputs"][1 - position] == {"column": "f", "dtype": "Float32"}
            assert r["planned"] == dtype
            if dtype == "Float32":
                assert r["diagnostic_kind"] == "Unsupported"
                assert r["oracle"] is None and r["plan_matches"] is None
            else:
                assert r["diagnostic_kind"] is None
                assert r["oracle"] == dtype and r["plan_matches"] is True
            if lane == "records":
                assert r["actual"] == dtype and r["plan_actual_matches"] is True
                assert r["actual_matches"] is (True if dtype == "Float64" else None)


def test_abs_does_not_change_standalone_dynamic_integer_dtype(shadow_report):
    q = pl.LazyFrame({"f": [1.0]}, schema={"f": pl.Float32}).select(
        standalone=pl.lit(-2).abs()
    )
    assert q.collect_schema() == {"standalone": pl.Int32}
    result = q.collect()
    assert result.schema == {"standalone": pl.Int32}
    assert result.item() == 2
    for lane in ("schema_records", "records"):
        (r,) = shadow_report()[lane]
        assert r["operation"] == "abs" and r["inputs"] == [{"int": "-2"}]
        assert r["oracle"] == r["planned"] == "Int32"
        assert r["plan_matches"] is True
        if lane == "records":
            assert r["actual"] == "Int32" and r["actual_matches"] is True


def test_abs_unproven_float32_narrowing_is_a_gap_not_a_typed_int32(shadow_report):
    value = 2**24 + 1
    q = pl.LazyFrame({"f": [0.0]}, schema={"f": pl.Float32}).select(
        out=pl.col("f") + pl.lit(value).abs()
    )
    assert q.collect_schema() == {"out": pl.Float32}
    result = q.collect()
    assert result.schema == {"out": pl.Float32}
    assert result.item() == float(2**24)
    for lane in ("schema_records", "records"):
        (r,) = shadow_report()[lane]
        assert r["operation"] == "add"
        assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
        rhs = r["inputs"][1]
        assert rhs["operation"] == "abs" and rhs["inputs"] == [{"int": str(value)}]
        assert rhs["oracle"] == "Int32"
