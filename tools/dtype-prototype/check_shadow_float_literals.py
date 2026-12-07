import polars as pl
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_exact_float32_literal_arithmetic_in_both_operand_orders(shadow_report):
    frame = pl.LazyFrame({"f": [3.0, 6.0]}, schema={"f": pl.Float32})
    f = pl.col("f")
    literal = pl.lit(1.5)
    q = frame.select(
        add_right=f + literal,
        add_left=literal + f,
        sub_right=f - literal,
        sub_left=literal - f,
        mul_right=f * literal,
        mul_left=literal * f,
        div_right=f / literal,
        div_left=literal / f,
    )
    expected = {
        "add_right": [4.5, 7.5],
        "add_left": [4.5, 7.5],
        "sub_right": [1.5, 4.5],
        "sub_left": [-1.5, -4.5],
        "mul_right": [4.5, 9.0],
        "mul_left": [4.5, 9.0],
        "div_right": [2.0, 4.0],
        "div_left": [0.5, 0.25],
    }
    assert q.collect_schema() == (
        dict.fromkeys(expected, pl.Float32) | {"div_left": pl.Float64}
    )
    result = q.collect()
    assert result.schema == dict.fromkeys(expected, pl.Float32)
    assert result.to_dict(as_series=False) == expected

    report = shadow_report()
    for key in ("schema_records", "records"):
        assert [r["output"] for r in report[key]] == list(expected)
        for r in report[key]:
            output = r["output"]
            operands = [{"column": "f", "dtype": "Float32"}, {"float": "1.5"}]
            assert r["inputs"] == (
                operands if output.endswith("_right") else operands[::-1]
            )
            assert r["oracle"] == "Float32"
            assert r["diagnostic_kind"] is None
            assert r["planned"] == ("Float64" if output == "div_left" else "Float32")
            assert r["plan_matches"] is (output != "div_left")
            if key == "records":
                assert r["actual"] == "Float32" and r["actual_matches"] is True


def test_float64_column_context_and_explicit_literal_dtype_do_not_narrow(shadow_report):
    frame = pl.LazyFrame(
        {"f": [3.0], "wide": [3.0]}, schema={"f": pl.Float32, "wide": pl.Float64}
    )
    dynamic = pl.lit(1.5)
    explicit = pl.lit(1.5, dtype=pl.Float64)
    q = frame.select(
        dynamic_left=dynamic / pl.col("wide"),
        dynamic_right=pl.col("wide") / dynamic,
        explicit_left=explicit / pl.col("f"),
        explicit_right=pl.col("f") / explicit,
    )
    expected = dict.fromkeys(
        ("dynamic_left", "dynamic_right", "explicit_left", "explicit_right"), pl.Float64
    )
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.row(0) == (0.5, 2.0, 0.5, 2.0)
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert len(records) == 4
        for r in records:
            output = r["output"]
            index = 0 if output.endswith("_left") else 1
            expected_literal = (
                {"float": "1.5"}
                if output.startswith("dynamic")
                else {"typed": "Float64"}
            )
            assert r["inputs"][index] == expected_literal
            assert r["oracle"] == r["planned"] == "Float64"
            assert r["plan_matches"] is True
            if key == "records":
                assert r["actual"] == "Float64" and r["actual_matches"] is True


def test_float32_boundary_and_large_finite_literal(shadow_report):
    frame = pl.LazyFrame({"f": [1.0]}, schema={"f": pl.Float32})
    f = pl.col("f")
    exact = float(2**24)
    inexact = exact + 1
    too_large = 1e100
    q = frame.select(
        fit=f * pl.lit(exact),
        rounded=f * pl.lit(inexact),
        overflow=f / pl.lit(too_large),
    )
    assert q.collect_schema() == dict.fromkeys(
        ("fit", "rounded", "overflow"), pl.Float32
    )
    result = q.collect()
    assert result.schema == dict.fromkeys(("fit", "rounded", "overflow"), pl.Float32)
    assert result.row(0) == (exact, exact, 0.0)
    for key in ("schema_records", "records"):
        fit, rounded, overflow = shadow_report()[key]
        assert fit["oracle"] == "Float32"
        assert fit["diagnostic_kind"] is None and fit["plan_matches"] is True
        for record, value in ((rounded, inexact), (overflow, too_large)):
            assert record["diagnostic_kind"] == "Unsupported"
            assert record["oracle"] is None
            assert float(record["inputs"][1]["float"]) == value


def test_explicit_cast_and_folded_rhs_do_not_become_original_float_literals(
    shadow_report,
):
    frame = pl.LazyFrame(
        {"f": [3.0], "wide": [3.0]}, schema={"f": pl.Float32, "wide": pl.Float64}
    )
    q = frame.select(
        explicit_cast=pl.col("f") / pl.lit(1.5).cast(pl.Float64),
        folded=pl.col("wide") / (pl.lit(0.5) + pl.lit(1.0)),
    )
    expected = {"explicit_cast": pl.Float64, "folded": pl.Float64}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.row(0) == (2.0, 2.0)
    for key in ("schema_records", "records"):
        casted, folded = shadow_report()[key]
        assert casted["diagnostic_kind"] == folded["diagnostic_kind"] == "Unsupported"
        assert casted["oracle"] is None and folded["oracle"] is None
        rhs = casted["inputs"][1]
        assert rhs["operation"] == "cast" and rhs["inputs"] == [{"float": "1.5"}]
        rhs = folded["inputs"][1]
        assert rhs["operation"] == "add"
        assert [float(node["float"]) for node in rhs["inputs"]] == [0.5, 1.0]
