import operator

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

_COMPARISONS = [
    ("Eq", operator.eq, {0}, None),
    ("NotEq", operator.ne, {-1, 1}, None),
    ("Lt", operator.lt, {-1}, None),
    ("LtEq", operator.le, {-1, 0}, None),
    ("Gt", operator.gt, {1}, None),
    ("GtEq", operator.ge, {0, 1}, None),
    ("EqValidity", pl.Expr.eq_missing, {0}, False),
    ("NotEqValidity", pl.Expr.ne_missing, {-1, 1}, True),
]


def _comparison_cases(kind, literal, relations, inputs):
    column = pl.col("x")
    for variant, compare, accepted, missing in _COMPARISONS:
        for prefix, left, right, direction in (
            ("column", column, literal, 1),
            ("literal", literal, column, -1),
        ):
            name = f"{kind}_{prefix}_{variant}"
            expected = [
                missing if relation is None else direction * relation in accepted
                for relation in relations
            ]
            provenance = inputs if direction == 1 else inputs[::-1]
            yield name, compare(left, right), expected, variant, provenance


@pytest.mark.parametrize(
    ("dtype", "values", "value", "original", "dynamic", "typed"),
    [
        pytest.param(
            pl.Float64,
            [1.0, 1.5, 2.0, None],
            1.5,
            "1.5",
            [-1, 0, 1, None],
            None,
            id="exact-float64",
        ),
        pytest.param(
            pl.Float32,
            [0.0, 1.5, 2.0, None],
            1.5,
            "1.5",
            [-1, 0, 1, None],
            None,
            id="exact-float32",
        ),
        pytest.param(
            pl.Float32,
            [0.1, None],
            0.1,
            "0.1",
            [0, None],
            [1, None],
            id="float32-rounds-up",
        ),
        pytest.param(
            pl.Float16,
            [0.1, None],
            0.1,
            "0.1",
            [0, None],
            [-1, None],
            id="float16-rounds-down",
        ),
        pytest.param(
            pl.Float32,
            [float("inf"), 1.0, None],
            1e40,
            "1" + "0" * 40,
            [0, -1, None],
            [1, -1, None],
            id="float32-overflow",
        ),
        pytest.param(
            pl.Float32,
            [1.0, float("nan"), None],
            float("nan"),
            "NaN",
            [-1, 0, None],
            None,
            id="nan-is-ordered",
        ),
        pytest.param(
            pl.Float64,
            [float("-inf"), 1.0, None],
            float("-inf"),
            "-inf",
            [0, 1, None],
            None,
            id="negative-infinity",
        ),
        pytest.param(
            pl.Int8,
            [-2, -1, 0, None],
            -1.5,
            "-1.5",
            [-1, 1, 1, None],
            [-1, 1, 1, None],
            id="fractional-integer-rewrite",
        ),
        pytest.param(
            pl.UInt8,
            [0, 1, 255, None],
            1.0,
            "1",
            [-1, 0, 1, None],
            None,
            id="whole-integer-rewrite",
        ),
        pytest.param(
            pl.Int8,
            [-128, 127, None],
            200.0,
            "200",
            [-1, -1, None],
            [-1, -1, None],
            id="outside-integer-range",
        ),
        pytest.param(
            pl.Int64,
            [2**53 - 1, 2**53, 2**53 + 1, None],
            float(2**53),
            "9007199254740992",
            [-1, 0, 0, None],
            [-1, 0, 0, None],
            id="integer-fallback-rounds",
        ),
        pytest.param(
            pl.Int128,
            [-(2**127), 0, None],
            float("nan"),
            "NaN",
            [-1, -1, None],
            None,
            id="signed-wide-nan",
        ),
        pytest.param(
            pl.UInt128,
            [0, 2**128 - 1, None],
            float("inf"),
            "inf",
            [-1, -1, None],
            [-1, -1, None],
            id="unsigned-wide-infinity",
        ),
    ],
)
def test_direct_comparisons_in_both_orders(
    shadow_report, dtype, values, value, original, dynamic, typed
):
    lf = pl.LazyFrame({"x": values}, schema={"x": dtype})
    column = {"column": "x", "dtype": dtype.__name__}
    cases = list(
        _comparison_cases(
            "dynamic", pl.lit(value), dynamic, [column, {"float": original}]
        )
    )
    if typed is not None:
        cases.extend(
            _comparison_cases(
                "typed",
                pl.lit(value, dtype=pl.Float64),
                typed,
                [column, {"typed": "Float64"}],
            )
        )

    q = lf.select(**{name: expr for name, expr, *_ in cases})
    out = q.collect()
    assert out.schema == {case[0]: pl.Boolean for case in cases}
    assert out.to_dict(as_series=False) == {case[0]: case[2] for case in cases}
    records = {r["output"]: r for r in shadow_report()["records"]}
    assert records.keys() == out.schema.keys()
    for name, _, _, variant, provenance in cases:
        r = records[name]
        assert r["source_path"] == f"Expr.BinaryExpr.{variant}"
        assert r["inputs"] == provenance
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == r["actual"] == "Boolean"
        assert r["plan_matches"] is r["actual_matches"] is True


def test_only_the_direct_comparison_gets_the_width_independent_result(shadow_report):
    lf = pl.LazyFrame({"x": [1.0]}, schema={"x": pl.Float32})
    x, literal = pl.col("x"), pl.lit(0.1)
    q = lf.select(
        direct=(x > literal).not_(),
        alias=x.alias("arg") > literal,
        arithmetic=x + literal,
    )
    assert q.collect_schema() == {
        "direct": pl.Boolean,
        "alias": pl.Boolean,
        "arithmetic": pl.Float32,
    }
    records = {r["output"]: r for r in shadow_report()["schema_records"]}
    assert records["direct"]["oracle"] == "Boolean"
    (child,) = records["direct"]["inputs"]
    assert child["oracle"] == "Boolean"
    assert child["inputs"] == [{"column": "x", "dtype": "Float32"}, {"float": "0.1"}]
    assert records["alias"]["inputs"][0]["aliases"] == ["arg"]
    assert (
        records["alias"]["oracle"] == "Boolean"
        and records["alias"]["plan_matches"] is True
    )
    assert records["arithmetic"]["inputs"][1] == {"float": "0.1"}
    assert records["arithmetic"]["diagnostic_kind"] == "Unsupported"
    assert records["arithmetic"]["oracle"] is None
