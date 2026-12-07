import operator

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

COMPARISONS = (
    ("Eq", operator.eq),
    ("NotEq", operator.ne),
    ("Lt", operator.lt),
    ("LtEq", operator.le),
    ("Gt", operator.gt),
    ("GtEq", operator.ge),
    ("EqValidity", pl.Expr.eq_missing),
    ("NotEqValidity", pl.Expr.ne_missing),
)


@pytest.mark.parametrize(
    ("dtype", "values", "literal"),
    [
        pytest.param(pl.Int8, [-128, 0, 127, None], 0, id="signed-in-range"),
        pytest.param(pl.Int8, [-128, 0, 127, None], 128, id="signed-above"),
        pytest.param(pl.Int8, [-128, 0, 127, None], -129, id="signed-below"),
        pytest.param(pl.UInt8, [0, 1, 255, None], -1, id="unsigned-below"),
        pytest.param(pl.UInt8, [0, 1, 255, None], 256, id="unsigned-above"),
        pytest.param(
            pl.Int64, [-(2**63), 2**63 - 1, None], 2**63, id="signed-i64-boundary"
        ),
        pytest.param(pl.UInt64, [0, 2**64 - 1, None], -1, id="unsigned-u64-boundary"),
        pytest.param(
            pl.Int128, [-(2**127), 2**127 - 1, None], -(2**127), id="i128-min"
        ),
        pytest.param(pl.UInt128, [0, 2**128 - 1, None], 2**64, id="u128-in-range"),
    ],
)
def test_original_integer_literal_compares_without_losing_nulls(
    shadow_report, dtype, values, literal
):
    frame = pl.LazyFrame({"n": values}, schema={"n": dtype})
    col, lit = pl.col("n"), pl.lit(literal)
    queries = {}
    expected = {}
    for symbol, op in COMPARISONS:
        for side, left, right in (("column", col, lit), ("literal", lit, col)):
            name = f"{symbol}_{side}"
            queries[name] = op(left, right)
            if symbol == "EqValidity":
                expected[name] = [value == literal for value in values]
            elif symbol == "NotEqValidity":
                expected[name] = [value != literal for value in values]
            elif side == "column":
                expected[name] = [
                    None if value is None else op(value, literal) for value in values
                ]
            else:
                expected[name] = [
                    None if value is None else op(literal, value) for value in values
                ]

    q = frame.select(**queries)
    schema = dict.fromkeys(queries, pl.Boolean)
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.to_dict(as_series=False) == expected

    for lane in ("schema_records", "records"):
        records = [r for r in shadow_report()[lane] if r["output"] in queries]
        assert [r["output"] for r in records] == list(queries)
        for r in records:
            symbol, side = r["output"].split("_")
            operands = [{"column": "n", "dtype": str(dtype)}, {"int": str(literal)}]
            assert r["inputs"] == (operands if side == "column" else operands[::-1])
            assert r["source_path"] == f"Expr.BinaryExpr.{symbol}"
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == r["planned"] == "Boolean"
            assert r["plan_matches"] is True
            if lane == "records":
                assert r["actual"] == "Boolean" and r["actual_matches"] is True


def test_uint128_negative_literal_has_no_proven_exact_native_lane(shadow_report):
    values = pl.Series("n", [1, 2**128 - 1, None], dtype=pl.UInt128)
    # The eager scalar path rejects before there is an original lazy expression to type.
    with pytest.raises(OverflowError):
        values == -1  # noqa: B015

    n, lit = pl.col("n"), pl.lit(-1)
    q = pl.LazyFrame({"n": values}).select(equal=n == lit, ordered=lit < n)
    assert q.collect_schema() == {"equal": pl.Boolean, "ordered": pl.Boolean}
    equal, ordered = shadow_report()["schema_records"]
    operands = [{"column": "n", "dtype": "UInt128"}, {"int": "-1"}]
    assert equal["inputs"] == operands and ordered["inputs"] == operands[::-1]
    for r in (equal, ordered):
        assert r["diagnostic_kind"] == "Unsupported"
        assert r["oracle"] is None and r["plan_matches"] is None


def test_integer_comparison_does_not_invent_literal_provenance(shadow_report):
    frame = pl.LazyFrame({"n": [1, 2, None]}, schema={"n": pl.Int16})
    n = pl.col("n")
    q = frame.select(
        folded=n == (pl.lit(1) + pl.lit(1)),
        float_peer=n < pl.lit(1.5),
        opaque=n
        == pl.lit(2, dtype=pl.Int16).map_batches(
            lambda series: series, return_dtype=pl.Int16, is_elementwise=True
        ),
    )
    schema = {"folded": pl.Boolean, "float_peer": pl.Boolean, "opaque": pl.Boolean}
    assert q.collect_schema() == schema
    assert q.collect().rows() == [
        (False, True, False),
        (True, False, True),
        (None, None, None),
    ]
    for lane in ("schema_records", "records"):
        folded, float_peer, opaque = shadow_report()[lane]
        assert folded["inputs"][1]["operation"] == "add"
        assert folded["inputs"][1]["inputs"] == [{"int": "1"}, {"int": "1"}]
        assert float_peer["inputs"][1] == {"float": "1.5"}
        assert float_peer["oracle"] == "Boolean" and float_peer["plan_matches"] is True
        assert opaque["inputs"][1] == {"unavailable": "opaque expression"}
        for r in (folded, opaque):
            assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
