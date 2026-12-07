import operator
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

_FRACTION_LIMIT = "0." + "9" * 38
_COEFFICIENT_LIMIT = 10**38 - 1
# Multiplication by ten fits for this coefficient, but not for its successor.
_I128_TENTHS = (2**127 - 1) // 10


@pytest.mark.parametrize(
    ("left_meta", "right_meta", "rows"),
    [
        pytest.param(
            (38, 0),
            (38, 38),
            [
                (1, _FRACTION_LIMIT, 1),
                (-1, "-" + _FRACTION_LIMIT, -1),
                (2, _FRACTION_LIMIT, 1),
                (-2, "-" + _FRACTION_LIMIT, -1),
                (_COEFFICIENT_LIMIT, _FRACTION_LIMIT, 1),
                (-_COEFFICIENT_LIMIT, "-" + _FRACTION_LIMIT, -1),
                (0, "1e-38", -1),
                (0, "-1e-38", 1),
                (0, "0e-38", 0),
                (None, "1e-38", None),
                (1, None, None),
                (None, None, None),
            ],
            id="scale-zero-vs-38",
        ),
        pytest.param(
            (38, 0),
            (38, 1),
            [
                (_I128_TENTHS, f"{_COEFFICIENT_LIMIT // 10}.9", 1),
                (-_I128_TENTHS, f"-{_COEFFICIENT_LIMIT // 10}.9", -1),
                (_I128_TENTHS + 1, f"{_COEFFICIENT_LIMIT // 10}.9", 1),
                (-_I128_TENTHS - 1, f"-{_COEFFICIENT_LIMIT // 10}.9", -1),
                (2**64 - 1, f"{2**64 - 1}.1", -1),
                (2**64 - 1, f"{2**64 - 1}.0", 0),
            ],
            id="adjacent-to-i128-saturation",
        ),
        pytest.param(
            (3, 2),
            (5, 2),
            [("-0.01", "-10.00", 1), ("1.20", "1.20", 0), ("9.98", "9.99", -1)],
            id="same-scale-different-precision",
        ),
    ],
)
@pytest.mark.parametrize(
    ("method", "variant", "relation", "null_aware"),
    [
        ("eq", "Eq", operator.eq, False),
        ("ne", "NotEq", operator.ne, False),
        ("eq_missing", "EqValidity", operator.eq, True),
        ("ne_missing", "NotEqValidity", operator.ne, True),
        ("lt", "Lt", operator.lt, False),
        ("le", "LtEq", operator.le, False),
        ("gt", "Gt", operator.gt, False),
        ("ge", "GtEq", operator.ge, False),
    ],
)
def test_typed_decimal_comparisons(
    shadow_report, left_meta, right_meta, rows, method, variant, relation, null_aware
):
    lf = pl.LazyFrame(
        {
            "l": [None if lhs is None else Decimal(lhs) for lhs, _, _ in rows],
            "r": [None if rhs is None else Decimal(rhs) for _, rhs, _ in rows],
        },
        schema={"l": pl.Decimal(*left_meta), "r": pl.Decimal(*right_meta)},
    )
    lhs, rhs = pl.col("l"), pl.col("r")
    q = lf.select(forward=getattr(lhs, method)(rhs), reverse=getattr(rhs, method)(lhs))
    expected_schema = {"forward": pl.Boolean, "reverse": pl.Boolean}
    assert q.collect_schema() == expected_schema
    result = q.collect()
    assert result.schema == expected_schema

    forward = []
    reverse = []
    for lhs, rhs, ordering in rows:
        if ordering is None:
            missing = relation(lhs is None, rhs is None) if null_aware else None
            forward.append(missing)
            reverse.append(missing)
        else:
            forward.append(relation(ordering, 0))
            reverse.append(relation(-ordering, 0))
    assert result.to_dict(as_series=False) == {"forward": forward, "reverse": reverse}

    left = {"column": "l", "dtype": {"Decimal": list(left_meta)}}
    right = {"column": "r", "dtype": {"Decimal": list(right_meta)}}
    report = shadow_report()
    for source in ("schema_records", "records"):
        assert len(report[source]) == 2
        records = {r["output"]: r for r in report[source]}
        assert records.keys() == {"forward", "reverse"}
        for output, args in (("forward", [left, right]), ("reverse", [right, left])):
            record = records[output]
            assert record["source_path"] == f"Expr.BinaryExpr.{variant}"
            assert record["inputs"] == args
            assert record["diagnostic_kind"] is None
            assert record["oracle"] == record["planned"] == "Boolean"
            assert record["plan_matches"] is True
            if source == "records":
                assert record["actual"] == "Boolean"
                assert record["actual_matches"] is True
