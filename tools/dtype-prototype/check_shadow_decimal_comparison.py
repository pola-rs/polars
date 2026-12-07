from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_both(
    shadow_report,
    lf,
    method,
    variant,
    decimal_left,
    integer_left,
    decimal_meta,
    integer_meta,
):
    q = lf.select(
        decimal_left=getattr(pl.col("d"), method)(pl.col("i")),
        integer_left=getattr(pl.col("i"), method)(pl.col("d")),
    )
    expected_schema = {"decimal_left": pl.Boolean, "integer_left": pl.Boolean}
    assert q.collect_schema() == expected_schema
    result = q.collect()
    assert result.schema == expected_schema
    assert result.to_dict(as_series=False) == {
        "decimal_left": decimal_left,
        "integer_left": integer_left,
    }

    report = shadow_report()
    d = {"column": "d", "dtype": decimal_meta}
    i = {"column": "i", "dtype": integer_meta}
    for source in ("schema_records", "records"):
        records = {r["output"]: r for r in report[source]}
        assert records.keys() == {"decimal_left", "integer_left"}
        for output, args in (("decimal_left", [d, i]), ("integer_left", [i, d])):
            r = records[output]
            assert r["source_path"] == f"Expr.BinaryExpr.{variant}"
            assert r["inputs"] == args
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == r["planned"] == "Boolean"
            assert r["plan_matches"] is True
            if source == "records":
                assert r["actual"] == "Boolean"
                assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("method", "variant", "decimal_left", "integer_left"),
    [
        (
            "eq",
            "Eq",
            [False, True, False, None, None, None],
            [False, True, False, None, None, None],
        ),
        (
            "ne",
            "NotEq",
            [True, False, True, None, None, None],
            [True, False, True, None, None, None],
        ),
        (
            "eq_missing",
            "EqValidity",
            [False, True, False, False, False, True],
            [False, True, False, False, False, True],
        ),
        (
            "ne_missing",
            "NotEqValidity",
            [True, False, True, True, True, False],
            [True, False, True, True, True, False],
        ),
        (
            "lt",
            "Lt",
            [True, False, False, None, None, None],
            [False, False, True, None, None, None],
        ),
        (
            "le",
            "LtEq",
            [True, True, False, None, None, None],
            [False, True, True, None, None, None],
        ),
        (
            "gt",
            "Gt",
            [False, False, True, None, None, None],
            [True, False, False, None, None, None],
        ),
        (
            "ge",
            "GtEq",
            [False, True, True, None, None, None],
            [True, True, False, None, None, None],
        ),
    ],
)
def test_decimal_integer_comparisons_and_null_semantics(
    shadow_report, method, variant, decimal_left, integer_left
):
    lf = pl.LazyFrame(
        {
            "d": [
                Decimal("-1.5"),
                Decimal("2.0"),
                Decimal("3.1"),
                None,
                Decimal("2.0"),
                None,
            ],
            "i": [-1, 2, 3, 7, None, None],
        },
        schema={"d": pl.Decimal(3, 1), "i": pl.Int16},
    )
    _assert_both(
        shadow_report,
        lf,
        method,
        variant,
        decimal_left,
        integer_left,
        {"Decimal": [3, 1]},
        "Int16",
    )


def test_fraction_survives_above_binary_float_precision(shadow_report):
    whole = 2**64 - 1
    lf = pl.LazyFrame(
        {
            "d": [Decimal(f"{whole}.000000000000000001"), Decimal(whole)],
            "i": [whole, whole],
        },
        schema={"d": pl.Decimal(38, 18), "i": pl.UInt64},
    )
    _assert_both(
        shadow_report,
        lf,
        "gt",
        "Gt",
        [True, False],
        [False, False],
        {"Decimal": [38, 18]},
        "UInt64",
    )


def test_checked_scale_alignment_can_still_compare_overflowing_products(shadow_report):
    # 2 * 10**38 exceeds i128::MAX; -2 * 10**38 is below i128::MIN.
    lf = pl.LazyFrame(
        {
            "d": [
                Decimal("0." + "9" * 38),
                Decimal("-0." + "9" * 38),
                Decimal("1e-38"),
            ],
            "i": [2, -2, 0],
        },
        schema={"d": pl.Decimal(38, 38), "i": pl.Int128},
    )
    _assert_both(
        shadow_report,
        lf,
        "lt",
        "Lt",
        [True, False, False],
        [False, True, True],
        {"Decimal": [38, 38]},
        "Int128",
    )


@pytest.mark.parametrize(
    ("dtype", "label", "direction"),
    [(pl.Int128, "Int128", -1), (pl.UInt128, "UInt128", 1)],
)
def test_largest_representable_integer_magnitude_compares_exactly(
    shadow_report, dtype, label, direction
):
    limit = 10**38 - 1
    lf = pl.LazyFrame(
        {
            "d": [Decimal(direction * limit), Decimal(direction * (limit - 1))],
            "i": [direction * limit, direction * limit],
        },
        schema={"d": pl.Decimal(38, 0), "i": dtype},
    )
    _assert_both(
        shadow_report,
        lf,
        "eq",
        "Eq",
        [True, False],
        [True, False],
        {"Decimal": [38, 0]},
        label,
    )


@pytest.mark.parametrize(
    ("dtype", "label", "value", "decimal_first"),
    [
        (pl.Int128, "Int128", -(10**38), True),
        (pl.Int128, "Int128", 10**38, False),
        (pl.UInt128, "UInt128", 10**38, True),
        (pl.UInt128, "UInt128", 2**128 - 1, False),
    ],
)
def test_integer_cast_range_failure_is_not_a_dtype_rejection(
    shadow_report, dtype, label, value, decimal_first
):
    lf = pl.LazyFrame(
        {"d": [Decimal(0)], "i": [value]}, schema={"d": pl.Decimal(1, 0), "i": dtype}
    )
    d, i = pl.col("d"), pl.col("i")
    q = lf.select(out=d.lt(i) if decimal_first else i.lt(d))
    assert q.collect_schema() == {"out": pl.Boolean}
    # The current engine requires the integer value to fit Decimal(38, 0) first.
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match=r"conversion from .* to .*decimal"
    ):
        q.collect()
    report = shadow_report()
    (schema,) = report["schema_records"]
    (failed,) = report["records"]
    args = [
        {"column": "d", "dtype": {"Decimal": [1, 0]}},
        {"column": "i", "dtype": label},
    ]
    for r in (schema, failed):
        assert r["source_path"] == "Expr.BinaryExpr.Lt"
        assert r["inputs"] == (args if decimal_first else args[::-1])
        assert r["diagnostic_kind"] is None
        assert r["oracle"] == r["planned"] == "Boolean"
        assert r["plan_matches"] is True
    assert failed["phase"] == "planned"
    assert failed["error"] == "InvalidOperation"
    assert failed["actual"] is None


def test_decimal_float_comparison_remains_outside_the_exact_domain(shadow_report):
    q = pl.LazyFrame(
        {"d": [Decimal("1.5")], "f": [2.0]},
        schema={"d": pl.Decimal(2, 1), "f": pl.Float64},
    ).select(out=pl.col("d").lt("f"))
    assert q.collect()["out"].to_list() == [True]
    (r,) = shadow_report()["records"]
    assert r["source_path"] == "Expr.BinaryExpr.Lt"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Boolean"
