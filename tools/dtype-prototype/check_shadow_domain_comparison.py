import operator

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

COMPARISONS = [
    ("Eq", operator.eq),
    ("NotEq", operator.ne),
    ("EqValidity", pl.Expr.eq_missing),
    ("NotEqValidity", pl.Expr.ne_missing),
    ("Lt", operator.lt),
    ("LtEq", operator.le),
    ("Gt", operator.gt),
    ("GtEq", operator.ge),
]
NULL_SAFE = {"EqValidity": operator.eq, "NotEqValidity": operator.ne}
ORDER = {"Lt", "LtEq", "Gt", "GtEq"}
ENUM_ORDER = ["z", "a"]


def expected_values(name, fn, left, right, order):
    def compare(a, b):
        if name in NULL_SAFE:
            return NULL_SAFE[name](a, b)
        if a is None or b is None:
            return None
        if name in ORDER and order is not None:
            return fn(order.index(a), order.index(b))
        return fn(a, b)

    return [compare(a, b) for a, b in zip(left, right, strict=True)]


def assert_comparisons(frame, right, right_values, order, shadow_report):
    left_values = ["z", "a", None]
    left = pl.col("lhs")
    exprs, expected, paths = {}, {}, {}
    for relation, fn in COMPARISONS:
        for side, a, b, av, bv in (
            ("lr", left, right, left_values, right_values),
            ("rl", right, left, right_values, left_values),
        ):
            name = f"{relation}_{side}"
            exprs[name] = fn(a, b)
            expected[name] = expected_values(relation, fn, av, bv, order)
            paths[name] = f"Expr.BinaryExpr.{relation}"
    q = frame.lazy().select(**exprs)
    schema = dict.fromkeys(exprs, pl.Boolean)
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema
    assert out.to_dict(as_series=False) == expected

    report = shadow_report()
    for lane, total in (("schema_records", "schemas"), ("records", "collects")):
        records = {r["output"]: r for r in report[lane] if r["query"] == report[total]}
        assert records.keys() == exprs.keys()
        for name, record in records.items():
            assert record["source_path"] == paths[name]
            assert record["diagnostic_kind"] is None
            assert record["oracle"] == record["planned"] == "Boolean"
            assert record["plan_matches"] is True
            if lane == "records":
                assert record["actual"] == "Boolean"
                assert record["actual_matches"] is True


def categories(name="d2-same", namespace="d2", physical=pl.UInt8):
    return pl.Categorical(pl.Categories(name, namespace, physical))


@pytest.mark.parametrize(
    ("left_type", "right_type", "order"),
    [
        (pl.String, pl.String, None),
        (pl.Enum(ENUM_ORDER), pl.Enum(ENUM_ORDER), ENUM_ORDER),
        (categories(), categories(), None),
        (pl.Enum(ENUM_ORDER), pl.String, ENUM_ORDER),
        (categories(), pl.String, None),
    ],
)
def test_original_label_columns_compare_in_both_orders(
    left_type, right_type, order, shadow_report
):
    right_values = ["a", "a", None]
    frame = pl.DataFrame(
        {"lhs": ["z", "a", None], "rhs": right_values},
        schema={"lhs": left_type, "rhs": right_type},
    )
    assert_comparisons(frame, pl.col("rhs"), right_values, order, shadow_report)


@pytest.mark.parametrize(
    ("dtype", "order"),
    [(pl.String, None), (categories(), None), (pl.Enum(ENUM_ORDER), ENUM_ORDER)],
)
def test_original_label_and_string_scalar_compare_in_both_orders(
    dtype, order, shadow_report
):
    frame = pl.DataFrame({"lhs": ["z", "a", None]}, schema={"lhs": dtype})
    assert_comparisons(frame, pl.lit("a"), ["a"] * 3, order, shadow_report)


@pytest.mark.parametrize("dtype", [pl.String, categories(), pl.Enum(ENUM_ORDER)])
@pytest.mark.parametrize("scalar", [False, True])
def test_label_comparison_with_untyped_null(dtype, scalar, shadow_report):
    frame = pl.DataFrame(
        {"lhs": ["z", "a", None], "rhs": [None] * 3},
        schema={"lhs": dtype, "rhs": pl.Null},
    )
    right = pl.lit(None) if scalar else pl.col("rhs")
    assert_comparisons(frame, right, [None] * 3, None, shadow_report)


@pytest.mark.parametrize(
    ("left_type", "right_type"),
    [
        pytest.param(pl.Enum(["z", "a"]), pl.Enum(["a", "z"]), id="enum-order"),
        pytest.param(pl.Enum(["z", "a"]), pl.Enum(["z", "b"]), id="enum-labels"),
        pytest.param(categories(), categories(name="other"), id="name"),
        pytest.param(categories(), categories(namespace="other"), id="namespace"),
        pytest.param(categories(), categories(physical=pl.UInt16), id="physical"),
    ],
)
def test_distinct_label_domains_do_not_compare_codes(
    left_type, right_type, shadow_report
):
    frame = pl.DataFrame(
        {"lhs": ["z"], "rhs": ["z"]},
        schema={"lhs": left_type, "rhs": right_type},
    ).lazy()
    for _, fn in COMPARISONS:
        for left, right in (("lhs", "rhs"), ("rhs", "lhs")):
            with pytest.raises(pl.exceptions.SchemaError):
                frame.select(fn(pl.col(left), pl.col(right))).collect()
    report = shadow_report()
    n = 2 * len(COMPARISONS)
    records = [r for r in report["records"] if r["query"] > report["collects"] - n]
    assert len(records) == n
    expected_paths = [
        f"Expr.BinaryExpr.{name}" for name, _ in COMPARISONS for _ in range(2)
    ]
    for path, record in zip(expected_paths, records, strict=True):
        assert record["source_path"] == path
        assert record["diagnostic_kind"] == "Invalid"
        assert (
            record["diagnostic"] == "operand[1]: comparison requires matching domains"
        )
        assert record["oracle"] is None and record["actual"] is None


def test_unknown_enum_label_equality_is_not_ordering(shadow_report):
    lf = pl.LazyFrame({"x": ["z", "a", None]}, schema={"x": pl.Enum(ENUM_ORDER)})
    x, absent = pl.col("x"), pl.lit("absent")
    out = lf.select(
        eq=x == absent, ne=absent != x, missing=x.eq_missing(absent)
    ).collect()
    assert out.to_dict(as_series=False) == {
        "eq": [False, False, None],
        "ne": [True, True, None],
        "missing": [False] * 3,
    }
    for expr in (x < absent, absent > x):
        with pytest.raises(
            pl.exceptions.InvalidOperationError, match="to `enum` failed"
        ):
            lf.select(expr).collect()
    report = shadow_report()
    equalities = [r for r in report["records"] if r["query"] == report["collects"] - 2]
    ordering = [r for r in report["records"] if r["query"] > report["collects"] - 2]
    assert [r["source_path"] for r in equalities] == [
        "Expr.BinaryExpr.Eq",
        "Expr.BinaryExpr.NotEq",
        "Expr.BinaryExpr.EqValidity",
    ]
    assert all(r["actual_matches"] is True for r in equalities)
    assert [r["source_path"] for r in ordering] == [
        "Expr.BinaryExpr.Lt",
        "Expr.BinaryExpr.Gt",
    ]
    for record in ordering:
        assert record["diagnostic_kind"] is None and record["oracle"] == "Boolean"
        assert record["plan_matches"] is True and record["actual"] is None


def test_mixed_label_and_numeric_code_cases_remain_gaps(shadow_report):
    lf = pl.LazyFrame(
        {"lhs": ["z"], "rhs": ["z"]},
        schema={"lhs": pl.Enum(ENUM_ORDER), "rhs": categories()},
    )
    a, b = pl.col("lhs"), pl.col("rhs")
    for expr in (a == b, b < a, a == 0, pl.lit(0) > b):
        with pytest.raises(pl.exceptions.PolarsError):
            lf.select(expr).collect()
    report = shadow_report()
    records = [r for r in report["records"] if r["query"] > report["collects"] - 4]
    assert [r["source_path"] for r in records] == [
        "Expr.BinaryExpr.Eq",
        "Expr.BinaryExpr.Lt",
        "Expr.BinaryExpr.Eq",
        "Expr.BinaryExpr.Gt",
    ]
    for record in records:
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None and record["actual"] is None
