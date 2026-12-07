from datetime import date, datetime

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

OPS = (
    ("set_union", "Union", set.union),
    ("set_intersection", "Intersection", set.intersection),
    ("set_difference", "Difference", set.difference),
    ("set_symmetric_difference", "SymmetricDifference", set.symmetric_difference),
)


def assert_list_sets(
    frame, right, expected_inner, dtype_report, a, b, shadow_report, *, both_orders
):
    pairs = [(pl.col("a"), right, a, b)]
    if both_orders:
        pairs.append((right, pl.col("a"), b, a))
    exprs = []
    expected = {}
    paths = {}
    for i, (lhs, rhs, values_l, values_r) in enumerate(pairs):
        for method, variant, oracle in OPS:
            name = f"result_{i}_{variant}"
            exprs.append(getattr(lhs.list, method)(rhs).alias(name))
            expected[name] = oracle(values_l, values_r)
            paths[name] = f"Expr.Function.ListExpr.SetOperation.{variant}"

    q = frame.select(exprs)
    schema = dict.fromkeys(expected, pl.List(expected_inner))
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema
    for name, rows in out.to_dict(as_series=False).items():
        row, missing = rows
        assert missing is None
        assert set(row) == expected[name]
        assert len(row) == len(expected[name])

    report = shadow_report()
    for lane in ("schema_records", "records"):
        assert {r["output"]: r["source_path"] for r in report[lane]} == paths
        assert len(report[lane]) == len(paths)
        for r in report[lane]:
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == r["planned"] == dtype_report
            assert r["plan_matches"] is True
            if lane == "records":
                assert r["actual"] == dtype_report
                assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("dtype", "dtype_report", "values"),
    [
        (pl.Date, "Date", [date(2025, 1, day) for day in (1, 2, 3)]),
        (
            pl.Datetime("us"),
            {"Datetime": ["us", None]},
            [datetime(2025, 1, day) for day in (1, 2, 3)],
        ),
        (pl.Categorical(), {"Categorical": ["", "", "u32"]}, ["z", "a", "m"]),
    ],
)
def test_identical_logical_element_domains(dtype, dtype_report, values, shadow_report):
    x, y, z = values
    frame = pl.LazyFrame(
        {"a": [[x, y, x, None], None], "b": [[y, z, None], [z]]},
        schema={"a": pl.List(dtype), "b": pl.List(dtype)},
    )
    assert_list_sets(
        frame,
        pl.col("b"),
        dtype,
        {"List": dtype_report},
        {x, y, None},
        {y, z, None},
        shadow_report,
        both_orders=True,
    )


@pytest.mark.parametrize("as_literal", [True, False])
def test_list_null_adopts_concrete_column_element_dtype(as_literal, shadow_report):
    frame = pl.LazyFrame({"a": [[1, None, 2, 2], None]})
    if as_literal:
        rhs = pl.lit([])
    else:
        frame = pl.LazyFrame(
            {"a": [[1, None, 2, 2], None], "b": [[None], []]},
            schema={"a": pl.List(pl.Int64), "b": pl.List(pl.Null)},
        )
        rhs = pl.col("b")
    assert_list_sets(
        frame,
        rhs,
        pl.Int64,
        "List(Int64)",
        {1, 2, None},
        set() if as_literal else {None},
        shadow_report,
        both_orders=False,
    )


def test_categorical_column_uses_label_equivalence_with_string_literal(shadow_report):
    dtype = pl.Categorical()
    frame = pl.LazyFrame(
        {"a": [["z", "a", "z", None], None]}, schema={"a": pl.List(dtype)}
    )
    assert_list_sets(
        frame,
        pl.lit(["a", "b"]),
        dtype,
        {"List": {"Categorical": ["", "", "u32"]}},
        {"z", "a", None},
        {"a", "b"},
        shadow_report,
        both_orders=False,
    )


def test_null_list_on_left_does_not_determine_set_result_dtype(shadow_report):
    q = pl.LazyFrame(
        {"n": [[None]], "v": [[1, None]]},
        schema={"n": pl.List(pl.Null), "v": pl.List(pl.Int64)},
    ).select(out=pl.col("n").list.set_intersection("v"))
    assert q.collect_schema() == {"out": pl.List(pl.Null)}
    out = q.collect()["out"]
    assert out.dtype == pl.List(pl.Int64) and out.to_list() == [[None]]
    report = shadow_report()
    for r in (*report["schema_records"], *report["records"]):
        assert r["oracle"] == "List(Int64)" and r["plan_matches"] is False
    assert report["records"][0]["actual_matches"] is True


@pytest.mark.parametrize(
    ("lhs", "rhs", "a", "b"),
    [
        (pl.Boolean, pl.Boolean, True, False),
        (pl.Int64, pl.Float64, 1, 2.0),
        (pl.Categorical, pl.String, "a", "a"),
    ],
)
def test_unmodeled_kernels_and_lossy_promotions_do_not_get_oracles(
    lhs, rhs, a, b, shadow_report
):
    q = pl.LazyFrame(
        {"a": [[a]], "b": [[b]]},
        schema={"a": pl.List(lhs), "b": pl.List(rhs)},
    ).select(pl.col("a").list.set_intersection("b"))
    assert q.collect_schema()["a"].base_type() == pl.List
    (record,) = shadow_report()["schema_records"]
    assert record["source_path"] == "Expr.Function.ListExpr.SetOperation.Intersection"
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None
