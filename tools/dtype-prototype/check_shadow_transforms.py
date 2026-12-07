from datetime import date, timedelta
from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

IDX_NAME = "UInt32" if pl.get_index_type() == pl.UInt32 else "UInt64"


def assert_transform(
    q, shadow_report, operation, variant, dtype, descriptor, params=None
):
    assert q.collect_schema() == {"out": dtype}
    out = q.collect()["out"]
    assert out.dtype == dtype
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    for r in (schema, execution):
        assert r["operation"] == operation
        assert r["source_path"] == f"Expr.Function.{variant}"
        assert r["parameters"] == (params or {})
        assert r["oracle"] == r["planned"] == descriptor
        assert r["diagnostic_kind"] is None
        assert r["plan_matches"] is True
    assert execution["actual"] == descriptor
    assert execution["actual_matches"] is True
    return out.to_list()


@pytest.mark.parametrize(
    ("expr", "operation", "variant", "expected", "params"),
    [
        (pl.col("x").shift(1), "shift", "Shift", [None, [1, 2], None], {}),
        (pl.col("x").drop_nulls(), "drop_nulls", "DropNulls", [[1, 2], [3, 4]], {}),
        (pl.col("x").reverse(), "reverse", "Reverse", [[3, 4], None, [1, 2]], {}),
        (
            pl.col("x").gather_every(2, offset=1),
            "gather_every",
            "GatherEvery",
            [None],
            {"n": 2, "offset": 1},
        ),
    ],
)
def test_nested_metadata_survives_row_transforms(
    shadow_report, expr, operation, variant, expected, params
):
    dtype = pl.Array(pl.Int16, 2)
    q = pl.LazyFrame({"x": [[1, 2], None, [3, 4]]}, schema={"x": dtype}).select(
        out=expr
    )
    values = assert_transform(
        q, shadow_report, operation, variant, dtype, {"Array": ["Int16", 2]}, params
    )
    assert values == expected


def test_shift_fill_uses_original_literal_fit(shadow_report):
    q = pl.LazyFrame({"x": [1, 2]}, schema={"x": pl.UInt8}).select(
        out=pl.col("x").shift(1, fill_value=255)
    )
    assert assert_transform(
        q, shadow_report, "shift_and_fill", "ShiftAndFill", pl.UInt8, "UInt8"
    ) == [255, 1]
    assert shadow_report()["records"][0]["inputs"][2] == {"int": "255"}


def test_append_upcasts_integral_width(shadow_report):
    q = pl.LazyFrame(
        {"x": [1], "y": [-2]}, schema={"x": pl.Int8, "y": pl.Int16}
    ).select(out=pl.col("x").append(pl.col("y"), upcast=True))
    assert assert_transform(
        q, shadow_report, "append", "Append", pl.Int16, "Int16", {"upcast": True}
    ) == [1, -2]


def test_append_without_upcast_rejects_mixed_dtypes(shadow_report):
    q = pl.LazyFrame(
        {"x": [1], "y": [-2]}, schema={"x": pl.Int8, "y": pl.Int16}
    ).select(out=pl.col("x").append(pl.col("y"), upcast=False))
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["source_path"] == "Expr.Function.Append"
    assert r["parameters"] == {"upcast": False}
    assert r["diagnostic_kind"] == "Invalid" and r["oracle"] is None


def test_drop_nans_keeps_nulls_and_float_width(shadow_report):
    q = pl.LazyFrame({"x": [float("nan"), 1.0, None]}, schema={"x": pl.Float32}).select(
        out=pl.col("x").drop_nans()
    )
    assert assert_transform(
        q, shadow_report, "drop_nans", "DropNans", pl.Float32, "Float32"
    ) == [1.0, None]


def test_repeat_materializes_original_value_and_retains_dtype(shadow_report):
    q = pl.LazyFrame({"x": [1]}).select(out=pl.repeat(7, 3))
    assert assert_transform(
        q, shadow_report, "repeat", "Repeat", pl.Int32, "Int32"
    ) == [7, 7, 7]


def test_repeat_by_adds_one_container(shadow_report):
    element = pl.Array(pl.Int16, 2)
    q = pl.LazyFrame(
        {"x": [[1, 2], [3, 4]], "n": [2, 0]}, schema={"x": element, "n": pl.UInt8}
    ).select(out=pl.col("x").repeat_by("n"))
    assert assert_transform(
        q,
        shadow_report,
        "repeat_by",
        "RepeatBy",
        pl.List(element),
        {"List": {"Array": ["Int16", 2]}},
    ) == [[[1, 2], [1, 2]], []]


def test_extend_constant_preserves_dtype(shadow_report):
    q = pl.LazyFrame({"x": [2, 1]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").extend_constant(9, n=2)
    )
    assert assert_transform(
        q, shadow_report, "extend_constant", "ExtendConstant", pl.Int16, "Int16"
    ) == [2, 1, 9, 9]


def test_set_sorted_only_changes_order_metadata(shadow_report):
    q = pl.LazyFrame({"x": [3, 2, None]}, schema={"x": pl.UInt8}).select(
        out=pl.col("x").set_sorted(descending=True, nulls_last=True)
    )
    assert assert_transform(
        q,
        shadow_report,
        "set_sorted",
        "SetSortedFlag",
        pl.UInt8,
        "UInt8",
        {"descending": True, "nulls_last": True},
    ) == [3, 2, None]


def test_reshape_infers_height_without_losing_fixed_widths(shadow_report):
    q = pl.LazyFrame(
        {"x": [[1, 2, 3], [4, 5, 6]]}, schema={"x": pl.List(pl.Int16)}
    ).select(out=pl.col("x").reshape((-1, 3, 2)))
    assert assert_transform(
        q,
        shadow_report,
        "reshape",
        "Reshape",
        pl.Array(pl.Int16, (3, 2)),
        {"Array": [{"Array": ["Int16", 2]}, 3]},
        {"dimensions": [None, 3, 2]},
    ) == [[[1, 2], [3, 4], [5, 6]]]


def test_shuffle_does_not_assert_random_order(shadow_report):
    q = pl.LazyFrame({"x": [1, 2, 3]}, schema={"x": pl.UInt16}).select(
        out=pl.col("x").shuffle(seed=23)
    )
    values = assert_transform(
        q, shadow_report, "shuffle", "Random.Shuffle", pl.UInt16, "UInt16", {"seed": 23}
    )
    assert sorted(values) == [1, 2, 3]


def test_sample_records_nested_method_and_static_options(shadow_report):
    q = pl.LazyFrame({"x": [1, 2, 3]}, schema={"x": pl.UInt16}).select(
        out=pl.col("x").sample(n=3, with_replacement=False, shuffle=False, seed=5)
    )
    assert assert_transform(
        q,
        shadow_report,
        "sample",
        "Random.Sample",
        pl.UInt16,
        "UInt16",
        {"seed": 5, "is_fraction": False, "with_replacement": False, "shuffle": False},
    ) == [1, 2, 3]


def test_sample_fraction_stays_in_payload_domain(shadow_report):
    fraction = pl.lit(1.0, dtype=pl.Float64)
    q = pl.LazyFrame({"x": [2]}, schema={"x": pl.Int16}).select(
        out=pl.col("x").sample(fraction=fraction, with_replacement=True, seed=3)
    )
    assert assert_transform(
        q,
        shadow_report,
        "sample",
        "Random.Sample",
        pl.Int16,
        "Int16",
        {"seed": 3, "is_fraction": True, "with_replacement": True, "shuffle": None},
    ) == [2]


@pytest.mark.parametrize(
    ("input_dtype", "input_value", "dtype", "desc", "expected"),
    [
        (pl.UInt8, [4, 1], pl.Int16, "Int16", [None, -3]),
        (
            pl.Date,
            [date(2026, 1, 1), date(2026, 1, 3)],
            pl.Duration("us"),
            {"Duration": "us"},
            [None, timedelta(days=2)],
        ),
    ],
)
def test_diff_result_domain(
    shadow_report, input_dtype, input_value, dtype, desc, expected
):
    q = pl.LazyFrame({"x": input_value}, schema={"x": input_dtype}).select(
        out=pl.col("x").diff()
    )
    values = assert_transform(
        q, shadow_report, "diff", "Diff", dtype, desc, {"null_behavior": "ignore"}
    )
    assert values == expected


@pytest.mark.parametrize(
    ("input_dtype", "dtype", "descriptor"),
    [(pl.Int16, pl.Float64, "Float64"), (pl.Float32, pl.Float32, "Float32")],
)
def test_pct_change_preserves_float_precision(
    shadow_report, input_dtype, dtype, descriptor
):
    q = pl.LazyFrame({"x": [2, 4, 2]}, schema={"x": input_dtype}).select(
        out=pl.col("x").pct_change()
    )
    assert assert_transform(
        q, shadow_report, "pct_change", "PctChange", dtype, descriptor
    ) == [None, 1.0, -0.5]


@pytest.mark.parametrize(
    ("op", "variant", "dtype", "desc", "expected"),
    [
        ("cum_count", "CumCount", pl.get_index_type(), IDX_NAME, [2, 1, 1]),
        ("cum_sum", "CumSum", pl.Int64, "Int64", [5, None, 2]),
        ("cum_prod", "CumProd", pl.Int64, "Int64", [6, None, 2]),
        ("cum_min", "CumMin", pl.Int16, "Int16", [2, None, 2]),
        ("cum_max", "CumMax", pl.Int16, "Int16", [3, None, 2]),
    ],
)
def test_cumulative_dtype_and_reverse_flag(
    shadow_report, op, variant, dtype, desc, expected
):
    q = pl.LazyFrame({"x": [3, None, 2]}, schema={"x": pl.Int16}).select(
        out=getattr(pl.col("x"), op)(reverse=True)
    )
    values = assert_transform(
        q, shadow_report, op, variant, dtype, desc, {"reverse": True}
    )
    assert values == expected


def test_decimal_cumulative_sum_widens_precision_not_scale(shadow_report):
    q = pl.LazyFrame(
        {"x": [Decimal("9.99"), Decimal("0.01")]}, schema={"x": pl.Decimal(3, 2)}
    ).select(out=pl.col("x").cum_sum())
    assert assert_transform(
        q,
        shadow_report,
        "cum_sum",
        "CumSum",
        pl.Decimal(38, 2),
        {"Decimal": [38, 2]},
        {"reverse": False},
    ) == [Decimal("9.99"), Decimal("10.00")]


def test_invalid_cumulative_domain_is_not_inferred_from_legacy_field(shadow_report):
    q = pl.LazyFrame({"x": ["a", "b"]}).select(out=pl.col("x").cum_sum())
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["source_path"] == "Expr.Function.CumSum"
    assert r["oracle"] is None and r["diagnostic_kind"] == "Invalid"
