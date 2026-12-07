from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from check_shadow_null_mask_domains import (
    _assert_mask_records,
    _assert_masks,
    _mask_query,
)
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("dtype", "value", "metadata"),
    [
        (pl.Int8, -(2**7), "Int8"),
        (pl.Int16, -(2**15), "Int16"),
        (pl.Int32, -(2**31), "Int32"),
        (pl.Int64, -(2**63), "Int64"),
        (pl.Int128, -(2**127), "Int128"),
        (pl.UInt8, 2**8 - 1, "UInt8"),
        (pl.UInt16, 2**16 - 1, "UInt16"),
        (pl.UInt32, 2**32 - 1, "UInt32"),
        (pl.UInt64, 2**64 - 1, "UInt64"),
        (pl.UInt128, 2**128 - 1, "UInt128"),
    ],
)
def test_integer_column_and_scalar_width(shadow_report, dtype, value, metadata):
    lf = pl.LazyFrame({"x": [value, None]}, schema={"x": dtype})
    _assert_masks(_mask_query(lf, pl.col("x")).collect(), [False, True])
    _assert_masks(_mask_query(lf, pl.lit(value, dtype=dtype)).collect(), [False])
    report = shadow_report()
    _assert_mask_records(report, {"column": "x", "dtype": metadata}, query=1)
    _assert_mask_records(report, {"typed": metadata}, query=2)


@pytest.mark.parametrize(
    ("dtype", "metadata"),
    [(pl.Float16, "Float16"), (pl.Float32, "Float32"), (pl.Float64, "Float64")],
)
def test_explicit_float_scalar_width(shadow_report, dtype, metadata):
    lf = pl.LazyFrame({"unused": [1, 2]})
    _assert_masks(_mask_query(lf, pl.lit(float("nan"), dtype=dtype)).collect(), [False])
    _assert_masks(_mask_query(lf, pl.lit(None, dtype=dtype)).collect(), [True])
    report = shadow_report()
    for query in (1, 2):
        _assert_mask_records(report, {"typed": metadata}, query=query)


@pytest.mark.parametrize(
    ("dtype", "present", "metadata"),
    [
        pytest.param(pl.Array(pl.Null, 0), [], {"Array": ["Null", 0]}, id="zero-width"),
        pytest.param(pl.Struct({}), {}, {"Struct": []}, id="no-fields"),
        pytest.param(
            pl.Map(pl.Int32, pl.List(pl.Int16)),
            {1: [None]},
            {"Map": ["Int32", "List(Int16)"]},
            id="map-with-numeric-key-and-nested-value",
        ),
        pytest.param(
            pl.Decimal(38, 0),
            Decimal("9" * 38),
            {"Decimal": [38, 0]},
            id="max-precision",
        ),
        pytest.param(
            pl.Decimal(38, 38),
            Decimal("0." + "9" * 38),
            {"Decimal": [38, 38]},
            id="max-scale",
        ),
        pytest.param(
            pl.Datetime("ns", "Asia/Kathmandu"),
            datetime(1970, 1, 1, tzinfo=ZoneInfo("Asia/Kathmandu")),
            {"Datetime": ["ns", "Asia/Kathmandu"]},
            id="non-utc-nanoseconds",
        ),
        pytest.param(
            pl.Datetime("us"),
            datetime(1970, 1, 1),
            {"Datetime": ["us", None]},
            id="naive-microseconds",
        ),
        pytest.param(
            pl.Duration("ms"), timedelta(milliseconds=-1), {"Duration": "ms"}, id="ms"
        ),
        pytest.param(
            pl.Duration("us"), timedelta(microseconds=-1), {"Duration": "us"}, id="us"
        ),
        pytest.param(
            pl.Categorical(pl.Categories("D15-u8", "dtype-shadow", pl.UInt8)),
            "",
            {"Categorical": ["D15-u8", "dtype-shadow", "u8"]},
            id="narrow-category-storage",
        ),
        pytest.param(
            pl.Categorical(pl.Categories("D15-u32", "dtype-shadow", pl.UInt32)),
            "",
            {"Categorical": ["D15-u32", "dtype-shadow", "u32"]},
            id="wide-category-storage",
        ),
    ],
)
def test_metadata_boundary_validity(shadow_report, dtype, present, metadata):
    lf = pl.LazyFrame({"x": [present, None]}, schema={"x": dtype})
    _assert_masks(_mask_query(lf, pl.col("x")).collect(), [False, True])
    _assert_mask_records(shadow_report(), {"column": "x", "dtype": metadata})


def test_sliced_multi_chunk_nested_column(shadow_report):
    x = pl.Series("x", [None, []], dtype=pl.List(pl.Int16))
    x.append(pl.Series("x", [[None], None], dtype=x.dtype))
    df = x.slice(1).to_frame()
    assert df["x"].n_chunks() == 2
    _assert_masks(_mask_query(df.lazy(), pl.col("x")).collect(), [False, False, True])
    _assert_mask_records(shadow_report(), {"column": "x", "dtype": "List(Int16)"})


def test_original_aliases_do_not_bind_a_dynamic_float_width(shadow_report):
    lf = pl.LazyFrame({"unused": [1, 2]})
    expr = pl.lit(1.0000000000000002).alias("inner").alias("outer")
    operand = {"float": "1.0000000000000002", "aliases": ["inner", "outer"]}
    _assert_masks(_mask_query(lf, expr).collect(), [False])

    q = lf.select(expr.is_null())
    assert q.collect().to_dict(as_series=False) == {"outer": [False]}
    report = shadow_report()
    _assert_mask_records(report, operand, query=1)
    (record,) = [r for r in report["records"] if r["query"] == 2]
    assert record["output"] == "outer"
    assert record["source_path"] == "Expr.Function.Boolean.IsNull"
    assert record["inputs"] == [operand]
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == record["actual"] == "Boolean"
    assert record["plan_matches"] is record["actual_matches"] is True
