from decimal import Decimal

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("dtype", "low", "high", "absent"),
    [
        (pl.Int8, -(2**7), 2**7 - 1, 0),
        (pl.UInt8, 0, 2**8 - 1, 1),
        (pl.Int64, -(2**63), 2**63 - 1, 0),
        (pl.UInt64, 0, 2**64 - 1, 1),
        (pl.Int128, -(2**127), 2**127 - 1, 0),
        (pl.UInt128, 0, 2**127 - 1, 1),
    ],
)
def test_index_of_exact_integer_and_null_needles(
    shadow_report, dtype, low, high, absent
):
    q = pl.LazyFrame({"values": [None, low, high]}, schema={"values": dtype}).select(
        lo=pl.col("values").index_of(low),
        hi=pl.col("values").index_of(high),
        miss=pl.col("values").index_of(absent),
        null=pl.col("values").index_of(None),
    )
    index = pl.get_index_type()
    expected = dict.fromkeys(["lo", "hi", "miss", "null"], index)
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "lo": [1],
        "hi": [2],
        "miss": [None],
        "null": [0],
    }

    report = shadow_report()
    for source in ("schema_records", "records"):
        records = report[source]
        assert [r["inputs"][1] for r in records] == [
            {"int": str(low)},
            {"int": str(high)},
            {"int": str(absent)},
            {"typed": "Null"},
        ]
        assert all(r["operation"] == "index_of" for r in records)
        assert all(
            r["oracle"] == str(index) and r["plan_matches"] is True for r in records
        )
    assert all(r["actual_matches"] is True for r in report["records"])


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (pl.Int8, 128),
        (pl.UInt8, -1),
        (pl.Int32, -(2**31) - 1),
        (pl.Int64, 2**63),
        (pl.UInt64, 2**64),
    ],
)
def test_index_of_rejects_out_of_range_before_searching(shadow_report, dtype, value):
    q = pl.LazyFrame({"n": [None, 1]}, schema={"n": dtype}).select(
        out=pl.col("n").index_of(value)
    )
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="cannot cast .* losslessly"
    ):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["inputs"][1] == {"int": str(value)}
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None and r["planned"] is None


def test_index_of_same_value_different_declared_needle_domain(shadow_report):
    frame = pl.LazyFrame(
        {"tiny": [None, 17], "wide": [None, 255]},
        schema={"tiny": pl.UInt8, "wide": pl.Int16},
    )
    bad = frame.select(out=pl.col("tiny").index_of(pl.lit(17, pl.UInt16)))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="cannot cast losslessly"
    ):
        bad.collect_schema()
    result = frame.select(
        exact_value=pl.col("tiny").index_of(17),
        exact_type=pl.col("tiny").index_of(pl.lit(17, pl.UInt8)),
        narrower_type=pl.col("wide").index_of(pl.lit(255, pl.UInt8)),
    ).collect()
    assert result.to_dict(as_series=False) == {
        "exact_value": [1],
        "exact_type": [1],
        "narrower_type": [1],
    }
    report = shadow_report()
    (invalid,) = report["schema_records"]
    assert invalid["inputs"][1] == {"typed": "UInt16"}
    assert invalid["diagnostic_kind"] == "Invalid"
    assert all(r["actual_matches"] is True for r in report["records"])


def test_index_of_preserves_typed_uint128_above_signed_max(shadow_report):
    value = 2**127 + 3
    frame = pl.LazyFrame({"n": pl.Series("n", [0, value], dtype=pl.UInt128)})
    needle = pl.lit(pl.Series("value", [value], dtype=pl.UInt128)).first()
    result = frame.select(out=pl.col("n").index_of(needle)).collect()
    assert result.schema == {"out": pl.get_index_type()}
    assert result["out"].to_list() == [1]
    (r,) = shadow_report()["records"]
    assert r["inputs"][1]["oracle"] == "UInt128"
    assert r["actual_matches"] is True


def test_index_of_uint64_domain_fits_int128_receiver(shadow_report):
    value = 2**64 - 1
    frame = pl.LazyFrame({"n": [-1, value]}, schema={"n": pl.Int128})
    result = frame.select(out=pl.col("n").index_of(pl.lit(value, pl.UInt64))).collect()
    assert result.schema == {"out": pl.get_index_type()}
    assert result["out"].to_list() == [1]
    (r,) = shadow_report()["records"]
    assert r["inputs"][1] == {"typed": "UInt64"}
    assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("dtype", "present", "outside"),
    [(pl.Float32, 2**24 - 1, 2**24), (pl.Decimal(4, 2), 99, 100)],
)
def test_index_of_integer_into_float_or_decimal(shadow_report, dtype, present, outside):
    value = Decimal(present) if dtype.is_decimal() else float(present)
    frame = pl.LazyFrame({"n": [None, value]}, schema={"n": dtype})
    assert frame.select(out=pl.col("n").index_of(present)).collect()[
        "out"
    ].to_list() == [1]
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="cannot cast .* losslessly"
    ):
        frame.select(out=pl.col("n").index_of(outside)).collect_schema()
    report = shadow_report()
    (valid,) = report["records"]
    (invalid,) = report["schema_records"]
    assert valid["actual_matches"] is True
    assert invalid["diagnostic_kind"] == "Invalid"


def test_index_of_typed_needle_does_not_assert_scalar_shape(shadow_report):
    q = pl.LazyFrame(
        {"n": [1, 2], "needle": [2, 1]}, schema={"n": pl.Int16, "needle": pl.Int16}
    ).select(out=pl.col("n").index_of(pl.col("needle")))
    with pytest.raises(
        pl.exceptions.ShapeError, match="'element' must be a scalar value"
    ):
        q.collect_schema()
    (r,) = shadow_report()["schema_records"]
    assert r["inputs"][1] == {"column": "needle", "dtype": "Int16"}
    assert r["oracle"] == str(pl.get_index_type())
    assert r["diagnostic_kind"] is None and r["planned"] is None


def test_search_sorted_inserts_instead_of_casting_to_receiver_domain(shadow_report):
    frame = pl.LazyFrame({"n": [0, 100, 255]}, schema={"n": pl.UInt8})
    expr = pl.col("n")
    assert frame.select(out=expr.search_sorted(256, side="left")).collect()[
        "out"
    ].to_list() == [3]
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="cannot cast 256 losslessly"
    ):
        frame.select(out=expr.index_of(256)).collect_schema()
    report = shadow_report()
    (insert,) = report["records"]
    (find,) = report["schema_records"]
    assert insert["operation"] == "search_sorted"
    assert find["operation"] == "index_of" and find["diagnostic_kind"] == "Invalid"
