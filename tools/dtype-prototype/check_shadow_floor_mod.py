import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

FLOOR_MOD_PATHS = {"Expr.BinaryExpr.FloorDivide", "Expr.BinaryExpr.Modulus"}


def assert_domains(shadow_report, expected):
    report = shadow_report()
    for lane in ("schema_records", "records"):
        records = [r for r in report[lane] if r["source_path"] in FLOOR_MOD_PATHS]
        assert [r["output"] for r in records] == list(expected)
        for r in records:
            dtype = expected[r["output"]]
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == r["planned"] == str(dtype)
            assert r["plan_matches"] is True
            if lane == "records":
                assert r["actual"] == str(dtype) and r["actual_matches"] is True


def test_floor_mod_signed_values_and_zero_in_both_orientations(shadow_report):
    frame = pl.LazyFrame({"n": [-7, 0, 7, None]}, schema={"n": pl.Int8})
    n = pl.col("n")
    q = frame.select(
        floor_right=n // -3,
        mod_right=n % -3,
        floor_left=-3 // n,
        mod_left=-3 % n,
        floor_zero=n // 0,
        mod_zero=n % 0,
    )
    expected = dict.fromkeys(
        (
            "floor_right",
            "mod_right",
            "floor_left",
            "mod_left",
            "floor_zero",
            "mod_zero",
        ),
        pl.Int8,
    )
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.rows() == [
        (2, -1, 0, -3, None, None),
        (0, 0, None, None, None, None),
        (-3, -2, -1, 4, None, None),
        (None, None, None, None, None, None),
    ]
    assert_domains(shadow_report, expected)
    floor_right, _, floor_left, _, _, _ = [
        r for r in shadow_report()["records"] if r["source_path"] in FLOOR_MOD_PATHS
    ]
    operands = [{"column": "n", "dtype": "Int8"}, {"int": "-3"}]
    assert floor_right["inputs"] == operands
    assert floor_left["inputs"] == operands[::-1]


@pytest.mark.parametrize(
    ("peer", "values", "literal", "result_dtype", "expected"),
    [
        pytest.param(
            pl.Int8, [-128, 127], 128, pl.Int16, [(-1, 0), (0, 1)], id="signed"
        ),
        pytest.param(
            pl.UInt8, [0, 255], 256, pl.UInt16, [(0, None), (0, 1)], id="unsigned"
        ),
        pytest.param(
            pl.UInt8, [0, 255], -3, pl.Int16, [(0, None), (-85, 252)], id="mixed-sign"
        ),
        pytest.param(
            pl.Int64,
            [-(2**63), 2**63 - 1],
            2**63,
            pl.Int128,
            [(-1, 0), (0, 1)],
            id="signed-to-128",
        ),
        pytest.param(
            pl.UInt64,
            [0, 2**64 - 1],
            -1,
            pl.Int128,
            [(0, None), (-(2**64 - 1), 2**64 - 2)],
            id="unsigned-to-signed-128",
        ),
        pytest.param(
            pl.UInt64,
            [0, 2**64 - 1],
            2**64,
            pl.UInt128,
            [(0, None), (0, 1)],
            id="unsigned-to-128",
        ),
    ],
)
def test_floor_mod_covers_full_peer_and_exact_literal(
    shadow_report, peer, values, literal, result_dtype, expected
):
    n = pl.col("n")
    q = pl.LazyFrame({"n": values}, schema={"n": peer}).select(
        floor=n // literal, rem=literal % n
    )
    schema = {"floor": result_dtype, "rem": result_dtype}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.rows() == expected
    assert_domains(shadow_report, schema)


def test_floor_mod_int128_minimum_wraps_without_dtype_promotion(shadow_report):
    minimum = -(2**127)
    n = pl.col("n")
    q = pl.LazyFrame({"n": [-1, 2, 0, None]}, schema={"n": pl.Int64}).select(
        floor=minimum // n, rem=minimum % n
    )
    expected = {"floor": pl.Int128, "rem": pl.Int128}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.rows() == [
        (minimum, 0),
        (minimum // 2, 0),
        (None, None),
        (None, None),
    ]
    assert_domains(shadow_report, expected)
    for r in shadow_report()["records"]:
        if r["source_path"] in FLOOR_MOD_PATHS:
            assert r["inputs"][0] == {"int": str(minimum)}


def test_floor_mod_uint128_can_keep_nonnegative_literal_without_narrowing(
    shadow_report,
):
    maximum = 2**128 - 1
    n = pl.col("n")
    q = pl.LazyFrame({"n": [maximum]}, schema={"n": pl.UInt128}).select(
        floor=n // 2, rem=n % 2
    )
    schema = {"floor": pl.UInt128, "rem": pl.UInt128}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.rows() == [(2**127 - 1, 1)]
    assert_domains(shadow_report, schema)


def test_floor_mod_explicit_scalar_is_not_a_dynamic_literal(shadow_report):
    frame = pl.LazyFrame({"n": [255]}, schema={"n": pl.UInt8})
    n = pl.col("n")
    typed = pl.lit(2, dtype=pl.Int32)
    q = frame.select(
        dynamic_floor=n // 2,
        dynamic_mod=n % 2,
        typed_floor=n // typed,
        typed_mod=n % typed,
    )
    expected = {
        "dynamic_floor": pl.UInt8,
        "dynamic_mod": pl.UInt8,
        "typed_floor": pl.Int32,
        "typed_mod": pl.Int32,
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.row(0) == (127, 1, 127, 1)
    assert_domains(shadow_report, expected)
    for r in shadow_report()["records"]:
        if r["source_path"] in FLOOR_MOD_PATHS:
            assert r["inputs"][1] == (
                {"int": "2"}
                if r["output"].startswith("dynamic_")
                else {"typed": "Int32"}
            )


def test_uint128_with_negative_literal_has_no_common_integer_domain(shadow_report):
    n = pl.col("n")
    q = pl.LazyFrame({"n": [7]}, schema={"n": pl.UInt128}).select(
        floor=n // -2, rem=n % -2
    )
    # The legacy signed lane happens to hold this row, not the full UInt128 domain.
    expected = {"floor": pl.Int128, "rem": pl.Int128}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.rows() == [(-4, -1)]
    for lane in ("schema_records", "records"):
        records = [
            r for r in shadow_report()[lane] if r["source_path"] in FLOOR_MOD_PATHS
        ]
        assert len(records) == 2
        for r in records:
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is None
            assert r["inputs"] == [{"column": "n", "dtype": "UInt128"}, {"int": "-2"}]
