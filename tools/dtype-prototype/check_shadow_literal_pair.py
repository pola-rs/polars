import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

FLOOR = "Expr.BinaryExpr.FloorDivide"
MOD = "Expr.BinaryExpr.Modulus"


@pytest.mark.parametrize(
    ("left", "right", "value"),
    [(10, 3, (3, 1)), (-7, 3, (-3, 2)), (7, -3, (-3, -2)), (1, 0, (None, None))],
)
def test_root_literal_pair_has_stable_default_int32(shadow_report, left, right, value):
    a, b = pl.lit(left), pl.lit(right)
    q = pl.LazyFrame({"dummy": [0]}).select(floor=a // b, modulus=a % b)
    schema = {"floor": pl.Int32, "modulus": pl.Int32}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.row(0) == value
    for lane in ("schema_records", "records"):
        records = shadow_report()[lane]
        assert [r["source_path"] for r in records] == [FLOOR, MOD]
        for r in records:
            assert r["inputs"] == [{"int": str(left)}, {"int": str(right)}]
            assert r["oracle"] == r["planned"] == "Int32"
            assert r["plan_matches"] is True
            if lane == "records":
                assert r["actual"] == "Int32" and r["actual_matches"] is True


def test_modulus_at_default_signed_min_and_typed_pair_control(shadow_report):
    minimum = pl.lit(-(2**31))
    a, b = pl.lit(-128, dtype=pl.Int8), pl.lit(-1, dtype=pl.Int8)
    q = pl.LazyFrame({"dummy": [0]}).select(
        dynamic_mod=minimum % pl.lit(-1),
        typed_floor=a // b,
        typed_mod=a % b,
    )
    schema = {"dynamic_mod": pl.Int32, "typed_floor": pl.Int8, "typed_mod": pl.Int8}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.row(0) == (0, -128, 0)
    for lane in ("schema_records", "records"):
        dynamic_mod, typed_floor, typed_mod = shadow_report()[lane]
        assert dynamic_mod["inputs"] == [{"int": str(-(2**31))}, {"int": "-1"}]
        assert dynamic_mod["oracle"] == dynamic_mod["planned"] == "Int32"
        for r in (typed_floor, typed_mod):
            assert r["inputs"] == [{"typed": "Int8"}, {"typed": "Int8"}]
            assert r["oracle"] == r["planned"] == "Int8"
        if lane == "records":
            assert all(
                r["actual_matches"] is True
                for r in (dynamic_mod, typed_floor, typed_mod)
            )


def test_literal_pair_default_width_boundaries_remain_unresolved(shadow_report):
    q = pl.LazyFrame({"dummy": [0]}).select(
        grows=pl.lit(-(2**31)) // pl.lit(-1),
        shrinks=pl.lit(2**40) % pl.lit(3),
        wide_zero=pl.lit(2**40) // pl.lit(0),
        min_i128=pl.lit(-(2**127)) // pl.lit(-1),
    )
    # Do not infer the result width from the declared field on an unproved tier.
    assert q.collect_schema().names() == ["grows", "shrinks", "wide_zero", "min_i128"]
    records = shadow_report()["schema_records"]
    assert len(records) == 4
    for r, (left, right) in zip(
        records, [(-(2**31), -1), (2**40, 3), (2**40, 0), (-(2**127), -1)], strict=True
    ):
        assert r["inputs"] == [{"int": str(left)}, {"int": str(right)}]
        assert r["diagnostic_kind"] == "Unsupported"
        assert r["oracle"] is None


def test_nested_literal_pair_is_not_a_typed_int32_operand(shadow_report):
    frame = pl.LazyFrame({"f": [1.0]}, schema={"f": pl.Float32})
    floor = pl.lit(8).alias("numerator") // pl.lit(2)
    modulus = pl.lit(8) % pl.lit(3).alias("divisor")
    q = frame.select(
        floor_out=pl.col("f") + floor,
        modulus_out=modulus + pl.col("f"),
    )
    schema = {"floor_out": pl.Float32, "modulus_out": pl.Float32}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.rows() == [(5.0, 3.0)]

    for lane in ("schema_records", "records"):
        floor_out, modulus_out = shadow_report()[lane]
        for r, i, operands in (
            (floor_out, 1, [{"int": "8", "aliases": ["numerator"]}, {"int": "2"}]),
            (modulus_out, 0, [{"int": "8"}, {"int": "3", "aliases": ["divisor"]}]),
        ):
            assert r["operation"] == "add"
            assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
            assert r["inputs"][i]["inputs"] == operands
            if lane == "records":
                assert r["actual"] == "Float32" and r["plan_actual_matches"] is True


def test_literal_pair_scope_does_not_change_folded_addition_31386(shadow_report):
    frame = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    q = frame.select(pl.col("x") + (pl.lit(300) + pl.lit(-1)))
    assert q.collect_schema() == {"x": pl.Int16}
    (r,) = shadow_report()["schema_records"]
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
    assert r["diagnostic"] == "#31386: unresolved typing of a folded integer subtree"
    assert r["inputs"][1] == {"add": [{"int": "300"}, {"int": "-1"}]}
