import polars as pl
import pytest
from check_shadow_eval import assert_typed
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("dtype", "value", "literal", "expected"),
    [
        (pl.Int8, 2, -3, (-1, 5, -5, -6)),
        (pl.UInt8, 2, 2, (4, 0, 0, 4)),
    ],
)
def test_original_integer_literal_arithmetic_in_both_orders(
    shadow_report, dtype, value, literal, expected
):
    n, lit = pl.col("n"), pl.lit(literal)
    q = pl.LazyFrame({"n": [value, None]}, schema={"n": dtype}).select(
        add=n + lit,
        radd=lit + n,
        sub=n - lit,
        rsub=lit - n,
        mul=n * lit,
        rmul=lit * n,
    )
    schema = dict.fromkeys(("add", "radd", "sub", "rsub", "mul", "rmul"), dtype)
    assert q.collect_schema() == schema
    add, sub, rsub, mul = expected
    assert q.collect().rows() == [(add, add, sub, rsub, mul, mul), (None,) * 6]
    operands = [{"column": "n", "dtype": str(dtype)}, {"int": str(literal)}]
    for lane in ("schema_records", "records"):
        records = shadow_report()[lane]
        assert [r["output"] for r in records] == list(schema)
        for i, record in enumerate(records):
            op = ("Plus", "Minus", "Multiply")[i // 2]
            assert record["source_path"] == f"Expr.BinaryExpr.{op}"
            assert record["inputs"] == (operands[::-1] if i % 2 else operands)
            assert_typed(record, str(dtype))


@pytest.mark.parametrize(
    ("dtype", "literal"),
    [
        (pl.Int8, -128),
        (pl.Int8, 127),
        (pl.Int64, -(2**63)),
        (pl.UInt64, 2**64 - 1),
        (pl.Int128, -(2**127)),
        (pl.UInt128, 2**127 - 1),  # largest representable weak integer
    ],
)
def test_integer_literal_fit_at_boundaries(shadow_report, dtype, literal):
    q = pl.LazyFrame({"n": [0, None]}, schema={"n": dtype}).select(
        out=pl.lit(literal) + pl.col("n")
    )
    assert q.collect_schema() == {"out": dtype}
    assert q.collect()["out"].to_list() == [literal, None]
    for lane in ("schema_records", "records"):
        (record,) = shadow_report()[lane]
        assert record["inputs"] == [
            {"int": str(literal)},
            {"column": "n", "dtype": str(dtype)},
        ]
        assert_typed(record, str(dtype))


def test_struct_parent_uses_child_type_and_keeps_sibling(shadow_report):
    frame = pl.LazyFrame(
        {"s": [{"x": 4, "label": "a"}, None, {"x": None, "label": "b"}]},
        schema={"s": pl.Struct({"x": pl.Int64, "label": pl.String})},
    )
    s, x = pl.col("s").struct, pl.field("x")
    q = frame.select(
        picked=s.eval((x + 1).alias("next"), pl.field("label")),
        extended=s.with_fields(x=x + 1, remaining=10 - x),
    )
    assert q.collect_schema() == {
        "picked": pl.Struct({"next": pl.Int64, "label": pl.String}),
        "extended": pl.Struct(
            {"x": pl.Int64, "label": pl.String, "remaining": pl.Int64}
        ),
    }
    assert q.collect().rows() == [
        ({"next": 5, "label": "a"}, {"x": 5, "label": "a", "remaining": 6}),
        (None, None),
        ({"next": None, "label": "b"}, {"x": None, "label": "b", "remaining": None}),
    ]
    for lane in ("schema_records", "records"):
        picked, extended = shadow_report()[lane]
        assert picked["operation"] == "struct.eval"
        assert extended["operation"] == "struct.with_fields"
        assert_typed(picked, {"Struct": [["next", "Int64"], ["label", "String"]]})
        assert_typed(
            extended,
            {"Struct": [["x", "Int64"], ["label", "String"], ["remaining", "Int64"]]},
        )
        field = {"binding": "field", "field": "x", "dtype": "Int64"}
        picked_add, sibling = picked["inputs"][1:]
        assert sibling == {"binding": "field", "field": "label", "dtype": "String"}
        assert picked_add["aliases"] == ["next"]
        added, subtracted = extended["inputs"][1:]
        for child, operation, inputs in (
            (picked_add, "add", [field, {"int": "1"}]),
            (added, "add", [field, {"int": "1"}]),
            (subtracted, "sub", [{"int": "10"}, field]),
        ):
            assert child["operation"] == operation and child["inputs"] == inputs
            assert child["oracle"] == "Int64" and child["diagnostic_kind"] is None


def test_out_of_range_integers_do_not_inherit_the_peer_dtype(shadow_report):
    q = pl.LazyFrame({"s": [0], "u": [1]}, schema={"s": pl.Int8, "u": pl.UInt8})
    s, u = pl.col("s"), pl.col("u")
    q = q.select(above=s + 128, below=-129 - s, negative=u * -1, unsigned=256 + u)
    assert q.collect_schema() == {
        "above": pl.Int16,
        "below": pl.Int16,
        "negative": pl.Int16,
        "unsigned": pl.UInt16,
    }
    assert q.collect().row(0) == (128, -129, -1, 257)
    for lane in ("schema_records", "records"):
        records = shadow_report()[lane]
        assert [r["output"] for r in records] == [
            "above",
            "below",
            "negative",
            "unsigned",
        ]
        for r in records:
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is None and r["plan_matches"] is None


def test_integer_arithmetic_does_not_invent_literal_provenance(shadow_report):
    n = pl.col("n")
    q = pl.LazyFrame({"n": [1]}, schema={"n": pl.UInt8}).select(
        weak=pl.lit(1) + pl.lit(2),
        folded=n + (pl.lit(1) + pl.lit(2)),
        default_result=n + (pl.lit(8) // pl.lit(4)),
        opaque=n.map_batches(lambda s: s, return_dtype=pl.UInt8) * 2,
        materialized=n + pl.lit(2, dtype=pl.Int32),
    )
    assert q.collect_schema().names() == [
        "weak",
        "folded",
        "default_result",
        "opaque",
        "materialized",
    ]
    weak, folded, default_result, opaque, materialized = shadow_report()[
        "schema_records"
    ]
    assert weak["inputs"] == [{"int": "1"}, {"int": "2"}]
    assert folded["inputs"][1] == {"add": weak["inputs"]}
    assert "#31386" in folded["diagnostic"]
    assert default_result["inputs"][1]["inputs"] == [{"int": "8"}, {"int": "4"}]
    assert default_result["inputs"][1]["oracle"] == "Int32"
    assert opaque["inputs"][0] == {"unavailable": "opaque expression"}
    for r in (weak, folded, default_result, opaque):
        assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
    assert materialized["inputs"][1] == {"typed": "Int32"}
    assert_typed(materialized, "Int32")


@pytest.mark.parametrize("wrapper", ["sort", "reverse", "slice", "filter"])
def test_standalone_wrapper_default_does_not_type_its_parent(shadow_report, wrapper):
    lit = pl.lit(2)
    if wrapper == "slice":
        wrapped = lit.slice(0, 1)
    elif wrapper == "filter":
        wrapped = lit.filter(pl.lit(True))
    else:
        wrapped = getattr(lit, wrapper)()
    u = pl.col("u")
    frame = pl.LazyFrame({"u": [1]}, schema={"u": pl.UInt8})
    q = frame.select(
        standalone=wrapped,
        direct=u + wrapped,
        nested=u + (wrapped + 1),
        swapped=(1 + wrapped) + u,
        chain=u + wrapped.alias("weak").sort(),
    )
    assert q.collect_schema() == {
        "standalone": pl.Int32,
        "direct": pl.UInt8,
        "nested": pl.UInt8,
        "swapped": pl.UInt8,
        "chain": pl.UInt8,
    }
    assert q.collect().row(0) == (2, 3, 4, 4, 3)
    for lane in ("schema_records", "records"):
        root, direct, nested, swapped, chain = shadow_report()[lane]
        assert_typed(root, "Int32")
        for r in (direct, nested, swapped, chain):
            assert r["diagnostic_kind"] == "Unsupported"
            assert r["oracle"] is None and r["plan_matches"] is None
        assert direct["inputs"][1]["oracle"] == "Int32"
        for r, index in ((nested, 1), (swapped, 0)):
            child = r["inputs"][index]
            assert child["oracle"] is None
            assert child["inputs"][1 - index]["oracle"] == "Int32"
        assert chain["inputs"][1]["oracle"] is None
        assert chain["inputs"][1]["inputs"][0]["aliases"] == ["weak"]


def test_authored_integer_width_is_not_a_standalone_default(shadow_report):
    n = pl.col("n")
    typed = pl.lit(2, dtype=pl.UInt8)
    cast = n.cast(pl.UInt8)
    q = pl.LazyFrame(
        {"n": [3], "xs": [[2, None]]},
        schema={"n": pl.Int16, "xs": pl.List(pl.UInt8)},
    ).select(
        scalar=typed + 1,
        casted=1 + cast,
        wrapped=cast + typed.sort(),
        bound=pl.col("xs").list.eval(pl.element() * 2),
        derived=cast.sort() + 1,
    )
    assert q.collect_schema() == {
        "scalar": pl.UInt8,
        "casted": pl.UInt8,
        "wrapped": pl.UInt8,
        "bound": pl.List(pl.UInt8),
        "derived": pl.UInt8,
    }
    assert q.collect().row(0) == (3, 4, 5, [4, None], 4)
    for lane in ("schema_records", "records"):
        scalar, casted, wrapped, bound, derived = shadow_report()[lane]
        for r in (scalar, casted, wrapped):
            assert_typed(r, "UInt8")
        assert_typed(bound, "List(UInt8)")
        assert bound["inputs"][1]["inputs"] == [
            {"binding": "element", "dtype": "UInt8"},
            {"int": "2"},
        ]
        assert scalar["inputs"] == [{"typed": "UInt8"}, {"int": "1"}]
        assert casted["inputs"][0] == {"int": "1"}
        assert casted["inputs"][1]["operation"] == "cast"
        assert wrapped["inputs"][1]["inputs"] == [{"typed": "UInt8"}]
        assert derived["diagnostic_kind"] == "Unsupported"
        assert derived["inputs"][0]["oracle"] == "UInt8" and derived["oracle"] is None
