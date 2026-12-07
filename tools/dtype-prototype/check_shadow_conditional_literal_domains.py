import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_record(record, operation, label, inputs, *, covered=True):
    assert record["operation"] == operation
    assert record["inputs"] == inputs
    assert record["planned"] == label
    if covered:
        assert record["diagnostic_kind"] is None
        assert record["oracle"] == label
        assert record["plan_matches"] is True
    else:
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None
    if record["source"] == "collect":
        assert record["phase"] == "returned"
        assert record["actual"] == label
        if covered:
            assert record["actual_matches"] is True


@pytest.mark.parametrize(
    ("dtype", "label", "value", "output", "output_label", "covered"),
    [
        (pl.Int8, "Int8", -128, pl.Int8, "Int8", True),
        (pl.UInt8, "UInt8", 255, pl.UInt8, "UInt8", True),
        (pl.Int8, "Int8", 128, pl.Int16, "Int16", False),
        (pl.UInt8, "UInt8", -1, pl.Int16, "Int16", False),
    ],
)
def test_ternary_integer_literal_branch_order(
    shadow_report, dtype, label, value, output, output_label, covered
):
    lf = pl.LazyFrame(
        {"p": [True, False, None], "x": [3, 5, None]},
        schema={"p": pl.Boolean, "x": dtype},
    )
    q = lf.select(
        peer_first=pl.when("p").then("x").otherwise(value),
        literal_first=pl.when("p").then(value).otherwise("x"),
    )
    expected_schema = dict.fromkeys(("peer_first", "literal_first"), output)
    assert q.collect_schema() == expected_schema
    result = q.collect()
    assert result.schema == expected_schema
    assert result.rows() == [(3, value), (value, 5), (value, None)]
    pred = {"column": "p", "dtype": "Boolean"}
    peer = {"column": "x", "dtype": label}
    literal = {"int": str(value)}
    for source in ("schema_records", "records"):
        records = {r["output"]: r for r in shadow_report()[source]}
        _assert_record(
            records["peer_first"],
            "ternary",
            output_label,
            [pred, peer, literal],
            covered=covered,
        )
        _assert_record(
            records["literal_first"],
            "ternary",
            output_label,
            [pred, literal, peer],
            covered=covered,
        )


@pytest.mark.parametrize(
    ("value", "output", "label", "covered"),
    [(255, pl.UInt8, "UInt8", True), (-1, pl.Int16, "Int16", False)],
)
def test_fill_literal_preserves_receiver_or_leaves_widening_unsupported(
    shadow_report, value, output, label, covered
):
    q = pl.LazyFrame({"x": [255, None]}, schema={"x": pl.UInt8}).select(
        pl.col("x").fill_null(value)
    )
    assert q.collect_schema() == {"x": output}
    if covered:
        result = q.collect()
    else:
        with pytest.deprecated_call(match="will raise an error in 3.0"):
            result = q.collect()
    assert result.schema == {"x": output}
    assert result["x"].to_list() == [255, value]
    inputs = [{"column": "x", "dtype": "UInt8"}, {"int": str(value)}]
    for source in ("schema_records", "records"):
        (record,) = shadow_report()[source]
        _assert_record(record, "fill_null", label, inputs, covered=covered)


def test_coalesce_literal_fits_the_aligned_typed_domain(shadow_report):
    lf = pl.LazyFrame(
        {"a": [1, None, None], "b": [None, 300, None]},
        schema={"a": pl.UInt8, "b": pl.UInt16},
    )
    q = lf.select(
        literal_first=pl.coalesce(pl.lit(511), pl.lit(None), "a", "b"),
        literal_last=pl.coalesce(pl.lit(None), "a", "b", pl.lit(511), pl.lit(1024)),
    )
    expected_schema = dict.fromkeys(("literal_first", "literal_last"), pl.UInt16)
    assert q.collect_schema() == expected_schema
    result = q.collect()
    assert result.schema == expected_schema
    assert result.rows() == [(511, 1), (511, 300), (511, 511)]
    a = {"column": "a", "dtype": "UInt8"}
    b = {"column": "b", "dtype": "UInt16"}
    null = {"typed": "Null"}
    first = {"int": "511"}
    for source in ("schema_records", "records"):
        records = {r["output"]: r for r in shadow_report()[source]}
        _assert_record(
            records["literal_first"], "coalesce", "UInt16", [first, null, a, b]
        )
        _assert_record(
            records["literal_last"],
            "coalesce",
            "UInt16",
            [null, a, b, first, {"int": "1024"}],
        )


def test_missing_typed_peer_does_not_materialize_weak_literal(shadow_report):
    q = pl.LazyFrame({"x": [None, None]}, schema={"x": pl.Null}).select(
        pl.col("x").fill_null(7)
    )
    assert q.collect_schema() == {"x": pl.Int32}
    result = q.collect()["x"]
    assert result.dtype == pl.Int32
    assert result.to_list() == [7, 7]
    inputs = [{"column": "x", "dtype": "Null"}, {"int": "7"}]
    for source in ("schema_records", "records"):
        (record,) = shadow_report()[source]
        _assert_record(record, "fill_null", "Int32", inputs, covered=False)


def test_coalesce_widening_can_depend_on_weak_operand_order(shadow_report):
    high = 2**63 - 1
    lf = pl.LazyFrame({"u": [0, 2**32 - 1]}, schema={"u": pl.UInt32})
    q = lf.select(
        positive_first=pl.coalesce("u", pl.lit(high), pl.lit(-1)),
        negative_first=pl.coalesce("u", pl.lit(-1), pl.lit(high)),
    )
    # The original domain fits Int64, but +high against UInt32 first widens to UInt64.
    expected_schema = {"positive_first": pl.Int128, "negative_first": pl.Int64}
    assert q.collect_schema() == expected_schema
    result = q.collect()
    assert result.schema == expected_schema
    assert result.rows() == [(0, 0), (2**32 - 1, 2**32 - 1)]
    peer = {"column": "u", "dtype": "UInt32"}
    positive = {"int": str(high)}
    negative = {"int": "-1"}
    for source in ("schema_records", "records"):
        records = {r["output"]: r for r in shadow_report()[source]}
        _assert_record(
            records["positive_first"],
            "coalesce",
            "Int128",
            [peer, positive, negative],
            covered=False,
        )
        _assert_record(
            records["negative_first"],
            "coalesce",
            "Int64",
            [peer, negative, positive],
            covered=False,
        )
