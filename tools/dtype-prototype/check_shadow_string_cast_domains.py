import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize(
    ("strict", "wrap", "policy"),
    [
        (True, False, "strict"),
        (False, False, "non_strict"),
        (True, True, "overflowing"),
    ],
)
def test_typed_integer_boolean_and_valid_binary_cast_to_string(
    shadow_report, strict, wrap, policy
):
    source = {
        "small": pl.UInt8,
        "signed": pl.Int64,
        "unsigned": pl.UInt64,
        "wide_signed": pl.Int128,
        "wide_unsigned": pl.UInt128,
        "flag": pl.Boolean,
        "bytes": pl.Binary,
        "all_null": pl.Int16,
    }
    frame = pl.LazyFrame(
        {
            "small": [0, 255, None],
            "signed": [-(2**63), 2**63 - 1, None],
            "unsigned": [0, 2**64 - 1, None],
            "wide_signed": [-(2**127), 2**127 - 1, None],
            "wide_unsigned": [0, 2**128 - 1, None],
            "flag": [True, False, None],
            "bytes": [b"", b"\xc3\xa9", None],
            "all_null": [None, None, None],
        },
        schema=source,
    )
    q = frame.select(
        pl.col(name).cast(pl.String, strict=strict, wrap_numerical=wrap)
        for name in source
    )
    schema = dict.fromkeys(source, pl.String)
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.schema == schema
    assert out.to_dict(as_series=False) == {
        "small": ["0", "255", None],
        "signed": ["-9223372036854775808", "9223372036854775807", None],
        "unsigned": ["0", "18446744073709551615", None],
        "wide_signed": [
            "-170141183460469231731687303715884105728",
            "170141183460469231731687303715884105727",
            None,
        ],
        "wide_unsigned": ["0", "340282366920938463463374607431768211455", None],
        "flag": ["true", "false", None],
        "bytes": ["", "é", None],
        "all_null": [None, None, None],
    }
    report = shadow_report()
    for kind in ("schema_records", "records"):
        assert [r["output"] for r in report[kind]] == list(source)
        for name, record in zip(source, report[kind], strict=True):
            assert record["source_path"] == "Expr.Cast"
            assert record["parameters"] == {"target": "String", "options": policy}
            assert record["inputs"] == [{"column": name, "dtype": str(source[name])}]
            assert record["oracle"] == "String" and record["plan_matches"] is True
            if kind == "records":
                assert record["actual_matches"] is True


def test_integer_expression_cast_exposed_by_resolved_modulus(shadow_report):
    q = pl.LazyFrame().select(key=(pl.int_range(0, 6) % 3).cast(pl.String))
    out = q.collect()
    assert out.schema == {"key": pl.String}
    assert out["key"].to_list() == ["0", "1", "2", "0", "1", "2"]
    (record,) = shadow_report()["records"]
    assert record["source_path"] == "Expr.Cast"
    assert record["inputs"][0]["oracle"] == "Int64"
    assert record["oracle"] == "String" and record["actual_matches"] is True


def test_cast_distinguishes_typed_untyped_and_null_literals(shadow_report):
    q = pl.LazyFrame().select(
        typed=pl.lit(7, pl.Int8).cast(pl.String),
        dynamic=pl.lit(7).cast(pl.String),
        missing=pl.lit(None).cast(pl.String),
    )
    assert q.collect().to_dict(as_series=False) == {
        "typed": ["7"],
        "dynamic": ["7"],
        "missing": [None],
    }
    typed, dynamic, missing = shadow_report()["records"]
    assert typed["inputs"] == [{"typed": "Int8"}]
    assert missing["inputs"] == [{"typed": "Null"}]
    assert typed["actual_matches"] is True and missing["actual_matches"] is True
    assert dynamic["inputs"] == [{"int": "7"}]
    assert dynamic["diagnostic_kind"] == "Unsupported" and dynamic["oracle"] is None


@pytest.mark.parametrize(
    ("strict", "wrap", "policy", "error", "match"),
    [
        (True, False, "strict", pl.exceptions.InvalidOperationError, "conversion from"),
        (False, False, "non_strict", None, None),
        (True, True, "overflowing", pl.exceptions.ComputeError, "invalid utf8"),
    ],
)
def test_binary_invalid_utf8_is_not_a_dtype_rejection(
    shadow_report, strict, wrap, policy, error, match
):
    q = pl.LazyFrame({"b": [b"a", b"\xff", None, b"\xc3\xa9"]}).select(
        decoded=pl.col("b").cast(pl.String, strict=strict, wrap_numerical=wrap)
    )
    assert q.collect_schema() == {"decoded": pl.String}
    if error is None:
        assert q.collect()["decoded"].to_list() == ["a", None, None, "é"]
    else:
        with pytest.raises(error, match=match):
            q.collect()
    (r,) = shadow_report()["records"]
    assert r["inputs"] == [{"column": "b", "dtype": "Binary"}]
    assert r["parameters"] == {"target": "String", "options": policy}
    assert r["oracle"] == "String" and r["diagnostic_kind"] is None
    if error is None:
        assert r["actual_matches"] is True
    else:
        assert r["phase"] == "planned" and r["actual"] is None
        assert r["error"] == ("ComputeError" if wrap else "InvalidOperation")


def test_string_cast_recurses_through_list_struct_and_binary_children(shadow_report):
    struct = pl.List(pl.Struct({"n": pl.Int16, "ok": pl.Boolean}))
    target = pl.List(pl.Struct({"n": pl.String, "ok": pl.String}))
    q = pl.LazyFrame(
        {"rows": [[{"n": -1, "ok": False}, None], None], "b": [[b"\xff", b"b"], None]},
        schema={"rows": struct, "b": pl.List(pl.Binary)},
    ).select(
        rows=pl.col("rows").cast(target, strict=True),
        b=pl.col("b").cast(pl.List(pl.String), strict=False),
    )
    out = q.collect()
    assert out.schema == {"rows": target, "b": pl.List(pl.String)}
    assert out.to_dict(as_series=False) == {
        "rows": [[{"n": "-1", "ok": "false"}, None], None],
        "b": [[None, "b"], None],
    }
    rows, binary = shadow_report()["records"]
    assert rows["oracle"] == {"List": {"Struct": [["n", "String"], ["ok", "String"]]}}
    assert binary["oracle"] == {"List": "String"}
    assert rows["actual_matches"] is True and binary["actual_matches"] is True
