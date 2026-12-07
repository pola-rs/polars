import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_typed(record, target, result):
    assert record["operation"] == "replace_strict"
    assert record["parameters"] == {"target": target}
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == result
    assert record["plan_matches"] is True


@pytest.mark.parametrize("as_series", [False, True], ids=["scalar", "series"])
def test_explicit_nested_target_with_typed_mapping(shadow_report, as_series):
    dtype = pl.List(pl.Int16)
    if as_series:
        old = pl.Series([1], dtype=pl.Int16)
        new = pl.Series([[7, 8]], dtype=dtype)
    else:
        old = pl.lit(1, dtype=pl.Int16)
        new = pl.lit([7, 8], dtype=dtype)
    q = pl.LazyFrame({"x": [1, 1]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict(old, new, return_dtype=dtype)
    )
    assert q.collect_schema() == {"out": dtype}
    result = q.collect()["out"]
    assert result.dtype == dtype
    assert result.to_list() == [[7, 8], [7, 8]]
    origin = "series" if as_series else "typed"
    report = shadow_report()
    (schema,) = report["schema_records"]
    (collect,) = report["records"]
    for r in (schema, collect):
        _assert_typed(r, "List(Int16)", "List(Int16)")
        assert r["inputs"] == [
            {"column": "x", "dtype": "Int32"},
            {origin: "Int16"},
            {origin: "List(Int16)"},
        ]
    assert collect["actual"] == "List(Int16)"
    assert collect["actual_matches"] is True


@pytest.mark.shadow_finding_probe
def test_empty_mapping_on_all_null_input_ignores_explicit_type_at_runtime(
    shadow_report, request
):
    if not request.config.getoption("--dtype-shadow-report-only", default=False):
        pytest.skip(
            "report-only fixture for the empty strict mapping dtype discrepancy"
        )
    q = pl.LazyFrame({"x": [None, None]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict(
            pl.lit([], dtype=pl.List(pl.Int16)),
            pl.lit([], dtype=pl.List(pl.UInt8)),
            return_dtype=pl.UInt8,
        )
    )
    assert q.collect_schema() == {"out": pl.UInt8}
    result = q.collect()["out"]
    assert result.dtype in (pl.Int32, pl.UInt8)
    assert result.to_list() == [None, None]
    report = shadow_report()
    (schema,) = report["schema_records"]
    (collect,) = report["records"]
    for r in (schema, collect):
        _assert_typed(r, "UInt8", "UInt8")
        assert r["inputs"] == [
            {"column": "x", "dtype": "Int32"},
            {"typed": "List(Int16)"},
            {"typed": "List(UInt8)"},
        ]
    agrees = result.dtype == pl.UInt8
    assert collect["actual"] == str(result.dtype)
    assert collect["actual_matches"] is agrees
    assert collect["plan_actual_matches"] is agrees


def test_null_key_is_a_nonempty_mapping(shadow_report):
    q = pl.LazyFrame({"x": [None, None]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict([None], 7, return_dtype=pl.UInt8)
    )
    result = q.collect()["out"]
    assert result.dtype == pl.UInt8
    assert result.to_list() == [7, 7]
    (r,) = shadow_report()["records"]
    _assert_typed(r, "UInt8", "UInt8")
    assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ([], [], "must specify which values to replace"),
        ([1], [256], "conversion from .* to .* failed"),
    ],
    ids=["empty-on-present-input", "strict-value-overflow"],
)
def test_explicit_type_does_not_make_mapping_values_valid(
    shadow_report, old, new, message
):
    q = pl.LazyFrame({"x": [1]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict(old, new, return_dtype=pl.UInt8)
    )
    assert q.collect_schema() == {"out": pl.UInt8}
    with pytest.raises(pl.exceptions.InvalidOperationError, match=message):
        q.collect()
    (r,) = shadow_report()["records"]
    _assert_typed(r, "UInt8", "UInt8")
    assert r["error"] == "InvalidOperation"
    assert r["actual"] is None


def test_explicit_type_does_not_bypass_old_key_cast_proof(shadow_report):
    q = pl.LazyFrame({"x": [1]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict(["1"], [7], return_dtype=pl.UInt8)
    )
    assert q.collect_schema() == {"out": pl.UInt8}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot use values"):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["diagnostic"].startswith("operand[1]:")
    assert r["oracle"] is None
    assert r["error"] == "InvalidOperation"


@pytest.mark.parametrize("force_type", [False, True], ids=["implicit", "explicit"])
def test_empty_mapping_with_default_broadcasts_the_result_type(
    shadow_report, force_type
):
    q = pl.LazyFrame({"x": [1, None]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict(
            [],
            [],
            default=pl.lit(7, dtype=pl.Int16),
            return_dtype=pl.UInt8 if force_type else None,
        )
    )
    dtype, label = (pl.UInt8, "UInt8") if force_type else (pl.Int16, "Int16")
    result = q.collect()["out"]
    assert result.dtype == dtype
    assert result.to_list() == [7, 7]
    (r,) = shadow_report()["records"]
    _assert_typed(r, label if force_type else None, label)
    assert r["actual_matches"] is True


def test_implicit_type_with_unproven_nonempty_mapping_stays_unsupported(shadow_report):
    q = pl.LazyFrame({"x": [1]}, schema={"x": pl.Int32}).select(
        out=pl.col("x").replace_strict(
            pl.Series([1], dtype=pl.Int32), pl.Series([7], dtype=pl.UInt8)
        )
    )
    result = q.collect()["out"]
    assert result.dtype == pl.UInt8
    assert result.to_list() == [7]
    (r,) = shadow_report()["records"]
    assert r["parameters"] == {"target": None}
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None


@pytest.mark.parametrize("as_default", [False, True], ids=["new", "default"])
def test_target_does_not_prove_a_string_to_integer_cast(shadow_report, as_default):
    kwargs = {"default": "7"} if as_default else {}
    q = pl.LazyFrame({"x": [2 if as_default else 1]}).select(
        out=pl.col("x").replace_strict(
            [1], [3] if as_default else ["7"], return_dtype=pl.UInt8, **kwargs
        )
    )
    result = q.collect()["out"]
    assert result.dtype == pl.UInt8
    assert result.to_list() == [7]
    (r,) = shadow_report()["records"]
    assert r["parameters"] == {"target": "UInt8"}
    assert r["diagnostic_kind"] == "Unsupported"
    operand = 3 if as_default else 2
    assert r["diagnostic"].startswith(f"operand[{operand}]:")
    assert r["oracle"] is None


def test_nonliteral_target_stays_unsupported(shadow_report):
    q = pl.LazyFrame({"x": [1], "target": ["a"]}).select(
        out=pl.col("x").replace_strict([1], "b", return_dtype=pl.dtype_of("target"))
    )
    result = q.collect()["out"]
    assert result.dtype == pl.String
    assert result.to_list() == ["b"]
    (r,) = shadow_report()["records"]
    assert r["parameters"] == {"target": {"unavailable": "nonliteral dtype expression"}}
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
