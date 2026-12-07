from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_typed(record, dtype):
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["phase"] == "returned":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True


def test_integer_cast_options_do_not_change_target_dtype(shadow_report):
    frame = pl.LazyFrame({"x": [127, 128, 300]}, schema={"x": pl.Int16})
    strict = frame.select(pl.col("x").cast(pl.Int8))
    rest = frame.select(
        non_strict=pl.col("x").cast(pl.Int8, strict=False),
        wrapped=pl.col("x").cast(pl.Int8, wrap_numerical=True),
    )
    assert strict.collect_schema() == {"x": pl.Int8}
    assert rest.collect_schema() == {"non_strict": pl.Int8, "wrapped": pl.Int8}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion"):
        strict.collect()
    assert rest.collect().rows() == [(127, 127), (None, -128), (None, 44)]
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert [r["output"] for r in records] == ["x", "non_strict", "wrapped"]
        for r, mode in zip(
            records, ("strict", "non_strict", "overflowing"), strict=True
        ):
            assert r["operation"] == "cast"
            assert r["parameters"] == {"target": "Int8", "options": mode}
            assert_typed(r, "Int8")
    failed = shadow_report()["records"][0]
    assert failed["phase"] == "planned" and failed["actual"] is None


def test_string_parsing_error_is_not_a_dtype_rejection(shadow_report):
    frame = pl.LazyFrame({"s": ["-3", "no", None]})
    strict = frame.select(pl.col("s").cast(pl.Int64))
    permissive = frame.select(pl.col("s").cast(pl.Int64, strict=False))
    assert strict.collect_schema() == permissive.collect_schema() == {"s": pl.Int64}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion"):
        strict.collect()
    assert permissive.collect()["s"].to_list() == [-3, None, None]
    failed, returned = shadow_report()["records"]
    assert_typed(failed, "Int64")
    assert_typed(returned, "Int64")
    assert failed["phase"] == "planned" and failed["actual"] is None


def test_cast_is_attributed_as_root_and_child(shadow_report):
    frame = pl.LazyFrame(
        {"small": [3], "n": [9]}, schema={"small": pl.Int8, "n": pl.Int64}
    )
    cast = pl.col("small").cast(pl.Int64)
    q = frame.select(cast, total=cast.alias("inner") + pl.col("n"))
    assert q.collect_schema() == {"small": pl.Int64, "total": pl.Int64}
    assert q.collect().rows() == [(3, 12)]
    for key in ("schema_records", "records"):
        root, parent = shadow_report()[key]
        assert root["operation"] == "cast" and root["output"] == "small"
        assert root["inputs"] == [{"column": "small", "dtype": "Int8"}]
        assert_typed(root, "Int64")
        child = parent["inputs"][0]
        assert child["operation"] == "cast" and child["aliases"] == ["inner"]
        assert child["inputs"] == root["inputs"]
        assert child["oracle"] == "Int64"
        assert parent["operation"] == "add" and parent["output"] == "total"
        assert_typed(parent, "Int64")


def test_positive_recursive_struct_and_array_casts(shadow_report):
    frame = pl.LazyFrame(
        {"rows": [[{"a": 1, "b": 2}]], "array": [[3, -4]]},
        schema={
            "rows": pl.List(pl.Struct({"a": pl.Int8, "b": pl.Int32})),
            "array": pl.Array(pl.Int8, 2),
        },
    )
    strict_dtype = pl.List(pl.Struct({"a": pl.Int16, "b": pl.Int64}))
    loose_dtype = pl.List(
        pl.Struct({"b": pl.Int32, "missing": pl.Int64, "a": pl.Int16})
    )
    q = frame.select(
        strict=pl.col("rows").cast(strict_dtype),
        by_name=pl.col("rows").cast(loose_dtype, strict=False),
        array=pl.col("array").cast(pl.Array(pl.Int16, 2)),
    )
    assert q.collect_schema() == {
        "strict": strict_dtype,
        "by_name": loose_dtype,
        "array": pl.Array(pl.Int16, 2),
    }
    assert q.collect().rows() == [
        ([{"a": 1, "b": 2}], [{"b": 2, "missing": None, "a": 1}], [3, -4])
    ]
    for key in ("schema_records", "records"):
        strict, by_name, array = shadow_report()[key]
        assert_typed(strict, {"List": {"Struct": [["a", "Int16"], ["b", "Int64"]]}})
        assert_typed(
            by_name,
            {
                "List": {
                    "Struct": [["b", "Int32"], ["missing", "Int64"], ["a", "Int16"]]
                }
            },
        )
        assert_typed(array, {"Array": ["Int16", 2]})


def test_null_cast_and_same_zone_rescaling(shadow_report):
    zone = "Europe/Paris"
    value = datetime(2024, 6, 1, 13, 30, 0, 1000, tzinfo=ZoneInfo(zone))
    frame = pl.LazyFrame(
        {"z": [value], "nothing": [None]},
        schema={"z": pl.Datetime("ms", zone), "nothing": pl.Null},
    )
    q = frame.select(
        pl.col("z").cast(pl.Datetime("us", zone)),
        pl.col("nothing").cast(pl.List(pl.Int16)),
    )
    assert q.collect_schema() == {
        "z": pl.Datetime("us", zone),
        "nothing": pl.List(pl.Int16),
    }
    assert q.collect().rows() == [(value, None)]
    for key in ("schema_records", "records"):
        report = shadow_report()
        query = report["schemas" if key == "schema_records" else "collects"]
        rescaled, nulls = (r for r in report[key] if r["query"] == query)
        assert_typed(rescaled, {"Datetime": ["us", zone]})
        assert_typed(nulls, "List(Int16)")


def test_cast_target_and_literal_gaps_do_not_borrow_planner_answers(shadow_report):
    frame = pl.LazyFrame(
        {"n": [9], "width": [0], "items": [[1, 2]]},
        schema={"n": pl.Int8, "width": pl.Int16, "items": pl.List(pl.Int64)},
    )
    q = frame.select(
        from_schema=pl.col("n").cast(pl.dtype_of("width")),
        literal=pl.lit(7).cast(pl.Int16),
        needs_length=pl.col("items").cast(pl.Array(pl.Int64, 2)),
    )
    assert q.collect_schema() == {
        "from_schema": pl.Int16,
        "literal": pl.Int16,
        "needs_length": pl.Array(pl.Int64, 2),
    }
    assert q.collect().rows() == [(9, 7, [1, 2])]
    for key in ("schema_records", "records"):
        inferred, literal, shape = shadow_report()[key]
        assert inferred["parameters"]["target"] == {"OfExpr": {"column": "width"}}
        assert_typed(inferred, "Int16")
        assert literal["inputs"] == [{"int": "7"}]
        for record in (literal, shape):
            assert record["diagnostic_kind"] == "Unsupported"
            assert record["oracle"] is None


@pytest.mark.parametrize("names", [("b", "a"), ("a", "missing")])
@pytest.mark.shadow_finding_probe
def test_strict_nested_cast_field_mismatches(shadow_report, request, names):
    if not request.config.getoption("--dtype-shadow-report-only", default=False):
        pytest.skip("report-only fixture for #28587")
    frame = pl.LazyFrame(
        {"rows": [[{"a": 1, "b": 2}]]},
        schema={"rows": pl.List(pl.Struct({"a": pl.Int8, "b": pl.Int8}))},
    )
    dtype = pl.List(pl.Struct(dict.fromkeys(names, pl.Int16)))
    q = frame.select(pl.col("rows").cast(dtype))
    assert q.collect_schema() == {"rows": dtype}
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="field name mismatch"
    ):
        q.collect()
    report = shadow_report()
    for key in ("schema_records", "records"):
        (record,) = report[key]
        assert record["diagnostic_kind"] == "Invalid"
        assert record["oracle"] is None
        assert record["planned"] == {"List": {"Struct": [[n, "Int16"] for n in names]}}
        assert record["actual"] is None
