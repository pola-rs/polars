import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_cast(record, target, *, options="strict", phase):
    assert record["source_path"] == "Expr.Cast"
    assert record["operation"] == "cast"
    assert record["parameters"] == {"target": target, "options": options}
    assert record["phase"] == phase
    assert record["diagnostic_kind"] is None
    assert record["planned"] == record["oracle"] == target
    assert record["plan_matches"] is True
    if phase == "returned":
        assert record["actual"] == target
        assert record["actual_matches"] is True
        assert record["plan_actual_matches"] is True
    else:
        assert record["actual"] is None
        assert record["actual_matches"] is None


def test_cast_preserves_ordered_enum_and_named_categorical_identity(shadow_report):
    ordered = pl.Enum(["z", "a"])
    reordered = pl.Enum(["a", "z"])
    named = pl.Categorical(pl.Categories("labels", "shadow-d10", pl.UInt8))
    other = pl.Categorical(pl.Categories("labels", "shadow-d10-other", pl.UInt8))
    assert ordered != reordered
    assert named != other

    q = pl.LazyFrame({"s": ["a", "z", None]}).select(
        ordered=pl.col("s").cast(ordered),
        reordered=pl.col("s").cast(reordered),
        named=pl.col("s").cast(named),
        other=pl.col("s").cast(other),
    )
    expected = {
        "ordered": ordered,
        "reordered": reordered,
        "named": named,
        "other": other,
    }
    assert q.collect_schema() == expected
    out = q.collect()
    assert out.schema == expected
    assert out.rows() == [("a", "a", "a", "a"), ("z", "z", "z", "z"), (None,) * 4]
    assert out["ordered"].cat.physical().to_list() == [1, 0, None]
    assert out["reordered"].cat.physical().to_list() == [0, 1, None]

    decoded = out.lazy().select(pl.col(name).cast(pl.String) for name in expected)
    assert decoded.collect_schema() == dict.fromkeys(expected, pl.String)
    assert decoded.collect().rows() == out.rows()

    targets = [
        {"Enum": ["z", "a"]},
        {"Enum": ["a", "z"]},
        {"Categorical": ["labels", "shadow-d10", "u8"]},
        {"Categorical": ["labels", "shadow-d10-other", "u8"]},
    ]
    report = shadow_report()
    for key, phase in (("schema_records", "planned"), ("records", "returned")):
        records = [r for r in report[key] if r["operation"] == "cast"]
        assert len(records) == 8
        for i, name in enumerate(expected):
            encoded, decoded = records[i], records[i + 4]
            assert encoded["output"] == decoded["output"] == name
            _assert_cast(encoded, targets[i], phase=phase)
            _assert_cast(decoded, "String", phase=phase)
            assert decoded["inputs"] == [{"column": name, "dtype": targets[i]}]


def test_unknown_enum_label_is_a_value_error_only_in_strict_mode(shadow_report):
    frame = pl.LazyFrame({"s": ["z", "unknown", None]})
    dtype = pl.Enum(["z", "a"])
    strict = frame.select(pl.col("s").cast(dtype))
    rest = frame.select(
        permissive=pl.col("s").cast(dtype, strict=False),
        wrapped=pl.col("s").cast(dtype, wrap_numerical=True),
    )
    assert strict.collect_schema() == {"s": dtype}
    assert rest.collect_schema() == {"permissive": dtype, "wrapped": dtype}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="unknown"):
        strict.collect()
    assert rest.collect().rows() == [("z", "z"), (None, None), (None, None)]
    report = shadow_report()
    for key in ("schema_records", "records"):
        strict_record, permissive, wrapped = report[key]
        target = {"Enum": ["z", "a"]}
        _assert_cast(strict_record, target, phase="planned")
        phase = "returned" if key == "records" else "planned"
        _assert_cast(permissive, target, options="non_strict", phase=phase)
        _assert_cast(wrapped, target, options="overflowing", phase=phase)
    assert report["records"][0]["error"] == "InvalidOperation"


def test_nested_label_cast_reuses_leaf_rules(shadow_report):
    dtype = pl.Enum(["z", "a"])
    named = pl.Categorical(pl.Categories("nested", "shadow-d10", pl.UInt16))
    src = pl.List(pl.Struct({"ordered": pl.String, "named": pl.String}))
    target = pl.List(pl.Struct({"ordered": dtype, "named": named}))
    q = pl.LazyFrame(
        {
            "s": [
                [{"ordered": "a", "named": "new"}, {"ordered": None, "named": None}],
                None,
                [],
            ]
        },
        schema={"s": src},
    ).select(pl.col("s").cast(target))
    assert q.collect_schema() == {"s": target}
    out = q.collect()
    assert out.schema == {"s": target}
    decoded = out.lazy().select(pl.col("s").cast(src))
    assert decoded.collect_schema() == {"s": src}
    assert decoded.collect()["s"].to_list() == [
        [{"ordered": "a", "named": "new"}, {"ordered": None, "named": None}],
        None,
        [],
    ]
    report = shadow_report()
    for key, phase in (("schema_records", "planned"), ("records", "returned")):
        encoded, decoded = report[key]
        fields = [
            ["ordered", {"Enum": ["z", "a"]}],
            ["named", {"Categorical": ["nested", "shadow-d10", "u16"]}],
        ]
        _assert_cast(encoded, {"List": {"Struct": fields}}, phase=phase)
        _assert_cast(
            decoded,
            {"List": {"Struct": [["ordered", "String"], ["named", "String"]]}},
            phase=phase,
        )


@pytest.mark.parametrize("values", [[], [None, None]], ids=["empty", "all-null"])
def test_empty_enum_domain_is_valid_for_typed_string_cast(shadow_report, values):
    target = pl.Enum([])
    q = pl.LazyFrame({"s": values}, schema={"s": pl.String}).select(
        pl.col("s").cast(target)
    )
    assert q.collect_schema() == {"s": target}
    out = q.collect()
    assert out.schema == {"s": target}
    assert out["s"].to_list() == values
    for key, phase in (("schema_records", "planned"), ("records", "returned")):
        (record,) = shadow_report()[key]
        _assert_cast(record, {"Enum": []}, phase=phase)


@pytest.mark.parametrize(
    "values", [[True], [None], []], ids=["value", "all-null", "empty"]
)
@pytest.mark.shadow_finding_probe
def test_boolean_is_not_a_label_source(shadow_report, request, values):
    if not request.config.getoption("--dtype-shadow-report-only", default=False):
        pytest.skip("report-only fixture for dtype rejection after planning")
    target = pl.Enum(["true", "false"])
    q = pl.LazyFrame({"s": values}, schema={"s": pl.Boolean}).select(
        pl.col("s").cast(target)
    )
    assert q.collect_schema() == {"s": target}
    returned = values != [True]
    if returned:
        out = q.collect()
        assert out.schema == {"s": target}
        assert out["s"].to_list() == values
    else:
        with pytest.raises(
            pl.exceptions.InvalidOperationError,
            match="cannot cast Boolean to Categorical",
        ):
            q.collect()
    report = shadow_report()
    described = {"Enum": ["true", "false"]}
    for key in ("schema_records", "records"):
        (record,) = report[key]
        assert record["scope"] == "select"
        assert record["source_path"] == "Expr.Cast"
        assert record["parameters"] == {"target": described, "options": "strict"}
        assert record["inputs"] == [{"column": "s", "dtype": "Boolean"}]
        assert record["diagnostic_kind"] == "Invalid"
        assert record["diagnostic"] == "target: Boolean is not a label source"
        assert record["oracle"] is None
        assert record["planned"] == described
        assert record["plan_matches"] is None
        assert record["actual_matches"] is None
        did_return = key == "records" and returned
        assert record["phase"] == ("returned" if did_return else "planned")
        assert record["actual"] == (described if did_return else None)
        assert record["error"] == (
            "InvalidOperation" if key == "records" and not returned else None
        )


def test_changed_enum_order_does_not_inherit_the_label_cast_rule(shadow_report):
    src = pl.Enum(["z", "a"])
    dst = pl.Enum(["a", "z"])
    q = pl.LazyFrame({"s": ["z", "a", None]}, schema={"s": src}).select(
        pl.col("s").cast(dst)
    )
    assert q.collect_schema() == {"s": dst}
    out = q.collect()
    assert out.schema == {"s": dst}
    assert out["s"].to_list() == ["z", "a", None]
    (record,) = shadow_report()["records"]
    assert record["source_path"] == "Expr.Cast"
    assert record["inputs"] == [{"column": "s", "dtype": {"Enum": ["z", "a"]}}]
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None
    assert record["planned"] == record["actual"] == {"Enum": ["a", "z"]}
