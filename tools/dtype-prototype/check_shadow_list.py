import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_float16_list_mean_type_is_independent_of_inner_nulls(shadow_report):
    q = pl.LazyFrame({"xs": [[1.0, None]]}, schema={"xs": pl.List(pl.Float16)}).select(
        pl.col("xs").list.mean()
    )
    assert q.collect_schema() == {"xs": pl.Float16}
    assert q.collect()["xs"].item() == 1.0
    (r,) = shadow_report()["records"]
    assert r["oracle"] == "Float16" and r["actual_matches"] and r["plan_matches"]


def test_list_index_and_containers(shadow_report):
    q = pl.LazyFrame(
        {
            "xs": [[2, 4], [6, 8]],
            "idx": [0, -1],
            "indices": [[1, 0], [1, 1]],
        },
        schema={"xs": pl.List(pl.Int16), "idx": pl.Int32, "indices": pl.List(pl.Int32)},
    ).select(
        get=pl.col("xs").list.get("idx", null_on_oob=True),
        array=pl.col("xs").list.to_array(2),
        struct=pl.col("xs").list.to_struct(fields=["a", "b"]),
        gather=pl.col("xs").list.gather("indices"),
        slice=pl.col("xs").list.slice(-1, 1),
    )
    expected = {
        "get": pl.Int16,
        "array": pl.Array(pl.Int16, 2),
        "struct": pl.Struct({"a": pl.Int16, "b": pl.Int16}),
        "gather": pl.List(pl.Int16),
        "slice": pl.List(pl.Int16),
    }
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result.to_dict(as_series=False) == {
        "get": [2, 8],
        "array": [[2, 4], [6, 8]],
        "struct": [{"a": 2, "b": 4}, {"a": 6, "b": 8}],
        "gather": [[4, 2], [8, 8]],
        "slice": [[4], [8]],
    }
    report = shadow_report()
    for source in ["schema_records", "records"]:
        get, array, struct, gather, sliced = report[source]
        assert [r["operation"] for r in report[source]] == [
            "list.get",
            "list.to_array",
            "list.to_struct",
            "list.gather",
            "list.slice",
        ]
        assert get["parameters"] == {"null_on_oob": True}
        assert array["parameters"] == {"width": 2}
        assert array["oracle"] == {"Array": ["Int16", 2]}
        assert struct["parameters"] == {"fields": ["a", "b"]}
        assert struct["oracle"] == {"Struct": [["a", "Int16"], ["b", "Int16"]]}
        assert gather["oracle"] == sliced["oracle"] == "List(Int16)"
        assert sliced["inputs"][1:] == [{"int": "-1"}, {"int": "1"}]
        assert all(r["plan_matches"] is True for r in report[source])
    assert all(r["actual_matches"] is True for r in report["records"])


def test_list_to_struct_rejects_duplicate_static_names(shadow_report):
    q = pl.LazyFrame({"a": [[1, 2]]}).select(pl.col("a").list.to_struct(["y", "y"]))
    with pytest.raises(pl.exceptions.DuplicateError):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is record["planned"] is None


def test_list_reductions_and_scalar_controls(shadow_report):
    q = pl.LazyFrame(
        {
            "xs": [[2, 4], [5, None]],
            "floats": [[1.0, 3.0], [2.0, 2.0]],
            "words": [["a", "b"], [None, "z"]],
        },
        schema={
            "xs": pl.List(pl.UInt8),
            "floats": pl.List(pl.Float32),
            "words": pl.List(pl.String),
        },
    ).select(
        n=pl.col("xs").list.len(),
        sum=pl.col("xs").list.sum(),
        var=pl.col("floats").list.var(ddof=0),
        joined=pl.col("words").list.join("-", ignore_nulls=True),
        diff=pl.col("xs").list.diff(),
        shift=pl.col("words").list.shift(1),
    )
    result = q.collect()
    assert result.schema == {
        "n": pl.get_index_type(),
        "sum": pl.Int64,
        "var": pl.Float32,
        "joined": pl.String,
        "diff": pl.List(pl.Int16),
        "shift": pl.List(pl.String),
    }
    assert result.to_dict(as_series=False) == {
        "n": [2, 2],
        "sum": [6, 5],
        "var": [1.0, 0.0],
        "joined": ["a-b", "z"],
        "diff": [[None, 2], [None, None]],
        "shift": [[None, "a"], [None, None]],
    }
    records = shadow_report()["records"]
    assert [r["operation"] for r in records] == [
        "list.length",
        "list.sum",
        "list.var",
        "list.join",
        "list.diff",
        "list.shift",
    ]
    assert records[2]["parameters"] == {"ddof": 0}
    assert records[3]["parameters"] == {"ignore_nulls": True}
    assert records[4]["parameters"] == {"n": 1, "null_behavior": "Ignore"}
    assert all(
        r["plan_matches"] is True and r["actual_matches"] is True for r in records
    )


def test_legacy_list_signatures(shadow_report):
    q = pl.LazyFrame(
        {"x": [2, 5], "y": [3, 6], "xs": [[2], [6]]},
        schema={"x": pl.UInt8, "y": pl.UInt8, "xs": pl.List(pl.UInt8)},
    ).select(
        concatenated=pl.concat_list("x", "y"),
        found=pl.col("xs").list.contains(pl.col("x"), nulls_equal=False),
    )
    result = q.collect()
    assert result.schema == {"concatenated": pl.List(pl.UInt8), "found": pl.Boolean}
    assert result.to_dict(as_series=False) == {
        "concatenated": [[2, 3], [5, 6]],
        "found": [True, False],
    }
    concat, contains = shadow_report()["records"]
    assert concat["operation"] == "concat_list"
    assert contains["operation"] == "list.contains"
    assert contains["parameters"] == {"nulls_equal": False}
    assert all(r["actual_matches"] is True for r in (concat, contains))


def test_list_membership_gap_is_not_rejected(shadow_report):
    q = pl.LazyFrame({"words": [["a", "b"]]}).select(
        found=pl.col("words").list.contains("a")
    )
    assert q.collect()["found"].to_list() == [True]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "list.contains"
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None
    assert r["planned"] == r["actual"] == "Boolean"


def test_list_array_width_is_not_a_value_guarantee(shadow_report):
    q = pl.LazyFrame({"xs": [[1, 2]]}, schema={"xs": pl.List(pl.Int32)}).select(
        out=pl.col("xs").list.to_array(3)
    )
    assert q.collect_schema() == {"out": pl.Array(pl.Int32, 3)}
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "list.to_array"
    assert r["oracle"] == {"Array": ["Int32", 3]}
    assert r["diagnostic_kind"] is None
    assert r["actual"] is None and r["error"] is not None
