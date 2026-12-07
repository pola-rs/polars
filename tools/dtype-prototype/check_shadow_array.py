from datetime import timedelta

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

IDX_NAME = "UInt32" if pl.get_index_type() == pl.UInt32 else "UInt64"


def assert_array_query(
    query, shadow_report, operation, dtype, descriptor, values, parameters=None
):
    assert query.collect_schema() == {"out": dtype}
    out = query.collect()["out"]
    assert out.dtype == dtype
    assert out.to_list() == values
    report = shadow_report()
    (schema,) = report["schema_records"]
    (execution,) = report["records"]
    for record in (schema, execution):
        assert record["operation"] == operation
        assert record["family"] == "array"
        assert record["parameters"] == (parameters or {})
        assert record["diagnostic_kind"] is None
        assert record["oracle"] == record["planned"] == descriptor
        assert record["plan_matches"] is True
    assert execution["actual"] == descriptor
    assert execution["actual_matches"] is True
    return execution


def test_nested_slice_and_get_compose(shadow_report):
    q = pl.LazyFrame(
        {"x": [[[1, 2], [3, 4], [5, 6]]]},
        schema={"x": pl.Array(pl.Int16, (3, 2))},
    ).select(out=pl.col("x").arr.slice(-2, 1, as_array=True).arr.get(0))
    inner = {"Array": ["Int16", 2]}
    execution = assert_array_query(
        q,
        shadow_report,
        "arr.get",
        pl.Array(pl.Int16, 2),
        inner,
        [[3, 4]],
        {"null_on_oob": False},
    )
    child, index = execution["inputs"]
    assert index == {"int": "0"}
    assert child["operation"] == "arr.slice"
    assert child["parameters"] == {"offset": -2, "length": 1}
    assert child["oracle"] == {"Array": [inner, 1]}


@pytest.mark.parametrize(
    ("offset", "length", "width", "value"),
    [
        (-5, 2, 1, [1]),
        (0, -2, 2, [1, 2]),
        (4, 2, 0, []),
    ],
)
def test_slice_width_from_fixed_bounds(shadow_report, offset, length, width, value):
    q = pl.LazyFrame({"x": [[1, 2, 3, 4]]}, schema={"x": pl.Array(pl.Int64, 4)}).select(
        out=pl.col("x").arr.slice(offset, length, as_array=True)
    )
    assert_array_query(
        q,
        shadow_report,
        "arr.slice",
        pl.Array(pl.Int64, width),
        {"Array": ["Int64", width]},
        [value],
        {"offset": offset, "length": length},
    )


@pytest.mark.parametrize(
    ("method", "dtype", "descriptor", "values", "parameters"),
    [
        ("len", pl.get_index_type(), IDX_NAME, [2, None], {}),
        ("min", pl.Int16, "Int16", [1, None], {}),
        ("max", pl.Int16, "Int16", [3, None], {}),
        ("sum", pl.Int64, "Int64", [4, None], {}),
        ("mean", pl.Float64, "Float64", [2.0, None], {}),
        ("median", pl.Float64, "Float64", [2.0, None], {}),
        ("std", pl.Float64, "Float64", [1.0, None], {"ddof": 0}),
        ("var", pl.Float64, "Float64", [1.0, None], {"ddof": 0}),
        ("arg_min", pl.get_index_type(), IDX_NAME, [1, None], {}),
        ("arg_max", pl.get_index_type(), IDX_NAME, [0, None], {}),
    ],
)
def test_reductions(shadow_report, method, dtype, descriptor, values, parameters):
    op = getattr(pl.col("x").arr, method)
    q = pl.LazyFrame({"x": [[3, 1], None]}, schema={"x": pl.Array(pl.Int16, 2)}).select(
        out=op(**parameters)
    )
    name = "length" if method == "len" else method
    assert_array_query(
        q, shadow_report, f"arr.{name}", dtype, descriptor, values, parameters
    )


@pytest.mark.parametrize("second", [False, None])
def test_boolean_sum_uses_index_dtype(shadow_report, second):
    q = pl.LazyFrame(
        {"x": [[True, second]]}, schema={"x": pl.Array(pl.Boolean, 2)}
    ).select(out=pl.col("x").arr.sum())
    assert_array_query(q, shadow_report, "arr.sum", pl.get_index_type(), IDX_NAME, [1])


def test_duration_mean_retains_unit(shadow_report):
    q = pl.LazyFrame(
        {"x": [[timedelta(milliseconds=1), timedelta(milliseconds=3)]]},
        schema={"x": pl.Array(pl.Duration("ms"), 2)},
    ).select(out=pl.col("x").arr.mean())
    assert_array_query(
        q,
        shadow_report,
        "arr.mean",
        pl.Duration("ms"),
        {"Duration": "ms"},
        [timedelta(milliseconds=2)],
    )


def test_to_list_preserves_nested_array_element(shadow_report):
    q = pl.LazyFrame(
        {"x": [[[1, 2], [3, 4]]]}, schema={"x": pl.Array(pl.Int16, (2, 2))}
    ).select(out=pl.col("x").arr.to_list())
    assert_array_query(
        q,
        shadow_report,
        "arr.to_list",
        pl.List(pl.Array(pl.Int16, 2)),
        {"List": {"Array": ["Int16", 2]}},
        [[[1, 2], [3, 4]]],
    )


def test_shift_preserves_width(shadow_report):
    q = pl.LazyFrame(
        {"x": [[1, 2], [3, 4]], "n": [1, -1]},
        schema={"x": pl.Array(pl.Int64, 2), "n": pl.Int16},
    ).select(out=pl.col("x").arr.shift("n"))
    assert_array_query(
        q,
        shadow_report,
        "arr.shift",
        pl.Array(pl.Int64, 2),
        {"Array": ["Int64", 2]},
        [[None, 1], [4, None]],
    )


def test_sort_preserves_width(shadow_report):
    q = pl.LazyFrame({"x": [[1, None, 2]]}, schema={"x": pl.Array(pl.Int64, 3)}).select(
        out=pl.col("x").arr.sort(descending=True, nulls_last=True)
    )
    assert_array_query(
        q,
        shadow_report,
        "arr.sort",
        pl.Array(pl.Int64, 3),
        {"Array": ["Int64", 3]},
        [[2, 1, None]],
        {
            "descending": True,
            "nulls_last": True,
            "maintain_order": False,
            "multithreaded": True,
            "limit": None,
        },
    )


def test_explode_removes_only_outer_dimension(shadow_report):
    q = pl.LazyFrame(
        {"x": [[[1, 2], [3, 4]], None]}, schema={"x": pl.Array(pl.Int64, (2, 2))}
    ).select(out=pl.col("x").arr.explode(keep_nulls=False))
    assert_array_query(
        q,
        shadow_report,
        "arr.explode",
        pl.Array(pl.Int64, 2),
        {"Array": ["Int64", 2]},
        [[1, 2], [3, 4]],
        {"empty_as_null": False, "keep_nulls": False},
    )


def test_join(shadow_report):
    q = pl.LazyFrame(
        {"x": [["a", None, "b"], ["c", "d", "e"]]},
        schema={"x": pl.Array(pl.String, 3)},
    ).select(out=pl.col("x").arr.join("-", ignore_nulls=False))
    assert_array_query(
        q,
        shadow_report,
        "arr.join",
        pl.String,
        "String",
        [None, "c-d-e"],
        {"ignore_nulls": False},
    )


def test_contains_guarded_integer_coercion(shadow_report):
    q = pl.LazyFrame(
        {"x": [[0, 255], [0, 255], [None, 0]], "needle": [255, 256, None]},
        schema={"x": pl.Array(pl.UInt8, 2), "needle": pl.Int64},
    ).select(out=pl.col("x").arr.contains(pl.col("needle"), nulls_equal=True))
    assert_array_query(
        q,
        shadow_report,
        "arr.contains",
        pl.Boolean,
        "Boolean",
        [True, False, True],
        {"nulls_equal": True},
    )


def test_count_matches_returns_index(shadow_report):
    q = pl.LazyFrame(
        {"x": [[1, 1, 2], [2, None, 3]]}, schema={"x": pl.Array(pl.Int64, 3)}
    ).select(out=pl.col("x").arr.count_matches(1))
    assert_array_query(
        q, shadow_report, "arr.count_matches", pl.get_index_type(), IDX_NAME, [2, 0]
    )


@pytest.mark.parametrize("names", [None, ["left", "right"]])
def test_to_struct_uses_array_width_and_preserves_nested_fields(shadow_report, names):
    q = pl.LazyFrame(
        {"x": [[[1, 2], [3, 4]]]}, schema={"x": pl.Array(pl.Int16, (2, 2))}
    ).select(out=pl.col("x").arr.to_struct(names))
    left, right = names if names is not None else ("field_0", "field_1")
    field = pl.Array(pl.Int16, 2)
    descriptor = {"Array": ["Int16", 2]}
    assert_array_query(
        q,
        shadow_report,
        "arr.to_struct",
        pl.Struct({left: field, right: field}),
        {"Struct": [[left, descriptor], [right, descriptor]]},
        [{left: [1, 2], right: [3, 4]}],
        {"fields": names},
    )


def test_concat_reuses_width_rule(shadow_report):
    q = pl.LazyFrame(
        {"x": [[1, 2]], "y": [3]}, schema={"x": pl.Array(pl.Int16, 2), "y": pl.Int16}
    ).select(out=pl.concat_arr("x", "y"))
    assert_array_query(
        q,
        shadow_report,
        "arr.concat",
        pl.Array(pl.Int16, 3),
        {"Array": ["Int16", 3]},
        [[1, 2, 3]],
    )


def test_dot_reuses_accumulator_dtype(shadow_report):
    q = pl.LazyFrame(
        {"x": [[10, 20]], "y": [[2, 3]]},
        schema={"x": pl.Array(pl.Int8, 2), "y": pl.Array(pl.Int16, 2)},
    ).select(out=pl.col("x").arr.dot("y"))
    assert_array_query(q, shadow_report, "arr.dot", pl.Int64, "Int64", [80])


@pytest.mark.parametrize(
    ("expr", "operation"),
    [
        (pl.col("x").arr.join("-"), "arr.join"),
        (pl.col("x").arr.contains(pl.col("needle")), "arr.contains"),
        (pl.col("x").arr.to_struct(["only_one"]), "arr.to_struct"),
        (pl.col("x").arr.to_struct(["duplicate", "duplicate"]), "arr.to_struct"),
    ],
)
def test_invalid_array_domains_and_field_names(shadow_report, expr, operation):
    q = pl.LazyFrame(
        {"x": [[1, 2]], "needle": [1.0]},
        schema={"x": pl.Array(pl.Int64, 2), "needle": pl.Float64},
    ).select(out=expr)
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (record,) = shadow_report()["records"]
    assert record["operation"] == operation
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is record["actual"] is None
    assert record["error"] is not None


def test_missing_extrema_kernel_is_not_invalid_metadata(shadow_report):
    q = pl.LazyFrame({"x": [["a", "b"]]}, schema={"x": pl.Array(pl.String, 2)}).select(
        out=pl.col("x").arr.min()
    )
    assert q.collect_schema() == {"out": pl.String}
    (record,) = shadow_report()["schema_records"]
    assert record["operation"] == "arr.min"
    assert record["planned"] == "String"
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None
