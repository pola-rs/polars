import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _assert_eval(record, path, dtype):
    assert record["source_path"] == f"Expr.Eval.{path}"
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["source"] == "collect":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True


@pytest.mark.parametrize(
    ("operation", "options", "expected"),
    [
        ("skew", {"bias": True}, 0.0),
        ("skew", {"bias": False}, 0.0),
        ("kurtosis", {"fisher": True, "bias": True}, -2.0),
        ("kurtosis", {"fisher": False, "bias": True}, 1.0),
        ("kurtosis", {"fisher": True, "bias": False}, -6.0),
        ("kurtosis", {"fisher": False, "bias": False}, -3.0),
    ],
)
def test_list_agg_moment_is_scalar(shadow_report, operation, options, expected):
    frame = pl.LazyFrame(
        {"x": [[-1.0, -1.0, 1.0, 1.0], [], None, [None]]},
        schema={"x": pl.List(pl.Float64)},
    )
    body = getattr(pl.element(), operation)(**options)
    q = frame.select(pl.col("x").list.agg(body))
    assert q.collect_schema() == {"x": pl.Float64}
    out = q.collect()["x"].to_list()
    assert out[0] == pytest.approx(expected)
    assert out[1:] == [None, None, None]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        _assert_eval(record, "ListAgg", "Float64")
        payload, reduced = record["inputs"]
        assert payload == {"column": "x", "dtype": "List(Float64)"}
        assert reduced["operation"] == operation
        assert reduced["parameters"] == options
        assert reduced["inputs"] == [{"binding": "element", "dtype": "Float64"}]
        assert reduced["oracle"] == "Float64"


def test_moment_of_projected_struct_field_keeps_lexical_binding(shadow_report):
    inner = pl.Struct({"measurement": pl.Float32, "tag": pl.String})
    frame = pl.LazyFrame(
        {
            "x": [[{"measurement": v, "tag": "a"} for v in [-1, -1, 1, 1]]],
            "measurement": ["not a field binding"],
        },
        schema={"x": pl.List(inner), "measurement": pl.String},
    )
    field = pl.element().struct.field("measurement")
    xs = pl.col("x").list
    q = frame.select(moment=xs.agg(field.kurtosis(fisher=False)), rows=xs.agg(field))
    assert q.collect_schema() == {"moment": pl.Float64, "rows": pl.List(pl.Float32)}
    assert q.collect().rows() == [(1.0, [-1.0, -1.0, 1.0, 1.0])]
    for key in ("schema_records", "records"):
        moment, rows = shadow_report()[key]
        _assert_eval(moment, "ListAgg", "Float64")
        _assert_eval(rows, "ListAgg", "List(Float32)")
        projection = moment["inputs"][1]["inputs"][0]
        assert projection == rows["inputs"][1]
        assert projection["inputs"] == [
            {
                "binding": "element",
                "dtype": {"Struct": [["measurement", "Float32"], ["tag", "String"]]},
            }
        ]
        assert projection["oracle"] == "Float32"


def test_list_eval_and_array_agg_package_the_same_moment_differently(shadow_report):
    frame = pl.LazyFrame(
        {"xs": [[-1.0, 1.0], None], "arr": [[-1.0, 1.0], None]},
        schema={"xs": pl.List(pl.Float64), "arr": pl.Array(pl.Float64, 2)},
    )
    body = pl.element().skew()
    q = frame.select(
        listed=pl.col("xs").list.eval(body),
        scalar=pl.col("arr").arr.agg(body),
    )
    assert q.collect_schema() == {"listed": pl.List(pl.Float64), "scalar": pl.Float64}
    assert q.collect().rows() == [([0.0], 0.0), (None, None)]
    for key in ("schema_records", "records"):
        listed, scalar = shadow_report()[key]
        _assert_eval(listed, "List", "List(Float64)")
        _assert_eval(scalar, "ArrayAgg", "Float64")


def test_fixed_width_array_eval_cannot_use_scalar_moment(shadow_report):
    frame = pl.LazyFrame(
        {"arr": [[-1.0, 1.0]]}, schema={"arr": pl.Array(pl.Float64, 2)}
    )
    fixed = frame.select(pl.col("arr").arr.eval(pl.element().skew()))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="as_list"):
        fixed.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["source_path"] == "Expr.Eval.Array"
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] is None


def test_variable_number_of_modes_is_not_a_scalar_reduction(shadow_report):
    frame = pl.LazyFrame({"x": [[1, 1, 2, 2], [3, 3, 4]]})
    q = frame.select(pl.col("x").list.agg(pl.element().mode()))
    assert q.collect_schema() == {"x": pl.List(pl.Int64)}
    assert [sorted(values) for values in q.collect()["x"].to_list()] == [[1, 2], [3]]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        assert record["source_path"] == "Expr.Eval.ListAgg"
        assert record["inputs"][1] == {
            "unavailable": "scoped body shape is not independently known"
        }
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None
