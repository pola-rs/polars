import polars as pl
import polars.selectors as cs
import pytest
from check_shadow_eval import assert_typed
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("column_name", ["lhs", ""])
def test_first_selector_binary_operand(shadow_report, index, column_name):
    frame = pl.LazyFrame(
        {column_name: [12, 3], "other": [9, 9]},
        schema={column_name: pl.Int8, "other": pl.Int8},
    )
    series = pl.Series("peer", [8], dtype=pl.Int8)
    name, expected = (column_name, [1, 0]) if index == 0 else ("peer", [0, 2])

    for operand in (pl.first(), pl.col(column_name)):
        expr = operand // series if index == 0 else pl.lit(series) // operand
        query = frame.select(expr)
        assert query.collect_schema() == {name: pl.Int8}
        assert query.collect()[name].to_list() == expected

    report = shadow_report()
    for lane in ("schema_records", "records"):
        selected, explicit = report[lane]
        for record in (selected, explicit):
            assert record["source_path"] == "Expr.BinaryExpr.FloorDivide"
            assert record["output"] == name and record["root_index"] == 0
            assert "expansion_index" not in record
            assert_typed(record, "Int8")
            assert record["inputs"][1 - index] == {"series": "Int8"}
        column = {"column": column_name, "dtype": "Int8"}
        assert explicit["inputs"][index] == column
        assert selected["inputs"][index] == {
            **column,
            "selector": {"kind": "ByIndex", "indices": [0], "strict": True},
        }


@pytest.mark.parametrize("series_peer", [False, True])
def test_first_selector_shares_metadata_budget_with_peer(shadow_report, series_peer):
    lhs, rhs = "l" * 9216, "r" * 9216
    frame = pl.LazyFrame({lhs: [4], rhs: [2]})
    peer = pl.Series(rhs, [2]) if series_peer else pl.col(rhs)
    assert frame.select(pl.first() // peer).collect_schema() == {lhs: pl.Int64}

    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Unsupported"
    assert record["oracle"] is None
    assert record["output"] is None


def test_first_selector_refuses_missing_binding(shadow_report):
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        pl.LazyFrame().select(pl.first() // 2).collect_schema()

    query = pl.LazyFrame({"lhs": [4]}).select(pl.first() // pl.col("missing"))
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        query.collect_schema()

    report = shadow_report()
    assert report["collects"] == 0
    assert len(report["schema_records"]) == 2
    for record in report["schema_records"]:
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None


def test_first_selector_refuses_other_scopes_and_shapes(shadow_report):
    frame = pl.LazyFrame({"lhs": [4], "other": [2]})

    def unexpected_execution(_):
        pytest.fail("the schema-only check must not execute a UDF")

    opaque = pl.col("other").map_batches(unexpected_execution, return_dtype=pl.Int64)
    first = pl.first()
    queries = [
        frame.with_columns(out=first // 2),
        frame.group_by("lhs").agg(out=first // 2),
        frame.select(first // 2, pl.col("other")),
        frame.select(cs.all().as_expr() // first),
        frame.select(first // first),
        frame.select(first // opaque),
        frame.select(cs.by_index(0, require_all=False).as_expr() // 2),
        frame.select(cs.by_index(-1).as_expr() // 2),
        frame.select(cs.by_index(0, 1).as_expr() // 2),
        pl.LazyFrame({"xs": [[4]]}).select(pl.col("xs").list.eval(first // 2)),
        pl.LazyFrame({"__PL_STRUCTFIELDS": [{"a": 2}], "lhs": [4]}).select(first // 2),
    ]
    for query in queries:
        query.collect_schema()

    report = shadow_report()
    assert report["collects"] == 0
    assert report["schemas"] == len(queries)
    assert report["schema_records"]
    for record in report["schema_records"]:
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None
