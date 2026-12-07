import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _eval_records(report, key):
    return [r for r in report[key] if r["source_path"] == "Expr.Eval.List"]


def _assert_unexpanded(report, key):
    (r,) = _eval_records(report, key)
    assert r.get("expansion_index") is None
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None


def test_sole_wildcard_list_eval_binds_existing_fields_in_order(shadow_report):
    rows = {
        "z": [[{"id": 7, "samples": [2, None]}], None, []],
        "a": [[1, None], [], [4]],
    }
    struct = pl.Struct({"id": pl.UInt16, "samples": pl.List(pl.Int8)})
    schema = {"z": pl.List(struct), "a": pl.List(pl.Int16)}
    q = pl.LazyFrame(rows, schema=schema).select(pl.all().list.eval(pl.element()))
    assert q.collect_schema() == schema
    out = q.collect()
    assert out.columns == ["z", "a"]
    assert out.schema == schema
    assert out.to_dict(as_series=False) == rows

    report = shadow_report()
    nested = {"Struct": [["id", "UInt16"], ["samples", "List(Int8)"]]}
    expected = [("z", {"List": nested}, nested), ("a", "List(Int16)", "Int16")]
    for key in ("schema_records", "records"):
        records = _eval_records(report, key)
        assert len(records) == len(expected)
        for i, (r, (column, dtype, element)) in enumerate(
            zip(records, expected, strict=True)
        ):
            assert r["operation"] == "list.eval"
            assert r["output"] == column and r["aliases"] == []
            assert (r["root_index"], r["root_count"], r["expansion_index"]) == (0, 1, i)
            assert r["inputs"] == [
                {"column": column, "dtype": dtype},
                {"binding": "element", "dtype": element},
            ]
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == r["planned"] == dtype
            assert r["plan_matches"] is True
            if key == "records":
                assert r["actual"] == dtype
                assert r["actual_matches"] is True


def test_wildcard_list_eval_declines_an_opaque_sibling(shadow_report):
    frame = pl.LazyFrame({"x": [[1, 2]]})

    def must_not_run(_):
        pytest.fail("schema observation must not execute a callback")

    q = frame.select(
        pl.all().list.eval(pl.element()),
        other=pl.col("x").map_batches(must_not_run, return_dtype=pl.Int16),
    )
    assert q.collect_schema() == {"x": pl.List(pl.Int64), "other": pl.Int16}
    _assert_unexpanded(shadow_report(), "schema_records")


def test_wildcard_list_eval_declines_an_unknown_sibling(shadow_report):
    frame = pl.LazyFrame({"x": [[1, 2]]})
    q = frame.select(pl.all().list.eval(pl.element()), pl.col("missing"))
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="missing"):
        q.collect_schema()
    _assert_unexpanded(shadow_report(), "schema_records")


def test_wildcard_list_eval_does_not_bind_part_of_a_mixed_projection(shadow_report):
    q = pl.LazyFrame({"x": [[1, 2]], "not_list": [3]}).select(
        pl.all().list.eval(pl.element())
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"list\.eval"):
        q.collect_schema()
    _assert_unexpanded(shadow_report(), "schema_records")


def test_wildcard_list_eval_refuses_a_list_with_unsupported_metadata(shadow_report):
    extension = pl.Extension("dtype-shadow.d36", pl.Int8)
    q = pl.LazyFrame(
        {"x": [[1, 2]], "opaque": [None]},
        schema={"x": pl.List(pl.Int64), "opaque": pl.List(extension)},
    ).select(pl.all().list.eval(pl.element()))
    assert q.collect_schema().names() == ["x", "opaque"]
    _assert_unexpanded(shadow_report(), "schema_records")


@pytest.mark.parametrize(
    "names",
    [[f"x{i}" for i in range(33)], ["x", "z" * (16 * 1024 + 1)]],
    ids=["output_limit", "metadata_limit"],
)
def test_wildcard_list_eval_keeps_the_shared_budget(shadow_report, names):
    frame = pl.LazyFrame({name: [[i]] for i, name in enumerate(names)})
    q = frame.select(pl.all().list.eval(pl.element()))
    assert q.collect_schema().names() == names
    _assert_unexpanded(shadow_report(), "schema_records")


@pytest.mark.parametrize(
    "expr",
    [
        pl.all().list.eval(pl.element().first()),
        pl.col(["x", "y"]).list.eval(pl.element()),
    ],
)
def test_wildcard_list_eval_does_not_expand_other_bodies_or_selectors(
    shadow_report, expr
):
    q = pl.LazyFrame({"x": [[2, 4]], "y": [[6]]}).select(expr)
    assert q.collect_schema() == {"x": pl.List(pl.Int64), "y": pl.List(pl.Int64)}
    _assert_unexpanded(shadow_report(), "schema_records")


def test_ordinary_wildcard_sum_observation_is_unchanged(shadow_report):
    frame = pl.LazyFrame(
        {"z": [4, 2], "a": [1, 7]}, schema={"z": pl.Int8, "a": pl.Int16}
    )
    q = frame.select(pl.all().sum())
    assert q.collect_schema() == {"z": pl.Int64, "a": pl.Int64}
    assert q.collect().row(0) == (6, 8)
    for key in ("schema_records", "records"):
        records = shadow_report()[key]
        assert [r["output"] for r in records] == ["z", "a"]
        for i, r in enumerate(records):
            assert r["source_path"] == "Expr.Agg.Sum"
            assert (r["root_index"], r["root_count"], r["expansion_index"]) == (0, 1, i)
            assert r["oracle"] == r["planned"] == "Int64"
            if key == "records":
                assert r["actual"] == "Int64"
                assert r["actual_matches"] is True
