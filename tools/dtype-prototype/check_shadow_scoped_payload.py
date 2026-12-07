import polars as pl
import polars.selectors as cs
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def _eval_records(report, key):
    return [r for r in report[key] if r["source_path"] == "Expr.Eval.ListAgg"]


def test_prefixed_list_agg_binds_each_materialized_group_payload(shadow_report):
    frame = pl.DataFrame(
        {"key": [1, 1, 2], "z": [4, 9, 2], "nested": [[5], [6, 7], []]},
        schema={"key": pl.UInt8, "z": pl.Int8, "nested": pl.List(pl.Int16)},
    )
    grouped = frame.group_by("key", maintain_order=True).agg(pl.all())
    payloads = ~cs.by_name("key")
    q = grouped.lazy().select(
        "key",
        payloads.list.agg(pl.element().first()).name.prefix("first_"),
        payloads.list.agg(pl.element()).name.prefix("rows_"),
    )
    assert q.collect_schema() == {
        "key": pl.UInt8,
        "first_z": pl.Int8,
        "first_nested": pl.List(pl.Int16),
        "rows_z": pl.List(pl.Int8),
        "rows_nested": pl.List(pl.List(pl.Int16)),
    }
    out = q.collect()
    assert out.columns == ["key", "first_z", "first_nested", "rows_z", "rows_nested"]
    assert out.rows() == [
        (1, 4, [5], [4, 9], [[5], [6, 7]]),
        (2, 2, [], [2], [[]]),
    ]

    report = shadow_report()
    expected = [
        (1, 0, "z", "first_z", "List(Int8)", "Int8", "Int8"),
        (
            1,
            1,
            "nested",
            "first_nested",
            {"List": "List(Int16)"},
            "List(Int16)",
            "List(Int16)",
        ),
        (2, 0, "z", "rows_z", "List(Int8)", "Int8", "List(Int8)"),
        (
            2,
            1,
            "nested",
            "rows_nested",
            {"List": "List(Int16)"},
            "List(Int16)",
            {"List": "List(Int16)"},
        ),
    ]
    for key in ("schema_records", "records"):
        records = _eval_records(report, key)
        assert len(records) == len(expected)
        for r, (root, expansion, column, output, payload, element, dtype) in zip(
            records, expected, strict=True
        ):
            assert r["root_index"] == root
            assert r["root_count"] == 3
            assert r["expansion_index"] == expansion
            assert r["output"] == output
            assert r["name_wrappers"] == ["RenameAlias"]
            assert r["inputs"][0] == {"column": column, "dtype": payload}
            binding = {"binding": "element", "dtype": element}
            body = r["inputs"][1]
            if root == 1:
                assert body["operation"] == "agg.first"
                assert body["inputs"] == [binding]
                assert body["oracle"] == element
            else:
                assert body == binding
            assert r["diagnostic_kind"] is None
            assert r["oracle"] == r["planned"] == dtype
            assert r["plan_matches"] is True
            if key == "records":
                assert r["actual"] == dtype
                assert r["actual_matches"] is True


@pytest.mark.parametrize(
    "kind", ["dynamic_selector", "variable_body", "unbudgeted_capture"]
)
def test_scoped_payload_does_not_expand_unproved_selectors_or_bodies(
    shadow_report, kind
):
    frame = pl.LazyFrame({"key": [1], "x": [[1, 1, 3]], "y": [[2, 2, 4]]})
    if kind == "dynamic_selector":
        payloads = ~cs.starts_with("key")
        body = pl.element().first()
        dtype, values = pl.Int64, (1, 2)
    elif kind == "unbudgeted_capture":
        payloads = ~cs.by_name("key")
        body = pl.col("key")
        dtype, values = pl.Int64, (1, 1)
    else:
        payloads = ~cs.by_name("key")
        body = pl.element().slice(0, 1)
        dtype, values = pl.List(pl.Int64), ([1], [2])
    q = frame.select(payloads.list.agg(body).name.prefix("p_"))
    assert q.collect_schema() == {"p_x": dtype, "p_y": dtype}
    assert q.collect().row(0) == values
    for key in ("schema_records", "records"):
        (r,) = _eval_records(shadow_report(), key)
        assert r.get("expansion_index") is None
        assert r["diagnostic_kind"] == "Unsupported"
        assert r["oracle"] is None


def test_scoped_payload_checks_strict_exclusion_before_binding(shadow_report):
    frame = pl.LazyFrame({"x": [[1]], "y": [[2]]})
    q = frame.select(
        (~cs.by_name("absent")).list.agg(pl.element().first()).name.prefix("p_")
    )
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="absent"):
        q.collect_schema()
    (r,) = _eval_records(shadow_report(), "schema_records")
    assert r.get("expansion_index") is None
    assert r["oracle"] is None


def test_scoped_payload_refuses_colliding_names_across_roots(shadow_report):
    frame = pl.LazyFrame({"key": [1], "x": [[2]], "y": [[3]]})
    payloads = (~cs.by_name("key")).list.agg(pl.element().first()).name.prefix("p_")
    q = frame.select(pl.col("key").alias("p_x"), payloads)
    with pytest.raises(pl.exceptions.DuplicateError, match="p_x"):
        q.collect_schema()
    (r,) = _eval_records(shadow_report(), "schema_records")
    assert r.get("expansion_index") is None
    assert r["oracle"] is None


@pytest.mark.parametrize("sibling", [cs.by_name("key"), pl.col("key").cast(pl.UInt8)])
def test_scoped_payload_refuses_projections_with_unproved_siblings(
    shadow_report, sibling
):
    frame = pl.LazyFrame({"key": [1], "x": [[2]], "y": [[3]]})
    q = frame.select(
        sibling,
        (~cs.by_name("key")).list.agg(pl.element().first()).name.prefix("p_"),
    )
    assert q.collect_schema().names() == ["key", "p_x", "p_y"]
    assert q.collect().row(0) == (1, 2, 3)
    for key in ("schema_records", "records"):
        (r,) = _eval_records(shadow_report(), key)
        assert r.get("expansion_index") is None
        assert r["oracle"] is None


def test_scoped_payload_budget_applies_to_the_whole_projection(shadow_report):
    columns = {f"x{i}": [[i]] for i in range(18)}
    frame = pl.LazyFrame({"key": [1], **columns})
    payloads = (~cs.by_name("key")).list.agg(pl.element().first())
    q = frame.select(payloads.name.prefix("a_"), payloads.name.prefix("b_"))
    assert q.collect_schema().names() == [
        f"{prefix}{column}" for prefix in ("a_", "b_") for column in columns
    ]
    records = _eval_records(shadow_report(), "schema_records")
    assert len(records) == 2
    assert all(r.get("expansion_index") is None for r in records)


def test_scoped_payload_does_not_infer_a_lazy_group_by_schema(shadow_report):
    grouped = pl.LazyFrame({"key": [1, 1], "x": [2, 3]}).group_by("key").agg(pl.all())
    q = grouped.select(
        (~cs.by_name("key")).list.agg(pl.element().first()).name.prefix("p_")
    )
    assert q.collect_schema() == {"p_x": pl.Int64}
    assert q.collect()["p_x"].to_list() == [2]
    for key in ("schema_records", "records"):
        assert not _eval_records(shadow_report(), key)
