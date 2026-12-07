import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def test_projection_chain_uses_stage_snapshots_and_preserves_untouched_columns(
    shadow_report,
):
    frame = pl.LazyFrame(
        {"n": [2, 1], "keep": ["second", "first"], "discard": [300, 400]},
        schema={"n": pl.Int8, "keep": pl.String, "discard": pl.Int64},
    )
    q = (
        frame.filter(pl.col("n") > 0)
        .select(pl.col("n").cast(pl.Int16).alias("w"), "keep")
        .with_columns(w=pl.col("w").cast(pl.Int32), old=pl.col("w"))
        .sort("w")
        .select(
            after=pl.col("w").first(),
            before=pl.col("old").last(),
            same=pl.col("keep").first(),
        )
    )
    assert q.collect_schema() == {
        "after": pl.Int32,
        "before": pl.Int16,
        "same": pl.String,
    }
    assert q.collect().rows() == [(1, 2, "first")]
    report = shadow_report()
    assert report["collects"] == report["schemas"] == 1
    expected = [
        ("after", "w", "Int32", "agg.first"),
        ("before", "old", "Int16", "agg.last"),
        ("same", "keep", "String", "agg.first"),
    ]
    for key in ("schema_records", "records"):
        assert len(report[key]) == len(expected)
        for r, (output, source, dtype, operation) in zip(
            report[key], expected, strict=True
        ):
            assert r["operation"] == operation and r["output"] == output
            assert r["inputs"] == [{"column": source, "dtype": dtype}]
            assert r["input_steps"] == ["Sort", "HStack", "Select", "Filter"]
            assert r["oracle"] == r["planned"] == dtype
            assert r["plan_matches"] is True
            if key == "records":
                assert r["actual"] == dtype and r["actual_matches"] is True


def test_select_does_not_leave_dropped_columns_in_scope(shadow_report):
    frame = pl.LazyFrame({"n": [1], "dropped": ["x"]})
    q = frame.select("n").select(pl.col("dropped").first())
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="dropped"):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["input_steps"] == ["Select"]
    assert record["inputs"] == [{"column": "dropped", "dtype": None}]
    assert record["oracle"] is None and record["planned"] is None


@pytest.mark.parametrize("kind", ["unresolved", "wildcard", "sequential"])
def test_untrusted_stage_never_passes_through_even_untouched_columns(
    shadow_report, kind
):
    frame = pl.LazyFrame(
        {"n": [2, 3], "target": [0, 0]},
        schema={"n": pl.Int16, "target": pl.Int32},
    )
    if kind == "unresolved":
        upstream = frame.with_columns(other=pl.col("n").cast(pl.dtype_of("target")))
    elif kind == "wildcard":
        upstream = frame.select(pl.all())
    else:
        upstream = frame.with_columns_seq(other=pl.col("n").cast(pl.Int32))
    q = upstream.select(pl.col("n").first())
    assert q.collect_schema() == {"n": pl.Int16}
    assert q.collect().rows() == [(2,)]
    report = shadow_report()
    assert report["collects"] == report["schemas"] == 1
    assert report["records"] == report["schema_records"] == []


@pytest.mark.parametrize("kind", ["select", "with_columns"])
def test_duplicate_names_do_not_publish_any_intermediate_schema(shadow_report, kind):
    frame = pl.LazyFrame({"n": [2], "other": [3]})
    upstream = getattr(frame, kind)(
        pl.col("n").cast(pl.Int32).alias("n"), pl.col("other").alias("n")
    )
    q = upstream.select(pl.col("n").first())
    with pytest.raises(pl.exceptions.PolarsError, match="duplicate"):
        q.collect_schema()
    report = shadow_report()
    assert report["schemas"] == 1 and report["schema_records"] == []


def test_hstack_does_not_bind_a_reference_to_its_new_sibling(shadow_report):
    frame = pl.LazyFrame({"n": [2]}, schema={"n": pl.Int16})
    q = frame.with_columns(created=pl.col("n"), invalid=pl.col("created")).select(
        pl.col("created").first()
    )
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="created"):
        q.collect_schema()
    report = shadow_report()
    assert report["schemas"] == 1 and report["schema_records"] == []


def test_opaque_source_declared_schema_is_not_an_independent_answer(shadow_report):
    calls = []

    def passthrough(frame):
        calls.append(frame.height)
        return frame

    frame = pl.LazyFrame({"n": [4]}, schema={"n": pl.Int16})
    q = frame.map_batches(passthrough, schema={"n": pl.Int16}).select(
        pl.col("n").first()
    )
    assert q.collect_schema() == {"n": pl.Int16}
    assert not calls
    assert q.collect().rows() == [(4,)]
    assert calls
    report = shadow_report()
    assert report["collects"] == report["schemas"] == 1
    assert report["records"] == report["schema_records"] == []


def test_projection_width_budget_bounds_recovery(shadow_report):
    columns = {f"x{i}": [i] for i in range(33)}
    frame = pl.LazyFrame(columns)
    for width in (32, 33):
        q = frame.select(*list(columns)[:width]).select(pl.col("x0").first())
        assert q.collect_schema() == {"x0": pl.Int64}
        assert q.collect().rows() == [(0,)]
    report = shadow_report()
    assert report["schemas"] == report["collects"] == 2
    for key in ("schema_records", "records"):
        (record,) = report[key]
        assert record["query"] == 1
        assert record["input_steps"] == ["Select"]
        assert record["oracle"] == record["planned"] == "Int64"
        assert record["plan_matches"] is True
