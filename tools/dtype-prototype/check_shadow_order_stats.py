import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


@pytest.mark.parametrize("scope", ["select", "group_by"])
def test_order_scalar_roots(shadow_report, scope):
    frame = pl.LazyFrame(
        {
            "g": ["a", "a", "b", "b"],
            "n": [2, 3, 4, 5],
            "key": [1, 9, 3, 7],
            "payload": ["x", "y", "z", "w"],
            "maybe": [1, None, 2, None],
        },
        schema_overrides={"n": pl.Int16},
    )
    expressions = {
        "p": pl.col("n").product(),
        "at_min": pl.col("n").arg_min(),
        "picked": pl.col("payload").max_by("key"),
        "missing": pl.col("maybe").null_count(),
    }
    if scope == "select":
        q = frame.select(**expressions)
        expected = {"p": [120], "at_min": [0], "picked": ["y"], "missing": [2]}
    else:
        q = frame.group_by("g", maintain_order=True).agg(**expressions)
        expected = {
            "g": ["a", "b"],
            "p": [6, 20],
            "at_min": [0, 0],
            "picked": ["y", "w"],
            "missing": [1, 1],
        }
    index = pl.get_index_type()
    schema = {"p": pl.Int64, "at_min": index, "picked": pl.String, "missing": index}
    if scope == "group_by":
        schema = {"g": pl.String, **schema}
    assert q.collect_schema() == schema
    result = q.collect()
    assert result.schema == schema
    assert result.to_dict(as_series=False) == expected

    report = shadow_report()
    for source in ["schema_records", "records"]:
        records = report[source]
        assert [r["operation"] for r in records] == [
            "product",
            "arg_min",
            "max_by",
            "null_count",
        ]
        assert all(r["scope"] == scope and r["plan_matches"] is True for r in records)
        assert records[2]["inputs"] == [
            {"column": "payload", "dtype": "String"},
            {"column": "key", "dtype": "Int64"},
        ]
    assert all(r["actual_matches"] is True for r in report["records"])


def test_quantile_vs_approximate_quantile(shadow_report):
    frame = pl.LazyFrame({"n": [1, 4]}, schema={"n": pl.Int16})
    fractions = pl.lit([0.0, 1.0], dtype=pl.List(pl.Float64))
    q = frame.select(
        exact=pl.col("n").quantile(fractions, interpolation="linear"),
        estimated=pl.col("n").approx_quantile(fractions, method="kll", error=0.01),
    )
    result = q.collect()
    assert result.schema == {
        "exact": pl.List(pl.Float64),
        "estimated": pl.List(pl.Int16),
    }
    assert result.to_dict(as_series=False) == {
        "exact": [[1.0, 4.0]],
        "estimated": [[1, 4]],
    }
    exact, estimated = shadow_report()["records"]
    assert exact["operation"] == "quantile"
    assert exact["parameters"] == {"method": "linear"}
    assert estimated["operation"] == "approx_quantile"
    assert estimated["parameters"] == {
        "method": "kll",
        "error": 0.01,
        "use_formal_bound": False,
    }
    assert exact["oracle"] == "List(Float64)"
    assert estimated["oracle"] == "List(Int16)"
    assert exact["actual_matches"] is True and estimated["actual_matches"] is True


def test_value_counts_uses_input_name_not_root_alias(shadow_report):
    q = pl.LazyFrame({"letter": ["b", "b", "a", "b"]}).select(
        result=pl.col("letter").value_counts(sort=True, name="share", normalize=True)
    )
    expected = {"result": pl.Struct({"letter": pl.String, "share": pl.Float64})}
    assert q.collect_schema() == expected
    result = q.collect()
    assert result.schema == expected
    assert result["result"].to_list() == [
        {"letter": "b", "share": 0.75},
        {"letter": "a", "share": 0.25},
    ]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "value_counts"
    assert r["oracle"] == {"Struct": [["letter", "String"], ["share", "Float64"]]}
    assert r["parameters"] == {
        "sort": True,
        "parallel": False,
        "name": "share",
        "normalize": True,
    }
    assert r["actual_matches"] is True


def test_index_operations_distinguish_covered_and_unmodeled_comparison(shadow_report):
    q = pl.LazyFrame({"n": [1, 3, 5]}, schema={"n": pl.Int16}).select(
        idx=pl.col("n").index_of(pl.lit(3, dtype=pl.Int16)),
        right=pl.col("n").search_sorted(pl.lit(3, dtype=pl.Int16), side="right"),
        mixed=pl.col("n").search_sorted(pl.lit(3, dtype=pl.UInt8), side="left"),
    )
    result = q.collect()
    assert result.schema == dict.fromkeys(
        ["idx", "right", "mixed"], pl.get_index_type()
    )
    assert result.to_dict(as_series=False) == {"idx": [1], "right": [2], "mixed": [1]}
    idx, right, mixed = shadow_report()["records"]
    assert idx["operation"] == "index_of" and idx["actual_matches"] is True
    assert right["operation"] == "search_sorted" and right["actual_matches"] is True
    assert right["parameters"] == {"side": "right", "descending": False}
    assert mixed["diagnostic_kind"] == "Unsupported"
    assert mixed["oracle"] is None and mixed["plan_actual_matches"] is True


def test_top_k_by_preserves_payload_dtype(shadow_report):
    q = pl.LazyFrame(
        {"name": ["p", "q", "r"], "score": [2, 1, 3], "tie": [0, 2, 1]},
    ).select(out=pl.col("name").top_k_by(["score", "tie"], k=2, reverse=[False, True]))
    result = q.collect()
    assert result.schema == {"out": pl.String}
    assert sorted(result["out"].to_list()) == ["p", "r"]
    (r,) = shadow_report()["records"]
    assert r["operation"] == "top_k_by"
    assert r["inputs"][1] == {"int": "2"}
    assert r["parameters"] == {"descending": [False, True]}
    assert r["actual_matches"] is True


def test_distinct_vectors_and_rank_index_width(shadow_report):
    frame = pl.LazyFrame({"n": [6, 3, 6, 9]}, schema={"n": pl.Int16})
    distinct = frame.select(
        values=pl.col("n").unique(maintain_order=True),
        counts=pl.col("n").unique_counts(),
        indices=pl.col("n").arg_unique(),
    ).collect()
    index = pl.get_index_type()
    assert distinct.schema == {"values": pl.Int16, "counts": index, "indices": index}
    assert distinct.to_dict(as_series=False) == {
        "values": [6, 3, 9],
        "counts": [2, 1, 1],
        "indices": [0, 1, 3],
    }

    rank = frame.select(
        average=pl.col("n").rank("average"), dense=pl.col("n").rank("dense")
    ).collect()
    assert rank.schema == {"average": pl.Float64, "dense": index}
    assert rank.to_dict(as_series=False) == {
        "average": [2.5, 1.0, 2.5, 4.0],
        "dense": [2, 1, 2, 3],
    }
    records = shadow_report()["records"]
    assert [r["operation"] for r in records] == [
        "unique",
        "unique_counts",
        "arg_unique",
        "rank",
        "rank",
    ]
    assert records[0]["parameters"] == {"maintain_order": True}
    assert records[3]["parameters"]["method"] == "average"
    assert all(r["actual_matches"] is True for r in records)


def test_index_dtype_does_not_make_arg_where_operand_valid(shadow_report):
    q = pl.LazyFrame({"n": [1, 0]}).select(idx=pl.arg_where("n"))
    assert q.collect_schema() == {"idx": pl.get_index_type()}
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    (r,) = shadow_report()["records"]
    assert r["operation"] == "arg_where"
    assert r["diagnostic_kind"] == "Invalid"
    assert r["oracle"] is None
    assert r["planned"] == str(pl.get_index_type()) and r["actual"] is None
