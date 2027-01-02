"""`S ⋈ GroupBy(R)` on grouping keys becomes `S ⋈ GroupBy(R ⋉ S)`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch

ON = pl.QueryOptFlags(join_order=True)
OFF = pl.QueryOptFlags(join_order=False)


def scanned(tmp_path: Path, name: str, df: pl.DataFrame) -> pl.LazyFrame:
    # Parquet scans carry the row counts and key ranges the estimator needs.
    df.write_parquet(tmp_path / f"{name}.parquet")
    return pl.scan_parquet(tmp_path / f"{name}.parquet")


def frames(tmp_path: Path, nulls: bool = False) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    n = 100_000
    rows = pl.DataFrame(
        {
            "k": [i // 2 + 1 for i in range(n)],
            "k2": [i % 3 for i in range(n)],
            "v": [float(i % 7) for i in range(n)],
        }
    )
    # Sparse in the key range, with repeated keys and keys nothing groups on.
    keys = [i * 10 + 1 for i in range(100)]
    dim = pl.DataFrame(
        {
            "d": keys + [11, 11, 999_999],
            "w": [i % 4 for i in range(len(keys))] + [5, 6, 7],
        }
    )
    if nulls:
        rows = rows.with_columns(
            k=pl.when(pl.col("k") % 1000 == 1).then(None).otherwise(pl.col("k"))
        )
        dim = dim.with_columns(
            d=pl.when(pl.col("d") == 11).then(None).otherwise(pl.col("d"))
        )
    return scanned(tmp_path, "rows", rows), scanned(tmp_path, "dim", dim)


def restricted(plan: str) -> bool:
    return "SEMI JOIN" in plan and "CACHE" in plan


def assert_same_result(lf: pl.LazyFrame) -> None:
    expected = lf.collect(optimizations=OFF)
    for engine in ("in-memory", "streaming"):
        out = lf.collect(engine=engine, optimizations=ON)
        assert out.schema == lf.collect_schema()
        assert_frame_equal(out, expected, check_row_order=False)


def assert_restricted(lf: pl.LazyFrame) -> None:
    assert not restricted(lf.explain(optimizations=OFF))
    assert restricted(lf.explain(optimizations=ON))
    assert_same_result(lf)


def assert_not_restricted(lf: pl.LazyFrame) -> None:
    assert not restricted(lf.explain(optimizations=ON))
    assert_same_result(lf)


def test_restricts_group_by_input(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(
        pl.col("v").sum().alias("total"), pl.len(), pl.col("v").mean().alias("mean")
    )
    lf = dim.join(grouped, left_on="d", right_on="k")
    assert_restricted(lf)
    out = lf.collect(optimizations=ON)
    # Every dimension row keeps its own match; the repeated key comes out thrice.
    assert out.height == 102
    assert out.filter(pl.col("d") == 11)["total"].to_list() == [6.0, 6.0, 6.0]
    assert out["len"].unique().to_list() == [2]


def test_grouped_side_may_be_left(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    assert_restricted(grouped.join(dim, left_on="k", right_on="d"))


@pytest.mark.parametrize("how", ["left", "semi", "anti"])
def test_other_joins_with_groups(tmp_path: Path, how: Any) -> None:
    rows, dim = frames(tmp_path, nulls=True)
    grouped = rows.group_by("k").agg(pl.col("v").sum()).filter(pl.col("v") > 3)
    assert_restricted(dim.join(grouped, left_on="d", right_on="k", how=how))


@pytest.mark.parametrize("how", ["left", "right", "full", "anti"])
def test_unmatched_groups_are_left_alone(tmp_path: Path, how: Any) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    if how == "right":
        query = dim.join(grouped, left_on="d", right_on="k", how=how)
    else:
        query = grouped.join(dim, left_on="k", right_on="d", how=how)
    assert_not_restricted(query)


def test_semi_join_moves_below_join(tmp_path: Path) -> None:
    rows, _ = frames(tmp_path)
    groups = scanned(
        tmp_path,
        "groups",
        pl.DataFrame({"k": range(1, 50_001), "g": [i // 100 for i in range(50_000)]}),
    )
    picked = scanned(tmp_path, "picked", pl.DataFrame({"g": [3, 450], "w": [1, 2]}))
    grouped = rows.join(groups, on="k").group_by("g").agg(pl.col("v").sum())
    query = picked.join(grouped, on="g")
    assert_restricted(query)
    plan = query.explain(optimizations=ON)
    semi = plan.index("SEMI JOIN")
    assert "rows.parquet" not in plan[semi : plan.index("END SEMI JOIN")]


def test_groups_read_once_per_cached_join(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    joined = dim.join(grouped, left_on="d", right_on="k")
    query = joined.filter(pl.col("w") == 1).join(
        joined.filter(pl.col("w") == 2), on="v", how="inner"
    )
    assert_restricted(query)


def test_join_on_some_of_the_grouping_keys(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k", "k2").agg(pl.col("v").sum())
    lf = dim.join(grouped, left_on="d", right_on="k")
    assert_restricted(lf)
    assert lf.collect(optimizations=ON).height == 102 * 2


def test_composite_keys(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    dim = dim.with_columns(k2=pl.col("w") % 3)
    grouped = rows.group_by("k", "k2").agg(pl.col("v").sum())
    assert_restricted(dim.join(grouped, left_on=["d", "k2"], right_on=["k", "k2"]))


def test_aliased_and_renamed_keys(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = (
        rows.group_by(pl.col("k").alias("key"))
        .agg(pl.col("v").sum().alias("total"))
        .select(pl.col("key").alias("id"), pl.col("total") * 2)
        .with_columns(pl.col("id").alias("id2"), half=pl.col("total") / 2)
    )
    assert_restricted(dim.join(grouped, left_on="d", right_on="id2"))


def test_filter_on_aggregate_between(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = (
        rows.group_by("k")
        .agg(pl.col("v").sum().alias("total"))
        .filter(pl.col("total") > 3)
    )
    lf = dim.join(grouped, left_on="d", right_on="k").filter(
        pl.col("w") < pl.col("total")
    )
    assert_restricted(lf)


@pytest.mark.parametrize("nulls_equal", [False, True])
def test_null_keys(tmp_path: Path, nulls_equal: bool) -> None:
    rows, dim = frames(tmp_path, nulls=True)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    lf = dim.join(grouped, left_on="d", right_on="k", nulls_equal=nulls_equal)
    assert_restricted(lf)
    out = lf.collect(optimizations=ON)
    assert out["d"].null_count() == (3 if nulls_equal else 0)


def test_empty_dimension(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    dim = dim.filter(pl.col("w") > 100)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    lf = dim.join(grouped, left_on="d", right_on="k")
    assert_restricted(lf)
    assert lf.collect(optimizations=ON).height == 0


def test_dimension_shared_with_another_reader(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    lf = pl.concat(
        [
            dim.join(grouped, left_on="d", right_on="k").select("d", "w"),
            dim.select("d", "w"),
        ]
    )
    assert_restricted(lf)


def test_nonselective_dimension_is_left_alone(tmp_path: Path) -> None:
    rows, _ = frames(tmp_path)
    # Every key of the rows is in the dimension.
    dim = scanned(tmp_path, "full", pl.DataFrame({"d": list(range(1, 50_001)), "w": 1}))
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    assert_not_restricted(dim.join(grouped, left_on="d", right_on="k"))


def test_join_on_aggregate_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("k").max().alias("k2"))
    assert_not_restricted(dim.join(grouped, left_on="d", right_on="k2"))


def test_computed_grouping_key_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by((pl.col("k") + 1).alias("k")).agg(pl.col("v").sum())
    assert_not_restricted(dim.join(grouped, left_on="d", right_on="k"))


def test_grouping_key_over_the_rows_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k", pl.len().alias("n")).agg(pl.col("v").sum())
    query = dim.join(grouped, left_on="d", right_on="k")
    assert_not_restricted(query)
    assert query.collect(optimizations=ON)["n"].unique().to_list() == [100_000]


def test_fallible_join_key_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = (
        rows.group_by("k")
        .agg(pl.col("v").sum(), (pl.col("k") < 100).all().alias("keep"))
        .filter("keep")
    )
    query = dim.filter(pl.col("d") < 100).join(
        grouped,
        left_on=pl.col("d").cast(pl.Int8),
        right_on=pl.col("k").cast(pl.Int8),
    )
    assert_not_restricted(query)
    assert query.collect(optimizations=ON).height == 12


@pytest.mark.parametrize("draw", [pl.element().shuffle(), pl.element().mode()])
def test_random_join_key_is_left_alone(tmp_path: Path, draw: pl.Expr) -> None:
    rows = scanned(
        tmp_path,
        "rows",
        pl.DataFrame(
            {
                "k": [i // 100 + 1 for i in range(100_000)],
                "k2": [i % 100 for i in range(100_000)],
                "v": 1,
            }
        ),
    )
    dim = scanned(
        tmp_path,
        "dim",
        pl.DataFrame(
            {"d": [10 * i + 1 for i in range(100)], "w": [list(range(100))] * 100}
        ),
    )
    grouped = rows.group_by("k", "k2").agg(pl.col("v").sum())
    # Every key the dimension can draw has a group, so every row matches once.
    query = dim.join(
        grouped,
        left_on=["d", pl.col("w").list.eval(draw).list.first()],
        right_on=["k", "k2"],
    )
    assert not restricted(query.explain(optimizations=ON))
    for engine in ("in-memory", "streaming"):
        assert query.collect(engine=engine, optimizations=ON).height == 100


def test_validated_join_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    rows = rows.with_columns(
        k2=pl.when(pl.col("k") < 1000).then(pl.lit(0)).otherwise(pl.col("k2"))
    )
    grouped = rows.group_by("k", "k2").agg(pl.col("v").sum())
    query = dim.join(grouped, left_on="d", right_on="k", validate="m:1")
    assert not restricted(query.explain(optimizations=ON))
    for engine in ("in-memory", "streaming"):
        with pytest.raises(pl.exceptions.ComputeError, match="m:1 validation"):
            query.collect(engine=engine, optimizations=ON)


@pytest.mark.parametrize(
    "grouped",
    [
        lambda rows: rows.group_by("k", maintain_order=True).agg(pl.col("v").sum()),
        lambda rows: rows.group_by("k").map_groups(
            lambda df: df.head(1),
            schema={"k": pl.Int64, "k2": pl.Int64, "v": pl.Float64},
        ),
        lambda rows: (
            rows.group_by("k")
            .agg(pl.col("v").sum())
            .filter(pl.col("v") == pl.col("v").max())
        ),
        lambda rows: (
            rows.group_by("k")
            .agg(pl.col("v").sum())
            .select("k", pl.col("v").cast(pl.Int8, strict=True))
        ),
        lambda rows: (
            rows.group_by("k")
            .agg(pl.col("v").sum())
            .select("k", pl.col("v").map_elements(lambda x: x, return_dtype=pl.Float64))
        ),
    ],
    ids=["maintain_order", "map_groups", "non_elementwise", "fallible", "udf"],
)
def test_unsafe_group_by_is_left_alone(tmp_path: Path, grouped: Any) -> None:
    rows, dim = frames(tmp_path)
    assert_not_restricted(dim.join(grouped(rows), left_on="d", right_on="k"))


def test_sliced_group_by_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    # Which groups the slice keeps is not fixed, so only the plan is checked.
    grouped = rows.group_by("k").agg(pl.col("v").sum()).head(10)
    lf = dim.join(grouped, left_on="d", right_on="k")
    assert not restricted(lf.explain(optimizations=ON))


def test_dimension_built_from_the_groups_is_left_alone(tmp_path: Path) -> None:
    rows, _ = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum().alias("total"))
    dim = grouped.filter(pl.col("total") > 4).select(pl.col("k").alias("d"))
    assert_not_restricted(dim.join(grouped, left_on="d", right_on="k"))


def test_shared_groups_are_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum().alias("total"))
    lf = pl.concat(
        [
            dim.join(grouped, left_on="d", right_on="k").select("d", "total"),
            grouped.select(pl.col("k").alias("d"), "total"),
        ]
    )
    assert_not_restricted(lf)


@pytest.mark.parametrize(
    "agg",
    [
        pl.col("v").first(),
        pl.col("v").last(),
        pl.col("v"),
        pl.col("v").head(2).sum(),
        pl.col("v").arg_max(),
        pl.col("v").sort_by("k2").first(),
        pl.col("v").set_sorted(descending=True).min(),
    ],
)
def test_order_sensitive_aggregate_is_left_alone(tmp_path: Path, agg: pl.Expr) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.sort("v", "k2", "k", descending=True).group_by("k").agg(agg)
    assert_not_restricted(dim.join(grouped, left_on="d", right_on="k"))


def test_computed_join_key_is_left_alone(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    rows = rows.with_columns(x=pl.when(pl.col("k2") == 0).then(0.0).otherwise(-0.0))
    grouped = rows.group_by("k", "x").len()
    dim = dim.with_columns(y=pl.lit(float("inf")))
    lf = dim.join(grouped, left_on=["d", "y"], right_on=["k", 1.0 / pl.col("x")])
    assert not restricted(lf.explain(optimizations=ON))


def test_recursive_query_is_left_alone(tmp_path: Path) -> None:
    rows, _ = frames(tmp_path)
    ctx = pl.SQLContext(
        src=pl.LazyFrame({"x": [10 * i + 1 for i in range(20)]}).select(
            pl.col("x").shuffle()
        ),
        groups=rows.group_by("k").agg(pl.col("v").sum()),
    )
    query = """
        WITH RECURSIVE t AS (
          SELECT 0 AS n, CAST(-1 AS BIGINT) AS x
          UNION ALL
          SELECT t.n + 1, s.x
          FROM t CROSS JOIN (
            SELECT x FROM (SELECT x FROM src LIMIT 1) d JOIN groups ON d.x = groups.k
          ) s
          WHERE t.n < 30
        )
        SELECT x FROM t WHERE n > 0
    """
    out = ctx.execute(query).collect()
    assert out.height == 30
    assert out["x"].n_unique() > 1


def test_maintain_errors(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("k").cast(pl.Int8).sum().alias("s"))
    lf = dim.filter(pl.col("d") < 50).join(grouped, left_on="d", right_on="k")
    assert_frame_equal(
        lf.select("d", "s").sort("d").collect(optimizations=ON).head(1),
        pl.DataFrame({"d": [1], "s": [2]}, schema_overrides={"s": pl.Int64}),
    )
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    assert not restricted(lf.explain(optimizations=ON))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        lf.collect(optimizations=ON)


def test_shared_side_is_not_restricted_again(tmp_path: Path) -> None:
    rows, dim = frames(tmp_path)
    grouped = rows.group_by("k").agg(pl.col("v").sum())
    lf = dim.select("d")
    for _ in range(5):
        lf = lf.join(grouped, left_on="d", right_on="k", how="semi")
    flags = pl.QueryOptFlags(comm_subplan_elim=False)
    # Five joins, and one restriction.
    assert lf.explain(optimizations=flags).count("SEMI JOIN:") == 6
    assert_same_result(lf)
