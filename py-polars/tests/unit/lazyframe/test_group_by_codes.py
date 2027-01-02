"""Strings of a small join input are grouped by as an integer code."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch

CODE = "__POLARS_GROUP_CODE"
N = 210_000


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path: Path = tmp_path_factory.mktemp("codes")
    i = pl.int_range(N)
    pl.select(
        fk=pl.when(i % 101 != 0).then(i * 7 % 997),
        sk=i % 12,
        v=i % 31,
        name=(i % 3).cast(pl.String),
    ).write_parquet(path / "fact.parquet")
    k = pl.int_range(1000)
    # Keys that share their strings, and nulls among them.
    pl.select(
        k=k,
        name=pl.when(k % 13 != 0).then(pl.format("name {}", k % 37)),
        brand=pl.when(k % 17 != 0).then(pl.format("Brand {}", k % 5)),
        size=pl.when(k % 11 != 0).then(k % 4),
        x=(k % 3).cast(pl.Float64),
    ).write_parquet(path / "item.parquet")
    pl.select(
        s=pl.int_range(12),
        store=pl.format("store {}", pl.int_range(12) % 5),
    ).write_parquet(path / "store.parquet")
    return path


def scan(data: Path, name: str) -> pl.LazyFrame:
    return pl.scan_parquet(data / f"{name}.parquet")


def joined(data: Path, **kwargs: Any) -> pl.LazyFrame:
    fact, item = scan(data, "fact"), scan(data, "item")
    return fact.join(item, left_on="fk", right_on="k", **kwargs)


def n_codes(lf: pl.LazyFrame) -> int:
    plan = lf.explain(engine="streaming")
    return plan.count(f"ROW INDEX name: {CODE}")


def assert_codes(lf: pl.LazyFrame, codes: int) -> None:
    assert n_codes(lf) == codes
    expected = lf.collect(optimizations=pl.QueryOptFlags.none())
    out = lf.collect(engine="streaming")
    assert_frame_equal(out, expected, check_row_order=False)


def test_group_by_codes(data: Path) -> None:
    lf = joined(data)
    total = pl.col("v").sum()
    assert_codes(lf.group_by("brand").agg(total), 1)
    assert_codes(lf.group_by("sk", "name_right", "size", "brand").agg(total), 1)
    assert_codes(lf.group_by("name", "brand").agg(pl.len()), 1)
    assert_codes(lf.group_by("brand").agg(pl.col("name_right").n_unique()), 1)
    # The string is also read by an aggregate.
    assert_codes(lf.group_by("brand").agg(pl.col("brand").max().alias("b")), 1)


def test_group_by_codes_computed_keys(data: Path) -> None:
    lf = joined(data)
    upper = pl.col("brand").str.to_uppercase().alias("upper")
    assert_codes(lf.group_by(upper, "sk").agg(pl.len()), 1)
    lf = lf.with_columns(upper).filter(pl.col("upper") != "BRAND 2")
    lf = lf.select("v", b="upper", n=pl.col("size") + 1)
    assert_codes(lf.group_by("b", "n").agg(pl.col("v").max()), 1)
    # Of both inputs
    both = pl.concat_str("name", "brand").alias("both")
    assert_codes(joined(data).group_by(both).agg(pl.len()), 0)


@pytest.mark.parametrize(
    "key",
    [
        pl.concat_str(pl.col("brand").str.slice(0, 3), pl.lit("-"), "name_right"),
        pl.col("brand") + pl.col("name_right"),
        pl.col("brand").str.strip_chars("B1"),
        pl.col("brand").fill_null("unknown"),
        pl.col("size").cast(pl.String, strict=False),
    ],
)
def test_group_by_codes_infallible_key(data: Path, key: pl.Expr) -> None:
    assert_codes(joined(data).group_by(key.alias("key")).len(), 1)


def test_group_by_codes_several_inputs(data: Path) -> None:
    lf = joined(data).join(scan(data, "store"), left_on="sk", right_on="s")
    keys = ["brand", "store", "size"]
    assert_codes(lf.group_by(keys).agg(pl.col("v").sum(), pl.len()), 2)
    lf = lf.filter(pl.col("v") > 3).group_by(keys).agg(pl.col("v").mean())
    assert_codes(lf.filter(pl.col("v") > 12), 2)


def test_group_by_codes_joins(data: Path) -> None:
    fact, item = scan(data, "fact"), scan(data, "item")
    # From the left input
    lf = item.join(fact, left_on="k", right_on="fk")
    assert_codes(lf.group_by("brand", "sk").agg(pl.len()), 1)
    assert_codes(
        joined(data)
        .join(item, left_on="fk", right_on="k", how="semi")
        .group_by("brand")
        .len(),
        1,
    )
    # The nulls of rows without a match are no value of the input.
    assert_codes(joined(data, how="left").group_by("brand").len(), 0)
    assert_codes(
        joined(data, maintain_order="left")
        .group_by("brand", maintain_order=True)
        .len(),
        0,
    )


def test_group_by_codes_renamed_by_the_join(data: Path) -> None:
    item = scan(data, "item").select("k", "name", "brand")
    lf = item.join(scan(data, "fact"), left_on="k", right_on="fk")
    # Without `name` on the left, `name_right` would be called `name`.
    out = lf.group_by("name").agg(pl.col("name_right").n_unique())
    assert_codes(out, 0)
    lf = lf.filter(pl.col("name_right") > pl.col("brand").str.slice(6))
    assert_codes(lf.group_by("name").agg(pl.len()), 0)


def test_group_by_codes_left_alone(data: Path) -> None:
    lf = joined(data)
    assert_codes(lf.group_by("size").len(), 0)
    assert_codes(lf.group_by("name").len(), 0)
    assert_codes(lf.head(1000).group_by("brand").len().select("len").sum(), 0)
    assert_codes(scan(data, "item").group_by("brand").len(), 0)
    # Of the keys of the input, the float stays a key.
    assert_codes(lf.group_by("brand", "x").len(), 1)
    assert n_codes(lf.group_by("brand").len().head(0)) <= 1


@pytest.mark.parametrize(
    "key",
    [
        pl.col("brand").str.extract(pl.col("pattern")),
        pl.col("pattern").str.decode("hex"),
        pl.col("brand").str.slice(0, pl.col("length")),
        pl.col("brand").str.to_integer(),
        pl.col("brand").cast(pl.Int64),
        pl.col("raw").cast(pl.String, wrap_numerical=True),
        (pl.col("a") + pl.col("b")).cast(pl.Binary, strict=False),
        pl.col("unmatched").cast(pl.Boolean, strict=False),
    ],
)
def test_group_by_codes_fallible_key(key: pl.Expr) -> None:
    fact = pl.LazyFrame({"k": [0, 1] * (N // 2)})
    dim = pl.LazyFrame(
        {
            "k": [0, 1, 2],
            "brand": ["11", "22", "x"],
            "pattern": ["61", "62", "("],
            "length": [1, 2, -1],
            "unmatched": [None, None, "x"],
            "raw": [b"a", b"b", b"\xff"],
            "a": [[1], [2], [3, 4]],
            "b": [[5], [6], [7]],
        },
        schema_overrides={"a": pl.List(pl.UInt8), "b": pl.List(pl.UInt8)},
    )
    lf = fact.join(dim, on="k")
    # The row that the key raises on has no match.
    assert_codes(lf.group_by(key.alias("key")).len(), 0)
    assert_codes(lf.group_by("brand", key.alias("key")).len(), 1)
    assert_codes(lf.with_columns(key=key).group_by("brand", "key").len(), 1)


@pytest.mark.parametrize("values", [[["Brand 1"]], [["Brand 1", "Brand 2"]]])
def test_group_by_codes_series_literal(data: Path, values: list[list[str]]) -> None:
    key = pl.col("brand").is_in(pl.Series(values)).alias("key")
    assert_codes(joined(data).group_by("brand", key).len(), 1)
    assert_codes(joined(data).with_columns(key).group_by("brand", "key").len(), 1)


def test_group_by_codes_struct_eval(data: Path) -> None:
    lf = joined(data).with_columns(pl.col("brand").str.to_uppercase())
    key = pl.struct("size").struct.with_fields(pl.col("brand")).struct.field("brand")
    assert_codes(lf.group_by(key).len(), 0)


def test_group_by_codes_sorted_flag(data: Path) -> None:
    lf = joined(data).filter(pl.col("brand") == "Brand 1")
    # Only the rows that are left are sorted.
    assert_codes(lf.group_by(pl.col("brand").set_sorted()).len(), 0)


def test_group_by_codes_sorted_flag_in_join_key(data: Path) -> None:
    item = scan(data, "item").sort("k", descending=True)
    key = pl.when(pl.col("k").set_sorted(descending=True) < 500).then(pl.col("k"))
    lf = scan(data, "fact").join(item, left_on="fk", right_on=key)
    assert_codes(lf.group_by("brand").len(), 0)


def test_group_by_codes_nested(data: Path) -> None:
    fact = scan(data, "fact").select("v")
    lf = scan(data, "item").select("brand")
    for _ in range(8):
        grouped = fact.join(lf, how="cross").group_by("brand").len()
        lf = grouped.sort("len", "brand").head(1).select("brand")
    # Only the last one, as its small input has the others.
    plan = lf.explain(
        engine="streaming", optimizations=pl.QueryOptFlags(comm_subplan_elim=False)
    )
    assert len(set(re.findall(rf"{CODE}_\d+", plan))) == 1


def test_group_by_codes_recursive_query(data: Path) -> None:
    query = """
        WITH RECURSIVE t AS (
          SELECT 0 AS n, 'x' AS brand
          UNION ALL
          SELECT t.n + 1, g.brand
          FROM t CROSS JOIN (
            SELECT brand FROM fact JOIN item ON fk = k GROUP BY brand LIMIT 1
          ) g
          WHERE t.n < 3
        )
        SELECT n FROM t
    """
    ctx = pl.SQLContext(fact=scan(data, "fact"), item=scan(data, "item"))
    assert_codes(ctx.execute(query), 0)


def test_group_by_codes_object_key(data: Path) -> None:
    item = (
        scan(data, "item")
        .collect()
        .with_columns(o=pl.Series([1] * 1000, dtype=pl.Object))
    )
    lf = scan(data, "fact").join(item.lazy(), left_on="fk", right_on="k")
    assert n_codes(lf.group_by("brand", "o").len()) == 1


def test_group_by_codes_repeated_projections(data: Path) -> None:
    lf = joined(data)
    for _ in range(40):
        lf = lf.with_columns(size=pl.col("size") + pl.col("size"))
    assert_codes(lf.group_by("brand", "size").len(), 1)


def test_group_by_codes_maintain_errors(
    data: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    lf = joined(data).group_by("brand").len()
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    assert_codes(lf, 0)


@pytest.mark.parametrize(
    "expr", [pl.col("size").fill_null(0).cum_sum(), pl.col("size").shift(1)]
)
def test_group_by_codes_reads_other_rows(data: Path, expr: pl.Expr) -> None:
    item = scan(data, "item").with_columns(n=expr)
    lf = scan(data, "fact").join(item, left_on="fk", right_on="k")
    # The codes are joined above the projection.
    assert_codes(lf.group_by("brand").agg(pl.col("n").sum()), 1)
    item = scan(data, "item").join(
        scan(data, "store"), left_on="size", right_on="s", maintain_order="left"
    )
    lf = scan(data, "fact").join(item.with_columns(n=expr), left_on="fk", right_on="k")
    assert_codes(lf.group_by("brand").agg(pl.col("n").sum()), 0)
    lf = scan(data, "fact").join(
        item.with_columns(n=pl.len()), left_on="fk", right_on="k"
    )
    assert_codes(lf.group_by("brand").agg(pl.col("n").sum()), 0)
