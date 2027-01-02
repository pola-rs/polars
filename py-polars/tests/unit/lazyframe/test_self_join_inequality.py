"""Keys with two different values are found without pairing the rows of a self-join."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from polars._typing import EngineType

FRAME = pl.LazyFrame(
    {
        "k": [1, 1, 2, 2, 3, 4, 4, None, None, 5, 5, 5],
        "k2": [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1],
        "a": [7, 8, 7, 8, 7, 9, 9, 1, 2, None, 3, 3],
    }
)
NARROW = FRAME.select("k", "a").collect().lazy()
KEYS = pl.LazyFrame({"k": [1, 1, 2, 3, 4, 5, None], "i": range(7)})


def two_values(
    lf: pl.LazyFrame, on: str | list[str] = "k", **kwargs: Any
) -> pl.LazyFrame:
    joined = lf.join(lf, on=on, suffix="_other", **kwargs)
    return joined.filter(pl.col("a") != pl.col("a_other"))


def is_grouped(lf: pl.LazyFrame) -> bool:
    return "__POLARS_SELF_JOIN_MIN" in lf.explain()


def assert_same(lf: pl.LazyFrame, *, grouped: bool) -> None:
    assert is_grouped(lf) == grouped
    expected = lf.collect(optimizations=pl.QueryOptFlags.none())
    engines: list[EngineType] = ["in-memory", "streaming"]
    for engine in engines:
        out = lf.collect(engine=engine)
        assert_frame_equal(out, expected, check_row_order=False)


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_self_join_inequality(how: Any) -> None:
    two = two_values(FRAME)
    assert_same(KEYS.join(two.select("k"), on="k", how=how), grouped=True)
    renamed = two.select(pl.col("k").alias("other"))
    query = KEYS.join(renamed, left_on="k", right_on="other", how=how)
    assert_same(query, grouped=True)
    # Two keys
    two = two_values(FRAME, on=["k", "k2"]).select("k", "k2")
    assert_same(FRAME.join(two, on=["k", "k2"], how=how), grouped=True)
    assert_same(FRAME.join(two.select("k"), on="k", how=how), grouped=True)


def test_self_join_inequality_readers() -> None:
    two = two_values(NARROW).select("k")
    assert_same(two.unique(maintain_order=False), grouped=True)
    # Through a join, a filter and a cached subplan that two semi joins read.
    joined = KEYS.join(two.filter(pl.col("k") > 1), on="k")
    query = KEYS.join(joined, on="k", how="semi").join(two, on="k", how="semi")
    assert_same(query, grouped=True)
    assert_same(pl.concat([query, query]), grouped=True)


def test_self_join_inequality_counted_rows() -> None:
    two = two_values(FRAME).select("k")
    assert_same(two, grouped=False)
    assert_same(KEYS.join(two, on="k"), grouped=False)
    assert_same(KEYS.join(two.group_by("k").len(), on="k", how="semi"), grouped=False)
    more = two.with_columns(n=pl.len().over("k")).filter(pl.col("n") > 2)
    assert_same(KEYS.join(more, on="k", how="semi"), grouped=False)
    # One of the readers of the subplan counts its rows.
    query = KEYS.join(two, on="k", how="semi").join(two.select(pl.len()), how="cross")
    assert_same(query, grouped=False)


@pytest.mark.parametrize(
    "two",
    [
        two_values(FRAME, nulls_equal=True).select("k"),
        two_values(FRAME).select("k", i="a"),
        two_values(FRAME).filter(pl.col("a_other") > 7).select("k"),
        FRAME.join(FRAME.filter(pl.col("a") > 7), on="k")
        .filter(pl.col("a") != pl.col("a_right"))
        .select("k"),
        FRAME.join(FRAME, on="k").filter(pl.col("a") < pl.col("a_right")).select("k"),
        FRAME.join(FRAME, on="k").filter(pl.col("a") != pl.col("k2_right")).select("k"),
        two_values(FRAME.with_columns(pl.col("a").cast(pl.Float64) / 0)).select("k"),
    ],
)
def test_self_join_inequality_left_alone(two: pl.LazyFrame) -> None:
    on = [name for name in two.collect_schema() if name in ("k", "i")]
    assert_same(KEYS.join(two, on=on, how="semi"), grouped=False)


def test_self_join_inequality_random_rows() -> None:
    lf = FRAME.with_columns(pl.col("a").shuffle())
    assert not is_grouped(KEYS.join(two_values(lf).select("k"), on="k", how="semi"))


@pytest.mark.parametrize(
    "values",
    [
        ["a", "b", None],
        [date(2020, 1, 1), date(2021, 1, 1), None],
        [Decimal("1.5"), Decimal("-1.5"), None],
        [True, False, None],
    ],
)
def test_self_join_inequality_dtypes(values: list[Any]) -> None:
    rows = [
        (k, a) for k, pair in enumerate([(0, 0), (0, 1), (1, 2), (2, 2)]) for a in pair
    ]
    lf = pl.LazyFrame(
        {"k": [k for k, _ in rows], "a": [values[a] for _, a in rows]}, strict=False
    )
    query = lf.join(two_values(lf).select("k"), on="k", how="semi")
    assert_same(query, grouped=True)
    assert query.collect()["k"].unique().to_list() == [1]


def test_self_join_inequality_counting_projection() -> None:
    two = two_values(NARROW)
    counts = two.select(pl.col("k").count()).unique()
    flags = pl.QueryOptFlags(projection_pushdown=False)
    assert "__POLARS_SELF_JOIN_MIN" not in counts.explain(optimizations=flags)
    expected = counts.collect(optimizations=pl.QueryOptFlags.none())
    assert_frame_equal(counts.collect(optimizations=flags), expected)
    numbered = two.select(pl.col("k").cum_count().alias("n"))
    assert_same(
        KEYS.join(numbered, left_on="i", right_on="n", how="semi"), grouped=False
    )


def test_self_join_inequality_random_join_key() -> None:
    two = two_values(NARROW).select("k")
    drawn = pl.concat_list("k", pl.lit(2)).list.sample(1).list.first()
    assert not is_grouped(KEYS.join(two, left_on="k", right_on=drawn, how="semi"))
    nested = KEYS.join(two, on="k").join(KEYS, left_on=drawn, right_on="k")
    assert not is_grouped(nested.select("i").unique())


def test_self_join_inequality_float_keys() -> None:
    df = pl.LazyFrame({"k": [0.0, -0.0], "a": [1, 2]})
    assert_same(
        two_values(df).select(pl.col("k").cast(pl.String)).unique(), grouped=False
    )
    df = df.with_columns(pl.concat_list("k"))
    assert_same(
        KEYS.join(
            two_values(df).select("k"),
            left_on=pl.concat_list(pl.col("i").cast(pl.Float64)),
            right_on="k",
            how="semi",
        ),
        grouped=False,
    )


def test_self_join_inequality_extension_keys() -> None:
    k = pl.Series([0.0, -0.0]).ext.to(pl.Extension("zero", pl.Float64))
    two = two_values(pl.LazyFrame({"k": k, "a": [1, 2]}))
    query = two.select(pl.col("k").ext.storage().cast(pl.String)).unique()
    assert_same(query, grouped=False)


def test_self_join_inequality_sql() -> None:
    query = """
        WITH two AS (
          SELECT l.k FROM df l, df r WHERE l.k = r.k AND l.a <> r.a
        )
        SELECT i FROM keys
        WHERE k IN (SELECT k FROM two)
          AND k IN (SELECT keys.k FROM keys, two WHERE keys.k = two.k)
        ORDER BY i
    """
    lf = pl.SQLContext(df=NARROW, keys=KEYS).execute(query)
    assert is_grouped(lf)
    assert lf.collect()["i"].to_list() == [0, 1, 2]
