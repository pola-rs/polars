from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import EngineType


def test_implode_explode_over_22188() -> None:
    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "y": [2, 2, 2, 3, 3, 3, 4, 4, 4],
        }
    )
    result = df.select(
        (
            pl.col.x
            * (pl.lit(pl.Series([1, 1, 1])).implode().explode(empty_as_null=False))
        ).over(pl.col.y),
    )

    assert_series_equal(result.to_series(), df.get_column("x"))


def test_implode_in_over_22188() -> None:
    df = pl.DataFrame(
        {
            "x": [[1], [2], [3]],
            "y": [2, 3, 4],
        }
    ).select(pl.col.x.list.set_union(pl.lit(pl.Series([1])).implode()).over(pl.col.y))
    assert_series_equal(df.to_series(), pl.Series("x", [[1], [2, 1], [3, 1]]))


def test_over_no_partition_by() -> None:
    df = pl.DataFrame({"a": [1, 1, 2], "i": [2, 1, 3]})
    result = df.with_columns(b=pl.col("a").cum_sum().over(order_by="i"))
    expected = pl.DataFrame({"a": [1, 1, 2], "i": [2, 1, 3], "b": [2, 1, 4]})
    assert_frame_equal(result, expected)


def test_over_no_partition_by_no_over() -> None:
    df = pl.DataFrame({"a": [1, 1, 2], "i": [2, 1, 3]})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.with_columns(b=pl.col("a").cum_sum().over())


def test_over_explode_22770() -> None:
    df = pl.DataFrame({"x": [[1.0], [2.0]], "idx": [1, 2]})
    e = (
        pl.col("x")
        .list.explode(empty_as_null=False)
        .over("idx", mapping_strategy="join")
    )

    assert_frame_equal(
        df.select(pl.col("x").list.diff()),
        df.select(e.list.diff()),
    )


def test_over_replace_strict_22870() -> None:
    lookup = pl.DataFrame(
        {
            "cat": ["a", "b", "c"],
            "val": [102, 100, 101],
        }
    )

    # More rows than threads, so that a streaming morsel holds several rows.
    n = 500
    df = pl.DataFrame(
        {
            "cat": ["a", "b", "a", "a", "b"] * (n // 5),
            "data": range(n),
            "a": ["a", "b", "c", "d", "e"] + [f"x{i}" for i in range(5, n)],
            "b": [102, 100, 101, 109, 110] + list(range(5, n)),
        }
    )

    out = (
        df.lazy()
        .select(
            pl.col("cat")
            .replace_strict(lookup["cat"], lookup["val"], default=-1)
            .alias("val"),
            pl.col("cat")
            .replace_strict(lookup["cat"], lookup["val"], default=-1)
            .over("cat")
            .alias("val_over"),
        )
        .collect()
    )
    assert_series_equal(
        out.get_column("val"), out.get_column("val_over"), check_names=False
    )

    q = df.lazy().select(
        pl.col("cat").replace_strict(pl.col.a, pl.col.b, default=-1).alias("val"),
        pl.col("cat")
        .replace_strict(pl.col.a, pl.col.b, default=-1)
        .over("cat")
        .alias("val_over"),
    )
    with pytest.warns(DeprecationWarning, match="flat expression"):
        out = q.collect()
    assert_series_equal(
        out.get_column("val"), out.get_column("val_over"), check_names=False
    )


@pytest.mark.parametrize(
    "col",
    [
        [1, 2, 3],
        [[11, 12], [21], [31]],
    ],
)
def test_implode_explode_list_over_24616(col: list[Any]) -> None:
    df = pl.DataFrame({"x": col})
    q = df.lazy().select(pl.col.x.implode().explode(empty_as_null=False).over(1))
    q_base = df.lazy().select(pl.col.x.over(1))
    expected = df
    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(q_base.collect(), expected)

    df = pl.DataFrame({"g": [10, 10, 20], "x": col})
    q = df.lazy().with_columns(
        pl.col.x.implode().explode(empty_as_null=False).over("g")
    )
    q_base = df.lazy().with_columns(pl.col.x.over("g"))
    expected = df
    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(q_base.collect(), expected)


def test_first_last_over() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 1, 1, 2, 2, 2, 2],
            "b": pl.Series([1, 2, 3, None, None, 4, 5, 6], dtype=pl.Int32),
        }
    )

    result = df.select(pl.col("b").first().over("a"))
    expected = pl.DataFrame(
        {"b": pl.Series([1, 1, 1, 1, None, None, None, None], dtype=pl.Int32)}
    )
    assert_frame_equal(result, expected)

    result = df.select(pl.col("b").first(ignore_nulls=True).over("a"))
    expected = pl.DataFrame({"b": pl.Series([1, 1, 1, 1, 4, 4, 4, 4], dtype=pl.Int32)})
    assert_frame_equal(result, expected)

    result = df.select(pl.col("b").last().over("a"))
    expected = pl.DataFrame(
        {"b": pl.Series([None, None, None, None, 6, 6, 6, 6], dtype=pl.Int32)}
    )
    assert_frame_equal(result, expected)

    result = df.select(pl.col("b").last(ignore_nulls=True).over("a"))
    expected = pl.DataFrame({"b": pl.Series([3, 3, 3, 3, 6, 6, 6, 6], dtype=pl.Int32)})
    assert_frame_equal(result, expected)


def test_nulls_last_over_24989() -> None:
    lf = pl.LazyFrame(
        {"a": [1, 1, 2], "b": [4, 5, 6], "c": [None, 7, 8], "i": [1, None, 2]}
    )
    out = (
        lf.with_columns(
            pl.col("b", "c")
            .first()
            .over("a", order_by="i", nulls_last=True)
            .name.suffix("_first")
        )
        .sort("i")
        .collect()
    )
    expected = pl.DataFrame(
        {
            "a": [1, 1, 2],
            "b": [5, 4, 6],
            "c": [7, None, 8],
            "i": [None, 1, 2],
            "b_first": [4, 4, 6],
            "c_first": [None, None, 8],
        }
    )

    assert_frame_equal(out, expected)


def test_over_order_by_descending_nulls_agg_context() -> None:
    df = pl.DataFrame({"g": ["a", "a", "a"], "v": [1, 2, 3], "d": [1, None, 2]})
    expr = pl.col("v").cum_sum().over("g", order_by="d", descending=True)

    result = df.group_by("g", maintain_order=True).agg(expr.alias("v"))

    assert result["v"][0].to_list() == [6, 2, 5]


def test_count_over_aggregated_list_respects_inner_nulls_27031() -> None:
    df = pl.DataFrame({"g": [1, 1, 1], "x": [1, 2, None]})

    result = df.with_columns(
        pl.col("x").cum_sum().count().over("g").alias("x_count"),
    )

    assert result.get_column("x_count").to_list() == [2, 2, 2]


def test_over_empty_order_by_27067() -> None:
    # Empty order_by with no partition_by should raise, not panic.
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.select(x=1).select(pl.col.x.over(order_by=[]))

    # Empty order_by with partition_by should work (order_by is ignored).
    df = pl.DataFrame({"a": [1, 2, 3], "g": ["x", "x", "y"]})
    result = df.select(pl.col("a").sum().over("g", order_by=[]))
    expected = df.select(pl.col("a").sum().over("g"))
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "expr",
    [
        pl.col.a,
        pl.col.a.reverse(),
        pl.lit(1),
        pl.lit("f"),
        pl.lit([1]),
        pl.col.a.mean(),
        pl.col.s.first(),
        pl.col.a.implode(),
    ],
)
def test_over_duplicate_name_27443(expr: pl.Expr) -> None:
    df = pl.DataFrame(
        {
            "g": [10, 10, 20],
            "a": [1, 2, 3],
            "s": ["a", "b", "c"],
        }
    )
    out = df.select(expr.over(pl.col.g, pl.col.g))
    expected = df.select(expr.over(pl.col.g))
    assert_frame_equal(out, expected)


def test_nested_over_row_mapping_28712() -> None:
    df = pl.DataFrame(
        {"g": ["a", "b", "c", "d", "e", "f", "g"], "a": [1, 2, 3, 4, 5, 6, 7]}
    )

    result = df.with_columns(pl.col("a").over("g").over("g"))

    assert_frame_equal(result, df)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_over_multi_key_order_by_directions(engine: EngineType) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 1, 2], "b": [1, 1, 2, 2]})
    row_number = pl.int_range(1, pl.len() + 1)
    q = lf.select(
        row_number.over(order_by=["a", "b"]).alias("asc"),
        row_number.over(order_by=["a", "b"], descending=True).alias("desc"),
    )
    expected = pl.DataFrame({"asc": [1, 3, 2, 4], "desc": [4, 2, 3, 1]})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("n_rows", [0, 2])
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (pl.lit(1).over(order_by="o"), pl.Series("a", [1, 1], pl.Int32)),
        (pl.lit(1.5).over("g", order_by="o"), pl.Series("a", [1.5, 1.5])),
        (
            pl.lit(1).cum_max().over("g", order_by="o"),
            pl.Series("a", [1, 1], pl.Int32),
        ),
    ],
)
def test_over_literal_dtype(
    engine: EngineType, n_rows: int, expr: pl.Expr, expected: pl.Series
) -> None:
    lf = pl.LazyFrame({"g": [1, 1], "o": [2, 1]}).head(n_rows)
    assert_frame_equal(
        lf.select(a=expr).collect(engine=engine), expected.head(n_rows).to_frame()
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_over_per_row_with_per_group_scalar(engine: EngineType) -> None:
    lf = pl.LazyFrame(
        {"g": [1, 2, 1, 2, 1], "o": [3, 1, 2, 2, 1], "x": [1.0, 4.0, 2.0, None, 6.0]}
    )
    x = pl.col.x
    q = lf.select(
        sub=(x - x.mean()).over("g"),
        ordered=(x - x.first()).over("g", order_by="o"),
        fill_null=x.fill_null(x.mean()).over("g"),
        join=(x - x.mean()).over("g", mapping_strategy="join"),
        fill_null_join=x.fill_null(x.mean()).over("g", mapping_strategy="join"),
        when_join=pl.when(x > x.mean())
        .then(x)
        .otherwise(x.mean())
        .over("g", mapping_strategy="join"),
    )
    expected = pl.DataFrame(
        {
            "sub": [-2.0, 0.0, -1.0, None, 3.0],
            "ordered": [-5.0, 0.0, -4.0, None, 0.0],
            "fill_null": [1.0, 4.0, 2.0, 4.0, 6.0],
            "join": [[-2.0, -1.0, 3.0], [0.0, None]] * 2 + [[-2.0, -1.0, 3.0]],
            "fill_null_join": [[1.0, 2.0, 6.0], [4.0, 4.0]] * 2 + [[1.0, 2.0, 6.0]],
            "when_join": [[3.0, 3.0, 6.0], [4.0, 4.0]] * 2 + [[3.0, 3.0, 6.0]],
        }
    )
    assert_frame_equal(q.collect(engine=engine), expected)

    q = lf.sort("g").select((x - x.mean()).over("g", mapping_strategy="explode"))
    expected = pl.DataFrame({"x": [-2.0, -1.0, 3.0, 0.0, None]})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_over_object_with_per_group_scalar(engine: EngineType) -> None:
    # Object values can be neither rechunked nor rebuilt into lists from their inner
    # values, so they keep the per-group loop.
    df = pl.DataFrame(
        {
            "g": [1, 2, 1, 2, 1, 2],
            "v": pl.Series(["a", "b", None, "d", "e", None], dtype=pl.Object),
        }
    )
    lf = pl.concat([df, df], rechunk=False).lazy()
    v = pl.col.v
    lit = pl.lit(pl.Series(["z"], dtype=pl.Object))
    q = lf.select(
        shift=v.shift(1).fill_null(v.first()).over("g"),
        flat=v.fill_null(v.first()).over("g"),
        lit=pl.coalesce(v, v.first(), lit).over("g"),
    )
    out = q.collect(engine=engine)
    shift = ["a", "b", "a", "b", "a", "d", "e", "b", "a", "b", "a", "d"]
    assert out["shift"].to_list() == shift
    assert out["flat"].to_list() == ["a", "b", "a", "d", "e", "b"] * 2
    assert out["lit"].to_list() == ["a", "b", "a", "d", "e", "b"] * 2

    q = lf.select((lit == v.first()).over("g"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="comparison"):
        q.collect(engine=engine)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_agg_after_scalar_over(engine: EngineType) -> None:
    # Inside an aggregation, `max().over("g")` computes one value per partition, and
    # each row of a partition gets the index of that value. A group can then hold more
    # indices than the column has values.
    lf = pl.LazyFrame(
        {
            "g": [1, 1, 1, 1, 1, 2],
            "h": [0] * 6,
            "k": range(6),
            "b": [1.0, 2, 3, 4, 5, 6],
        }
    )
    b_max = pl.col.b.max().over("g")

    q = lf.select(o=pl.lit(2).over("g").sum().over("g"))
    assert q.collect(engine=engine)["o"].to_list() == [10, 10, 10, 10, 10, 2]

    q = lf.select(o=b_max.std().over("g"))
    assert q.collect(engine=engine)["o"].to_list() == [0.0, 0.0, 0.0, 0.0, 0.0, None]

    q = lf.group_by("h").agg(o=b_max.sum())
    assert q.collect(engine=engine)["o"].to_list() == [31.0]

    q = lf.select(o=b_max.sum().rolling(index_column="k", period="3i"))
    assert q.collect(engine=engine)["o"].to_list() == [1.0, 4.0, 9.0, 12.0, 15.0, 16.0]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_agg_kernels_after_scalar_over(engine: EngineType) -> None:
    # One aggregation per kernel family. The window column holds one value per
    # partition, 4 in all, and the group `h == 0` holds 5 indices.
    lf = pl.LazyFrame(
        {"h": [0, 0, 0, 0, 0, 1], "g": [1, 2, 3, 3, 3, 4], "x": [1, 5, 2, 3, 4, 7]}
    )
    w = pl.col.x.max().over("g")  # [1, 5, 4, 4, 4] and [7]
    f = w.cast(pl.Float64)
    s = w.cast(pl.String)
    q = lf.group_by("h", maintain_order=True).agg(
        sum=w.sum(),
        min=w.min(),
        max=w.max(),
        mean=w.mean(),
        var=w.var(),
        bit_or=w.bitwise_or(),
        f_mean=f.mean(),
        f_std=f.std(),
        nan_min=f.nan_min(),
        nan_max=f.nan_max(),
        b_min=(w > 3).min(),
        b_max=(w > 3).max(),
        b_sum=(w > 3).sum(),
        s_min=s.min(),
        s_max=s.max(),
        s_arg_min=s.arg_min(),
        s_arg_max=s.arg_max(),
    )
    idx = pl.get_index_type()
    expected = pl.DataFrame(
        {
            "h": [0, 1],
            "sum": [18, 7],
            "min": [1, 7],
            "max": [5, 7],
            "mean": [3.6, 7.0],
            "var": [2.3, None],
            "bit_or": [5, 7],
            "f_mean": [3.6, 7.0],
            "f_std": [2.3**0.5, None],
            "nan_min": [1.0, 7.0],
            "nan_max": [5.0, 7.0],
            "b_min": [False, True],
            "b_max": [True, True],
            "b_sum": pl.Series([4, 1], dtype=idx),
            "s_min": ["1", "7"],
            "s_max": ["5", "7"],
            "s_arg_min": pl.Series([0, 0], dtype=idx),
            "s_arg_max": pl.Series([1, 0], dtype=idx),
        }
    )
    assert_frame_equal(q.collect(engine=engine), expected)


def test_over_elementwise_of_aggregates_31762() -> None:
    lf = pl.LazyFrame(
        {
            "g": [1, None, 1, 2, None, 1],
            "x": [1, 2, 3, None, 5, 1],
            "y": [1, 5, 5, 1, 2, 3],
            "s": ["a", "b", "c", None, "d", "a"],
        }
    )
    x = pl.col("x")
    y = pl.col("y")
    s = pl.col("s")
    imploded = x.implode(maintain_order=False)

    q = lf.select(
        list_sum=imploded.list.sum().over("g"),
        list_len=imploded.list.len().over("g"),
        two_aggs=(imploded.list.sum() + y.max() + 1).over("g"),
        concat=(s.max() + s.min()).over("g"),
        list=imploded.over("g").list.sort(),
    )
    expected = pl.DataFrame(
        {
            "list_sum": [5, 7, 5, 0, 7, 5],
            "list_len": [3, 2, 3, 1, 2, 3],
            "two_aggs": [11, 13, 11, 2, 13, 11],
            "concat": ["ca", "db", "ca", None, "db", "ca"],
            "list": [[1, 1, 3], [2, 5], [1, 1, 3], [None], [2, 5], [1, 1, 3]],
        },
        schema_overrides={"list_len": pl.get_index_type()},
    )
    assert_frame_equal(q.collect(), expected)

    # The sum keeps the windows in the select, instead of in a window node.
    q = lf.select(
        list_mixed=(x - imploded.list.sum()).over("g").sum(),
        is_in=y.is_in(imploded).over("g").sum(),
        spread=(y * (x.max() - x.min())).over("g").sum(),
        ternary=pl.when(y > 1)
        .then(imploded.list.sum())
        .otherwise(x.max() + 1)
        .over("g")
        .sum(),
        with_fields=pl.struct(y)
        .struct.with_fields(c=imploded.list.sum())
        .over("g")
        .struct.field("c")
        .sum(),
    )
    expected = pl.DataFrame(
        {
            "list_mixed": [-17],
            "is_in": [4],
            "spread": [39],
            "ternary": [28],
            "with_fields": [29],
        },
        schema_overrides={"is_in": pl.get_index_type()},
    )
    assert_frame_equal(q.collect(), expected)


def test_over_elementwise_of_aggregate_and_signed_zero_key_31762() -> None:
    lf = pl.LazyFrame({"g": [0.0, -0.0], "x": [1, 2]})
    q = lf.select((pl.col("x").sum() / pl.col("g")).over("g").reverse())
    expected = pl.DataFrame({"x": [float("-inf"), float("inf")]})
    assert_frame_equal(q.collect(), expected)
