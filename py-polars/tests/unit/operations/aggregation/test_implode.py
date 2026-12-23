from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.conftest import PlMonkeyPatch


def test_implode_22192_22191() -> None:
    df = pl.DataFrame({"x": [5, 6, 7, 8, 9], "g": [1, 2, 3, 3, 3]})
    assert df.group_by("g").agg(pl.col.x.implode()).sort("x").to_dict(
        as_series=False
    ) == {"g": [1, 2, 3], "x": [[5], [6], [7, 8, 9]]}
    assert df.select(pl.col.x.implode().over("g")).to_dict(as_series=False) == {
        "x": [[5], [6], [7, 8, 9], [7, 8, 9], [7, 8, 9]]
    }


def test_implode_agg_lit() -> None:
    assert_frame_equal(
        pl.DataFrame()
        .group_by(pl.lit(1, pl.Int64))
        .agg(x=pl.lit([3]).list.set_union(pl.lit(1).implode())),
        pl.DataFrame({"literal": [1], "x": [[3, 1]]}),
    )


def test_implode_explode_agg() -> None:
    assert_frame_equal(
        pl.DataFrame({"a": [1, 2]})
        .group_by(pl.lit(1, pl.Int64))
        .agg(pl.col.a.implode().explode(empty_as_null=False).sum()),
        pl.DataFrame({"literal": [1], "a": [3]}),
    )


def test_implode_unordered() -> None:
    df = pl.DataFrame({"x": [5, 6, 7, 8, 9], "g": [1, 2, 3, 3, 3]})
    out = (
        df.group_by("g")
        .agg(pl.col.x.implode(maintain_order=False))
        .sort("g")
        .to_dict(as_series=False)
    )
    out["x"] = [sorted(v) for v in out["x"]]
    assert out == {"g": [1, 2, 3], "x": [[5], [6], [7, 8, 9]]}

    df = pl.DataFrame({"x": [1, 2, 5], "y": [3, 4, 3]})
    out = (
        df.group_by("y")
        .agg(pl.struct(pl.col.x, pl.col.y).implode(maintain_order=False))
        .sort("y")
        .to_dict(as_series=False)
    )
    out["x"] = [sorted(list(d.items()) for d in v) for v in out["x"]]
    assert out == {
        "y": [3, 4],
        "x": [[[("x", 1), ("y", 3)], [("x", 5), ("y", 3)]], [[("x", 2), ("y", 4)]]],
    }


def test_implode_and_list_sort_aggregated_27252() -> None:
    df = pl.DataFrame(
        {"a": [1, 1, 1, 2, 2, 2, 3, 3, 3], "b": [1, 2, 1, 3, 1, 2, 3, 3, 1]}
    )

    q = (
        df.lazy()
        .group_by("a")
        .agg(pl.col.b.implode().list.unique(maintain_order=True).sort())
    )

    expected = pl.DataFrame({"a": [1, 2, 3], "b": [[1, 2], [3, 1, 2], [3, 1]]})
    assert_frame_equal(q.collect(), expected, check_row_order=False)


@pytest.mark.parametrize("num_groups", [1, 7, 1000, 3000])
@pytest.mark.parametrize(
    "to_values",
    [
        lambda i: i,
        lambda i: pl.when(i % 3 != 0).then(i),
        lambda i: i % 2 == 0,
        lambda i: pl.when(i % 5 != 0).then(pl.format("a long string value {}", i)),
        lambda i: i.cast(pl.String).cast(pl.Binary),
        lambda i: (i % 11).cast(pl.String).cast(pl.Categorical),
        lambda i: i.cast(pl.Decimal(20, 2)),
        lambda i: i.cast(pl.Datetime("ms", "UTC")),
        lambda i: pl.struct(x=i, y=i.cast(pl.Date)),
        lambda i: pl.concat_list(i.cast(pl.Date), pl.lit(None, pl.Date)),
        lambda i: pl.concat_arr(i, i + 1),
        lambda _: pl.lit(None),
    ],
)
def test_group_by_implode_ordered(
    num_groups: int,
    to_values: Callable[[pl.Expr], pl.Expr],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # Small morsels and a small hot table, so that groups are evicted and come back.
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "16")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "16")

    n = 3000
    df = pl.select(i=pl.int_range(n)).select(
        g=pl.col.i * 7919 % num_groups, v=to_values(pl.col.i)
    )
    rows: list[list[int]] = [[] for _ in range(num_groups)]
    for i, g in enumerate(df["g"]):
        rows[g].append(i)
    expected = pl.DataFrame(
        {
            "g": range(num_groups),
            "v": pl.Series(
                [df["v"].gather(r) for r in rows], dtype=pl.List(df["v"].dtype)
            ),
        }
    )

    out = df.lazy().group_by("g").agg("v").collect()
    assert_frame_equal(out, expected, check_row_order=False)


def test_group_by_implode_ordered_filter() -> None:
    lf = pl.LazyFrame({"g": [1, 2, 1, 3, 2, 1], "x": [6, 5, 4, 3, 2, 1]})
    out = (
        lf.group_by("g")
        .agg(
            a=pl.col.x.implode(),
            b=pl.col.x.filter(pl.col.x > 3),
            c=pl.col.x + 1,
            d=pl.col.x.implode().list.first(),
            e=pl.col.x.sum(),
        )
        .collect()
    )
    expected = pl.DataFrame(
        {
            "g": [1, 2, 3],
            "a": [[6, 4, 1], [5, 2], [3]],
            "b": [[6, 4], [5], []],
            "c": [[7, 5, 2], [6, 3], [4]],
            "d": [6, 5, 3],
            "e": [11, 7, 3],
        }
    )
    assert_frame_equal(out, expected, check_row_order=False)


def test_group_by_implode_ordered_empty() -> None:
    lf = pl.LazyFrame(schema={"g": pl.Int64, "x": pl.Date})
    out = lf.group_by("g").agg("x").collect()
    expected = pl.DataFrame(schema={"g": pl.Int64, "x": pl.List(pl.Date)})
    assert_frame_equal(out, expected)
