from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

ROW_GROUP_SIZE = 50
# Keys far apart, so that the key range is large.
STRIDE = 100_000


def _keys(layout: str, n: int = 1000) -> pl.Series:
    # Three rows per key, so keys span two row groups.
    keys = pl.Series("k", [i // 3 for i in range(n)])
    if layout == "sorted":
        return keys
    shuffled = [
        keys[i : i + ROW_GROUP_SIZE].sample(fraction=1.0, shuffle=True, seed=i)
        for i in range(0, n, ROW_GROUP_SIZE)
    ]
    if layout == "shuffled-row-groups":
        return pl.concat(shuffled)
    assert layout == "mixed"
    return pl.concat(
        keys[i : i + ROW_GROUP_SIZE] if i % 100 else shuffled[i // ROW_GROUP_SIZE]
        for i in range(0, n, ROW_GROUP_SIZE)
    )


def _write(path: Path, keys: pl.Series, files: int = 1) -> pl.LazyFrame:
    df = pl.DataFrame({"k": keys}).with_columns(
        v=pl.int_range(pl.len()),
        f=pl.int_range(pl.len()).cast(pl.Float64) / 7,
        s=pl.int_range(pl.len()).cast(pl.String),
        n=pl.when(pl.int_range(pl.len()) % 4 > 0).then(pl.int_range(pl.len())),
    )
    size = ROW_GROUP_SIZE * -(-df.height // (ROW_GROUP_SIZE * files))
    for i in range(files):
        df.slice(i * size, size).write_parquet(
            path / f"{i}.parquet", row_group_size=ROW_GROUP_SIZE
        )
    return pl.scan_parquet(path / "*.parquet")


def _is_clustered(q: pl.LazyFrame) -> bool:
    graph = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert graph is not None
    return "clustered-group-by" in graph


AGGS = [
    pl.len().alias("len"),
    pl.col("v").sum().alias("sum"),
    pl.col("n").count().alias("count"),
    pl.col("n").mean().alias("mean"),
    (pl.col("v") * 2 + 1).max().alias("max"),
    pl.col("f").min().alias("min"),
    pl.col("s").first().alias("first"),
    pl.col("s").last().alias("last"),
]


@pytest.mark.parametrize("layout", ["sorted", "shuffled-row-groups", "mixed"])
@pytest.mark.parametrize("files", [1, 3])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int32, pl.UInt64, pl.Date])
@pytest.mark.parametrize("morsel_size", [7, 100_000])
@pytest.mark.write_disk
def test_clustered_group_by(
    tmp_path: Path,
    plmonkeypatch: pytest.MonkeyPatch,
    layout: str,
    files: int,
    dtype: pl.DataType,
    morsel_size: int,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", str(morsel_size))
    lowest = 0 if dtype == pl.UInt64 else -100
    lf = _write(
        tmp_path, ((_keys(layout) + lowest) * (STRIDE // 10)).cast(dtype), files
    )
    for q in (
        lf.group_by("k").agg(AGGS),
        lf.filter(pl.col("v") % 5 != 0).group_by("k").agg(AGGS),
        lf.select("v", "n", "f", "s", key="k").group_by("key").agg(AGGS),
        lf.group_by(pl.col("k").alias("key")).agg(AGGS),
        # No aggregate needs the order of the rows.
        lf.group_by("k").agg(AGGS[:4]),
    ):
        assert _is_clustered(q)
        key = q.collect_schema().names()[0]
        assert_frame_equal(
            q.collect(engine="streaming").sort(key),
            q.collect(engine="in-memory").sort(key),
        )


@pytest.mark.write_disk
def test_clustered_group_by_key_over_many_row_groups(tmp_path: Path) -> None:
    keys = pl.Series([0] * 60 + [1] * 300 + [2] * 10 + [3] * 200 + [90] * 40)
    lf = _write(tmp_path, keys * STRIDE)
    q = lf.group_by("k").agg(pl.len(), pl.col("v").sum())
    assert _is_clustered(q)
    assert q.collect(engine="streaming").sort("k")["len"].to_list() == [
        60,
        300,
        10,
        200,
        40,
    ]


@pytest.mark.write_disk
def test_clustered_group_by_empty_after_filter(tmp_path: Path) -> None:
    lf = _write(tmp_path, _keys("sorted") * STRIDE)
    q = lf.filter(pl.col("s") == "no").group_by("k").agg(pl.len())
    assert q.collect(engine="streaming").shape == (0, 2)


@pytest.mark.write_disk
def test_group_by_is_not_clustered(tmp_path: Path) -> None:
    keys = _keys("sorted") * STRIDE
    lf = _write(tmp_path, keys)
    agg = pl.col("v").sum()
    by_k = lf.group_by("k")
    assert _is_clustered(by_k.agg(agg))
    # The groups are wanted in order, or they need more than a pass over the rows.
    assert not _is_clustered(lf.group_by("k", maintain_order=True).agg(agg))
    assert not _is_clustered(by_k.agg(pl.col("v").median()))
    assert not _is_clustered(lf.group_by("k", "s").agg(agg))
    assert not _is_clustered(lf.group_by(pl.col("k") % 1000).agg(agg))
    # The sort reorders the rows.
    assert not _is_clustered(lf.sort("s").group_by("k").agg(pl.first("v")))

    for name, other in {
        "overlapping": keys.sample(fraction=1.0, shuffle=True, seed=1),
        "descending": keys.reverse(),
        "nulls": pl.select(pl.when(keys != keys[7]).then(keys)).to_series(),
        "small-range": _keys("sorted"),
    }.items():
        path = tmp_path / name
        path.mkdir()
        q = _write(path, other).group_by("k").agg(agg)
        assert not _is_clustered(q), name
        assert_frame_equal(
            q.collect(engine="streaming").sort("k"),
            q.collect(engine="in-memory").sort("k"),
        )


@pytest.mark.write_disk
def test_clustered_group_by_files_in_another_order(tmp_path: Path) -> None:
    low, high = tmp_path / "low.parquet", tmp_path / "high.parquet"
    for path, start in ((low, 0), (high, 1000)):
        pl.DataFrame(
            {"k": [(start + i // 2) * STRIDE for i in range(100)]}
        ).write_parquet(path, row_group_size=ROW_GROUP_SIZE)
    ordered = pl.scan_parquet([low, high]).group_by("k").agg(pl.len())
    reverse = pl.scan_parquet([high, low]).group_by("k").agg(pl.len())
    assert _is_clustered(ordered)
    assert not _is_clustered(reverse)
    assert_frame_equal(
        ordered.collect(engine="streaming"),
        reverse.collect(engine="streaming"),
        check_row_order=False,
    )


@pytest.mark.write_disk
def test_clustered_group_by_dates(tmp_path: Path) -> None:
    lf = _write(
        tmp_path,
        pl.date_range(date(1, 1, 1), date(9999, 1, 1), eager=True).gather_every(3000),
    )
    q = lf.group_by("k").agg(pl.col("v").sum())
    assert _is_clustered(q)
    assert q.collect(engine="streaming").height == lf.select(pl.len()).collect().item()
