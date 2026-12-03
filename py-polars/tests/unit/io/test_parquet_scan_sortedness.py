"""The order a scan of a single Parquet file takes from the footer."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch

KEY = b"polars:sortedness"


def physical_plan(lf: pl.LazyFrame) -> str:
    dot = lf.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    return dot


def uses_parted_unique(lf: pl.LazyFrame) -> bool:
    return "parted-unique" in physical_plan(lf)


def check_unique_matches_hash(path: Path, keys: list[str], *, parted: bool) -> None:
    lf = pl.scan_parquet(path).unique(keys, keep="any", maintain_order=False)
    assert uses_parted_unique(lf) == parted
    # Whichever path: the rows kept per key may differ, so compare the keys. Compared as
    # rows: the reader flags a column from `sorting_columns` whether or not they are
    # true, and a wrong flag would make `sort` skip its work.
    expected = sorted(pl.read_parquet(path).select(keys).unique().rows(), key=repr)
    for engine in ("streaming", "in-memory"):
        got = lf.select(keys).collect(engine=engine)  # type: ignore[arg-type]
        assert sorted(got.rows(), key=repr) == expected


@pytest.fixture
def sorted_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "k": [1, 1, 2, 2, 2, 3, 4, 4, 5, 6],
            "v": [3, 1, 2, 9, 5, 4, 7, 8, 1, 0],
        }
    )


def test_polars_written_file_gives_parted_unique(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    check_unique_matches_hash(path, ["k"], parted=True)
    # Not sorted on `v`.
    check_unique_matches_hash(path, ["v"], parted=False)


def test_unique_on_unsorted_file_takes_the_hash_path(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    path = tmp_path / "f.parquet"
    sorted_df.reverse().sort("v").write_parquet(path, row_group_size=3)
    check_unique_matches_hash(path, ["k"], parted=False)


def test_unique_none_on_sorted_file_falls_back_to_the_sorted_group_by(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    # keep="none" has no parted unique: it lowers to a group_by, which takes inferred
    # facts.
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    q = pl.scan_parquet(path).unique("k", keep="none", maintain_order=True)
    assert "sorted-group-by" in physical_plan(q)
    expected = pl.read_parquet(path).unique("k", keep="none", maintain_order=True)
    for engine in ("streaming", "in-memory"):
        assert_frame_equal(q.collect(engine=engine), expected)  # type: ignore[arg-type]

    other = pl.scan_parquet(path).unique("v", keep="none", maintain_order=True)
    assert "sorted-group-by" not in physical_plan(other)


def test_group_by_on_sorted_file_takes_the_sorted_path(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    # The sorted group_by is fast, so it takes inferred facts too: no hint needed.
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    q = (
        pl.scan_parquet(path)
        .group_by("k")
        .agg(pl.col("v").sum(), pl.col("v").max().alias("m"))
    )
    assert "sorted-group-by" in physical_plan(q)
    expected = (
        pl.read_parquet(path)
        .group_by("k")
        .agg(pl.col("v").sum(), pl.col("v").max().alias("m"))
    )
    for engine in ("streaming", "in-memory"):
        assert_frame_equal(
            q.collect(engine=engine),  # type: ignore[arg-type]
            expected,
            check_row_order=False,
        )

    # Not sorted on `v`: the hash path.
    other = pl.scan_parquet(path).group_by("v").agg(pl.col("k").sum())
    assert "sorted-group-by" not in physical_plan(other)
    assert_frame_equal(
        other.collect(engine="streaming"),
        other.collect(engine="in-memory"),
        check_row_order=False,
    )


def write_pyarrow(
    path: Path,
    df: pl.DataFrame,
    sorting: list[tuple[str, bool]],
    *,
    row_group_size: int = 3,
    metadata: dict[bytes, bytes] | None = None,
) -> None:
    table = df.to_arrow()
    if metadata:
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), **metadata}
        )
    pq.write_table(
        table,
        path,
        row_group_size=row_group_size,
        sorting_columns=[
            pq.SortingColumn(table.schema.get_field_index(c), descending=d)
            for c, d in sorting
        ],
    )


def test_pyarrow_sorting_columns_with_ascending_statistics(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    path = tmp_path / "f.parquet"
    write_pyarrow(path, sorted_df.sort("k"), [("k", False)])
    check_unique_matches_hash(path, ["k"], parted=True)


def test_pyarrow_descending_and_string_keys(tmp_path: Path) -> None:
    df = pl.DataFrame({"s": ["d", "d", "c", "b", "b", "a"], "v": range(6)})
    path = tmp_path / "f.parquet"
    write_pyarrow(path, df, [("s", True)], row_group_size=2)
    check_unique_matches_hash(path, ["s"], parted=True)


def test_pyarrow_several_sorting_columns_up_to_the_first_overlap(
    tmp_path: Path,
) -> None:
    # (a, b) is sorted; `a` has a tie across the row group boundary (a=2), `b` rises
    # over it.
    df = pl.DataFrame(
        {"a": [1, 1, 2, 2, 2, 3], "b": [1, 2, 3, 4, 5, 6], "c": [0, 1, 2, 3, 4, 5]}
    )
    path = tmp_path / "f.parquet"
    write_pyarrow(path, df, [("a", False), ("b", False)], row_group_size=3)
    check_unique_matches_hash(path, ["a", "b"], parted=True)

    # `b` falls over the tie: only `a` is sorted over the file.
    df = df.with_columns(b=pl.Series([1, 2, 5, 3, 4, 6]))
    path = tmp_path / "g.parquet"
    write_pyarrow(path, df, [("a", False), ("b", False)], row_group_size=3)
    check_unique_matches_hash(path, ["a"], parted=True)
    # The pair is not claimed: the statistics of `b` overlap over the tie.
    lf = pl.scan_parquet(path).unique(["a", "b"], keep="any", maintain_order=False)
    assert not uses_parted_unique(lf)


def test_overlapping_row_groups_give_no_fact(tmp_path: Path) -> None:
    # Each row group is sorted, as `sorting_columns` says, but the file is not.
    df = pl.DataFrame({"k": [1, 2, 3, 2, 3, 4], "v": range(6)})
    path = tmp_path / "f.parquet"
    write_pyarrow(path, df, [("k", False)], row_group_size=3)
    check_unique_matches_hash(path, ["k"], parted=False)

    # The row groups ordered against the direction.
    df = pl.DataFrame({"k": [1, 2, 3, 4, 5, 6], "v": range(6)})
    path = tmp_path / "g.parquet"
    write_pyarrow(path, df, [("k", True)], row_group_size=3)
    check_unique_matches_hash(path, ["k"], parted=False)


def test_statistics_without_sorting_columns_give_no_fact(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    # Row-group statistics alone don't order the rows inside a row group.
    path = tmp_path / "plain.parquet"
    pq.write_table(sorted_df.sort("k").to_arrow(), path, row_group_size=3)
    check_unique_matches_hash(path, ["k"], parted=False)


def test_nulls_in_the_sort_column(tmp_path: Path) -> None:
    # Nulls last over the file: fine. Nulls in a later row group than values, with nulls
    # first: not sorted.
    df = pl.DataFrame({"k": [1, 2, 3, 3, None, None], "v": range(6)})
    path = tmp_path / "f.parquet"
    write_pyarrow(path, df, [("k", False)], row_group_size=3)
    check_unique_matches_hash(path, ["k"], parted=True)

    path = tmp_path / "g.parquet"
    sorting = [pq.SortingColumn(0, descending=False, nulls_first=True)]
    pq.write_table(df.to_arrow(), path, row_group_size=3, sorting_columns=sorting)
    check_unique_matches_hash(path, ["k"], parted=False)


@pytest.mark.parametrize(
    ("nulls_first", "a", "b"),
    [
        (True, [None, None, None, 1], [1, 5, 1, 0]),
        (False, [1, None, None, None], [0, 1, 0, 5]),
    ],
)
def test_null_run_over_several_row_groups_claims_the_first_column_only(
    tmp_path: Path, nulls_first: bool, a: list[int | None], b: list[int]
) -> None:
    # Each row group is sorted by (a, b), but the nulls of `a` run over a row group
    # boundary, where `b` falls: the file is not sorted by (a, b).
    df = pl.DataFrame({"a": a, "b": b}, schema={"a": pl.Int64, "b": pl.Int64})
    path = tmp_path / "f.parquet"
    sorting = [
        pq.SortingColumn(0, descending=False, nulls_first=nulls_first),
        pq.SortingColumn(1),
    ]
    pq.write_table(df.to_arrow(), path, row_group_size=2, sorting_columns=sorting)
    lf = pl.scan_parquet(path)
    expected = pl.read_parquet(path).sort(["a", "b"], nulls_last=not nulls_first)
    for engine in ("streaming", "in-memory"):
        got = lf.sort(["a", "b"], nulls_last=not nulls_first).collect(engine=engine)  # type: ignore[arg-type]
        assert_frame_equal(got, expected)
    unique = lf.unique(["a", "b"], keep="any", maintain_order=False)
    assert unique.collect(engine="streaming").height == df.unique().height


def test_inferred_facts_are_not_written_to_a_polars_file(tmp_path: Path) -> None:
    df = pl.DataFrame({"k": [1, 1, 2, 2, 3, 3], "v": [5, 4, 3, 2, 1, 0]})
    src = tmp_path / "src.parquet"
    write_pyarrow(src, df, [("k", False)], row_group_size=2)
    check_unique_matches_hash(src, ["k"], parted=True)

    def written(**kwargs: Any) -> list[str]:
        dst = tmp_path / "dst.parquet"
        pl.scan_parquet(src).sink_parquet(dst, **kwargs)
        entry = pq.ParquetFile(dst).metadata.metadata.get(KEY, b"{}")
        return [c["column"] for c in json.loads(entry).get("sorted", [])]

    # The fact of the foreign file is not passed on: Polars trusts its own entry.
    assert written(detect_sorting=False) == []
    # What the data shows is still written.
    assert written()[:1] == ["k"]


def test_enum_column_is_not_ordered_by_its_statistics(tmp_path: Path) -> None:
    # The values ascend as bytes (what the statistics compare) but descend as the Enum.
    enum = pl.Enum(["z", "y", "x"])
    df = pl.DataFrame({"s": pl.Series(["x", "x", "y", "y", "z", "z"], dtype=enum)})
    path = tmp_path / "f.parquet"
    pq.write_table(
        df.to_arrow(),
        path,
        row_group_size=2,
        sorting_columns=[pq.SortingColumn(0)],
    )
    lf = pl.scan_parquet(path)
    assert lf.collect_schema()["s"] == enum
    # `sorting_columns` say nulls last.
    assert "SORT BY" in lf.sort("s", nulls_last=True).explain()
    assert_frame_equal(
        lf.sort("s", nulls_last=True).collect(engine="streaming"),
        pl.read_parquet(path).sort("s", nulls_last=True),
    )
    # A String column of the same file keeps its fact.
    path = tmp_path / "g.parquet"
    pq.write_table(
        df.cast(pl.String).to_arrow(),
        path,
        row_group_size=2,
        sorting_columns=[pq.SortingColumn(0)],
    )
    lf = pl.scan_parquet(path).sort("s", nulls_last=True)
    assert "SORT BY" not in lf.explain()


def test_scan_with_a_schema_has_no_facts(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # The `polars:sortedness` entry doesn't say which dtype it was written for, so a
    # read under another one (a downcast of the first key merges its runs, and the
    # second key is then not sorted within them) must not use it. A scan given a
    # `schema` reads no footer when planning.
    eps = 1e-10
    a = [1.0, 1.0, 1.0 + eps, 1.0 + eps, 2.0]
    df = pl.DataFrame({"a": a, "b": [1, 2, 1, 2, 0]})
    path = tmp_path / "f.parquet"
    df.lazy().sort("a", "b").sink_parquet(path, row_group_size=2)
    assert KEY in pq.ParquetFile(path).metadata.metadata
    assert uses_parted_unique(pl.scan_parquet(path).unique(["a", "b"]))

    lf = pl.scan_parquet(
        path,
        schema={"a": pl.Float32, "b": pl.Int64},
        cast_options=pl.ScanCastOptions(float_cast="downcast"),
    )
    assert not uses_parted_unique(lf.unique(["a", "b"], maintain_order=False))
    assert "SORT" in lf.sort("a", "b").explain()
    expected = lf.collect().sort("a", "b")
    for engine in ("streaming", "in-memory"):
        got = lf.sort("a", "b").collect(engine=engine)  # type: ignore[arg-type]
        assert_frame_equal(got, expected)
        unique = lf.unique(["a", "b"], maintain_order=False)
        got = unique.collect(engine=engine)  # type: ignore[arg-type]
        assert got.height == expected.unique().height

    # Also when planning reads the footer despite the schema.
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_RESOLVE_METADATA_LEVEL", "full")
        lf = pl.scan_parquet(
            path,
            schema={"a": pl.Float32, "b": pl.Int64},
            cast_options=pl.ScanCastOptions(float_cast="downcast"),
            _resolve_heavy_sources=2,
            _source_sizes=[path.stat().st_size],
        )
        assert not uses_parted_unique(lf.unique(["a", "b"], maintain_order=False))
        assert "SORT" in lf.sort("a", "b").explain()
        expected = lf.collect().sort("a", "b")
        for engine in ("streaming", "in-memory"):
            got = lf.sort("a", "b").collect(engine=engine)  # type: ignore[arg-type]
            assert_frame_equal(got, expected)
            unique = lf.unique(["a", "b"], maintain_order=False)
            got = unique.collect(engine=engine)  # type: ignore[arg-type]
            assert got.height == expected.unique().height
        # A key read as the file has it keeps its facts.
        same = pl.scan_parquet(
            path,
            schema={"a": pl.Float64, "b": pl.Int64},
            _resolve_heavy_sources=2,
            _source_sizes=[path.stat().st_size],
        )
        assert uses_parted_unique(same.unique(["a", "b"], maintain_order=False))


def foreign_copy(
    src: Path, dst: Path, df: pl.DataFrame, *, row_group_size: int
) -> None:
    """A file of another tool: Polars metadata copied over, the data not sorted."""
    entry = pq.ParquetFile(src).metadata.metadata[KEY]
    table = df.to_arrow()
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), KEY: entry})
    pq.write_table(table, dst, row_group_size=row_group_size)


def test_polars_entry_copied_into_a_foreign_file_is_ignored(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.parquet"
    sink_lexicographic(src)
    # Another tool wrote the file (`created_by` is not Polars) with as many rows, and
    # kept the metadata of the file it read; its data is in another order.
    dst = tmp_path / "dst.parquet"
    df = pl.read_parquet(src).sort("v")
    foreign_copy(src, dst, df, row_group_size=3)
    assert KEY in pq.ParquetFile(dst).metadata.metadata
    assert "Polars" not in pq.ParquetFile(dst).metadata.created_by
    check_unique_matches_hash(dst, ["k"], parted=False)
    check_unique_matches_hash(dst, ["k", "v"], parted=False)


def sink_lexicographic(path: Path) -> None:
    df = pl.DataFrame(
        {
            "k": [1, 1, 2, 2, 2, 3, 3, 4, 4, 5],
            "v": [2, 5, 1, 3, 4, 2, 6, 1, 9, 0],
        }
    )
    df.lazy().sort("k", "v").sink_parquet(path, row_group_size=3)


def test_polars_entry_gives_the_full_order(tmp_path: Path) -> None:
    path = tmp_path / "f.parquet"
    sink_lexicographic(path)
    # `sorting_columns` only state the first column: the pair comes from the entry.
    check_unique_matches_hash(path, ["k", "v"], parted=True)


def test_polars_entry_with_the_wrong_row_count_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "f.parquet"
    sink_lexicographic(path)
    value = pq.ParquetFile(path).metadata.metadata[KEY]
    # Same length, so the footer stays valid: the entry now claims another row count.
    stale = value.replace(b'"rows":10', b'"rows":11')
    assert stale != value
    assert len(stale) == len(value)
    raw = path.read_bytes()
    assert value in raw
    patched = tmp_path / "patched.parquet"
    patched.write_bytes(raw.replace(value, stale))
    assert json.loads(pq.ParquetFile(patched).metadata.metadata[KEY])["rows"] == 11
    assert "Polars" in pq.ParquetFile(patched).metadata.created_by
    # What is left is the first column, from `sorting_columns` and the statistics.
    check_unique_matches_hash(patched, ["k", "v"], parted=False)
    check_unique_matches_hash(patched, ["k"], parted=True)


def test_scan_with_several_files_gives_no_fact(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    paths = []
    for i, part in enumerate((sorted_df.sort("k"), sorted_df.sort("k"))):
        path = tmp_path / f"{i}.parquet"
        part.write_parquet(path, row_group_size=3)
        paths.append(path)
    lf = pl.scan_parquet(paths).unique(["k"], keep="any", maintain_order=False)
    assert not uses_parted_unique(lf)


def test_unique_over_filtered_and_projected_scan(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    lf = (
        pl.scan_parquet(path)
        .filter(pl.col("v") > 0)
        .select("k")
        .unique(keep="any", maintain_order=False)
    )
    assert uses_parted_unique(lf)
    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_stable_unique_keeps_the_order(tmp_path: Path, sorted_df: pl.DataFrame) -> None:
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    lf = pl.scan_parquet(path).unique(["k"], keep="first", maintain_order=True)
    assert_frame_equal(
        lf.collect(engine="streaming"),
        pl.read_parquet(path).unique(["k"], keep="first", maintain_order=True),
    )


def reader_maintain_order(
    lf: pl.LazyFrame, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> set[str]:
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        lf.collect(engine="streaming")
        capture = capfd.readouterr().err
    lines = [
        x
        for x in capture.splitlines()
        if x.startswith("[ParquetFileReader]") and "maintain_order:" in x
    ]
    assert lines
    return {x.split("maintain_order:")[1].split()[0].strip(",") for x in lines}


def test_scan_order_is_pinned_only_for_a_consumer_of_its_facts(
    tmp_path: Path,
    sorted_df: pl.DataFrame,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sorted_path = tmp_path / "sorted.parquet"
    sorted_df.sort("k").write_parquet(sorted_path, row_group_size=3)
    unsorted_path = tmp_path / "unsorted.parquet"
    # Flags of the frame are stated too: a frame of lists has none.
    pl.DataFrame(sorted_df.sort("k").to_dict(as_series=False)).write_parquet(
        unsorted_path, row_group_size=3, detect_sorting=False
    )

    def order(path: Path, query: Any) -> set[str]:
        return reader_maintain_order(query(pl.scan_parquet(path)), plmonkeypatch, capfd)

    def unique(lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.unique("k", keep="any", maintain_order=False)

    def other_keys(lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.unique("v", keep="any", maintain_order=False)

    def group_by(lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.group_by("k").agg(pl.col("v").sum())

    # The facts are used: the scan keeps its order.
    assert order(sorted_path, unique) == {"true"}
    # Nothing to use, or nothing that uses it: the scan may read out of order.
    assert order(unsorted_path, unique) == {"false"}
    assert order(sorted_path, other_keys) == {"false"}
    assert order(unsorted_path, group_by) == {"false"}
    # The sorted group_by uses them too.
    assert order(sorted_path, group_by) == {"true"}
    # The result is ordered.
    assert order(sorted_path, lambda lf: lf) == {"true"}


def test_sort_of_a_sorted_scan_is_removed(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    lf = pl.scan_parquet(path).sort("k")
    assert "SORT BY" not in lf.explain()
    assert_frame_equal(lf.collect(engine="streaming"), pl.read_parquet(path).sort("k"))


def test_sorted_group_by_does_not_keep_the_order_of_a_join(
    tmp_path: Path, sorted_df: pl.DataFrame
) -> None:
    # The scan's order reaches the group_by only through a join that keeps its left
    # order for nothing else: keeping it costs more than the sorted group_by saves, so
    # it isn't kept.
    path = tmp_path / "f.parquet"
    sorted_df.sort("k").write_parquet(path, row_group_size=3)
    right = pl.LazyFrame({"v": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "w": range(10)})

    def query(maintain_order: Any) -> pl.LazyFrame:
        return (
            pl.scan_parquet(path)
            .join(right, on="v", how="left", maintain_order=maintain_order)
            .group_by("k")
            .agg(pl.col("w").sum())
        )

    q = query("left")
    dot = physical_plan(q)
    assert "sorted-group-by" not in dot
    assert "group-by" in dot
    expected = pl.read_parquet(path).join(right.collect(), on="v", how="left")
    expected = expected.group_by("k").agg(pl.col("w").sum())
    for engine in ("streaming", "in-memory"):
        assert_frame_equal(
            q.collect(engine=engine),  # type: ignore[arg-type]
            expected,
            check_row_order=False,
        )
    # A stated hint on the keys pins the order: the group_by uses it.
    observed = (
        pl.scan_parquet(path)
        .join(right, on="v", how="left", maintain_order="left")
        .set_sorted("k")
        .group_by("k")
        .agg(pl.col("w").sum())
    )
    assert "sorted-group-by" in physical_plan(observed)


def test_polars_entry_copied_by_an_older_polars_writer_is_ignored(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.parquet"
    sink_lexicographic(src)
    # An older Polars writer copied the entry into a file of its own: its `created_by`
    # starts with `Polars` but doesn't name a writer that owns the entry. Its rows are
    # in another order.
    dst = tmp_path / "dst.parquet"
    df = pl.read_parquet(src).sort("v")
    foreign_copy(src, dst, df, row_group_size=3)
    created_by = pq.ParquetFile(dst).metadata.created_by
    assert len(created_by) > 6
    raw = dst.read_bytes()
    assert created_by.encode() in raw
    dst.write_bytes(
        raw.replace(created_by.encode(), b"Polars" + created_by[6:].encode())
    )
    assert pq.ParquetFile(dst).metadata.created_by.startswith("Polars")
    assert KEY in pq.ParquetFile(dst).metadata.metadata
    check_unique_matches_hash(dst, ["k"], parted=False)
    check_unique_matches_hash(dst, ["k", "v"], parted=False)
    lf = pl.scan_parquet(dst).sort("k", "v")
    assert "SORT" in lf.explain()
    assert_frame_equal(lf.collect(), df.sort("k", "v"))


def gather_scans(
    tmp_path: Path, x: pl.Series, i: pl.Series
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    x_path, i_path = tmp_path / "x.parquet", tmp_path / "i.parquet"
    x.to_frame().write_parquet(x_path)
    i.to_frame().write_parquet(i_path)
    # Both footers state the order of their only column.
    assert KEY in pq.ParquetFile(x_path).metadata.metadata
    assert KEY in pq.ParquetFile(i_path).metadata.metadata
    return pl.scan_parquet(x_path), pl.scan_parquet(i_path)


def test_gather_with_signed_indices_keeps_no_order(tmp_path: Path) -> None:
    x, i = gather_scans(
        tmp_path,
        pl.Series("x", [10, 20, 30]),
        pl.Series("i", [-1, 0, 2], dtype=pl.Int64),
    )
    for engine in ("streaming", "in-memory"):
        lf = x.gather(i).sort("x", nulls_last=True)
        out = lf.collect(engine=engine)  # type: ignore[arg-type]
        assert out["x"].to_list() == [10, 30, 30]


def test_gather_with_descending_indices_and_nulls_keeps_no_order(
    tmp_path: Path,
) -> None:
    x, i = gather_scans(
        tmp_path,
        pl.Series("x", [None, 1, 2], dtype=pl.Int64),
        pl.Series("i", [None, 2, 1, 0], dtype=pl.UInt32),
    )
    for engine in ("streaming", "in-memory"):
        lf = x.gather(i).sort("x", descending=True, nulls_last=True)
        out = lf.collect(engine=engine)  # type: ignore[arg-type]
        assert out["x"].to_list() == [2, 1, None, None]
