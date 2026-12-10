from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from datetime import datetime
from functools import partial
from typing import IO, TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given
from hypothesis import strategies as st

import polars as pl
from polars.meta.index_type import get_index_type
from polars.testing import assert_frame_equal
from tests.unit.io.conftest import normalize_path_separator_pl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch

SCAN_AND_WRITE_FUNCS = [
    (pl.scan_ipc, pl.DataFrame.write_ipc),
    (pl.scan_parquet, pl.DataFrame.write_parquet),
    (pl.scan_csv, pl.DataFrame.write_csv),
    (pl.scan_ndjson, pl.DataFrame.write_ndjson),
]


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_include_file_paths(tmp_path: Path, scan: Any, write: Any) -> None:
    a_path = tmp_path / "a"
    b_path = tmp_path / "b"

    write(pl.DataFrame({"a": [5, 10]}), a_path)
    write(pl.DataFrame({"a": [1996]}), b_path)

    out = scan([a_path, b_path], include_file_paths="f")

    assert_frame_equal(
        out.collect(),
        pl.DataFrame(
            {
                "a": [5, 10, 1996],
                "f": [str(a_path), str(a_path), str(b_path)],
            }
        ).with_columns(normalize_path_separator_pl(pl.col("f"))),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_include_file_paths_predicate_pushdown_22413(
    tmp_path: Path, scan: Any, write: Any
) -> None:
    a_path = tmp_path / "a"
    b_path = tmp_path / "b"

    write(pl.DataFrame({"a": [5, 10]}), a_path)
    write(pl.DataFrame({"a": [1996]}), b_path)

    lf = scan([a_path, b_path], include_file_paths="f")
    expected = pl.DataFrame(
        {
            "a": [5, 10, 1996],
            "f": [str(a_path), str(a_path), str(b_path)],
        }
    ).with_columns(normalize_path_separator_pl(pl.col("f")))

    a_path_lit = normalize_path_separator_pl(pl.lit(str(a_path)))
    for predicate in [
        pl.col("f") == a_path_lit,
        pl.col("f") != a_path_lit,
        pl.col("f").str.ends_with("b"),
        (pl.col("f") == a_path_lit) & (pl.col("a") > 5),
    ]:
        q = lf.filter(predicate)
        plan = q.explain()
        assert "FILTER" not in plan
        assert "SELECTION" in plan
        assert plan.index("SELECTION") > plan.index("SCAN")

        assert_frame_equal(q.collect(), expected.filter(predicate))


@pytest.mark.write_disk
@pytest.mark.may_fail_cloud  # reason: inspects logs
def test_include_file_paths_predicate_skips_row_groups_22413(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    a_path = tmp_path / "a"
    b_path = tmp_path / "b"

    pl.DataFrame({"a": range(10)}).write_parquet(a_path, row_group_size=5)
    pl.DataFrame({"a": range(10, 20)}).write_parquet(b_path, row_group_size=5)

    # The path predicate is mixed with a data column, so no file is skipped and the
    # reader has to prune row groups.
    q = pl.scan_parquet([a_path, b_path], include_file_paths="f").filter(
        (pl.col("f") == normalize_path_separator_pl(pl.lit(str(a_path))))
        | (pl.col("a") >= 15)
    )
    # The reader prunes row groups only with its capabilities.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "0")
    out, capture = _collect_verbose(q, plmonkeypatch, capfd)

    assert out["a"].to_list() == [*range(10), *range(15, 20)]
    # The path column is not stored in the files, so the reader uses the path as its
    # min / max statistics.
    assert "Predicate pushdown: reading 2 / 2 row groups" in capture
    assert "Predicate pushdown: reading 1 / 2 row groups" in capture


def _write_three_files(tmp_path: Path, write: Any) -> tuple[list[Path], pl.DataFrame]:
    paths = [tmp_path / "a", tmp_path / "b", tmp_path / "c"]
    dfs = [
        pl.DataFrame({"a": [5, 10]}),
        pl.DataFrame({"a": [1996]}),
        pl.DataFrame({"a": [7, 8, 9]}),
    ]
    for path, df in zip(paths, dfs, strict=True):
        write(df, path)
    expected = pl.concat(
        [df.with_columns(f=pl.lit(str(p))) for p, df in zip(paths, dfs, strict=True)]
    ).with_columns(normalize_path_separator_pl(pl.col("f")))
    return paths, expected


@pytest.mark.write_disk
@pytest.mark.may_fail_cloud  # reason: inspects logs
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_include_file_paths_predicate_skips_files(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    scan: Any,
    write: Any,
) -> None:
    (a, b, c), expected = _write_three_files(tmp_path, write)
    lf = scan([a, b, c], include_file_paths="f")

    def lit(p: Path) -> pl.Expr:
        expr: pl.Expr = normalize_path_separator_pl(pl.lit(str(p)))
        return expr

    cases = [
        # (predicate, number of skipped files)
        (pl.col("f") == lit(a), 2),
        (pl.col("f") != lit(a), 1),
        (pl.col("f").str.ends_with("b"), 2),
        (
            pl.col("f").is_in(normalize_path_separator_pl(pl.Series([str(a), str(c)]))),
            1,
        ),
        ((pl.col("f") == lit(a)) & (pl.col("a") > 5), 2),
        ((pl.col("f") != lit(b)) & (pl.col("a") < 9), 1),
        # Mixed in an OR: nothing can be decided per file.
        ((pl.col("f") == lit(a)) | (pl.col("a") > 100), 0),
    ]

    for predicate, n_skipped in cases:
        out, capture = _collect_verbose(lf.filter(predicate), plmonkeypatch, capfd)
        assert_frame_equal(out, expected.filter(predicate))
        if n_skipped > 0:
            assert f"allows skipping {n_skipped} / 3 files" in capture
        else:
            assert "allows skipping" not in capture


@pytest.mark.write_disk
@pytest.mark.may_fail_cloud  # reason: inspects logs
def test_include_file_paths_predicate_does_not_open_skipped_files(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    a_path = tmp_path / "a"
    b_path = tmp_path / "b"
    pl.DataFrame({"a": [1, 2]}).write_parquet(a_path)
    # Not a valid file: opening it would fail.
    b_path.write_bytes(b"not a parquet file")

    q = pl.scan_parquet(
        [a_path, b_path], include_file_paths="f", schema={"a": pl.Int64}
    ).filter(pl.col("f") == normalize_path_separator_pl(pl.lit(str(a_path))))
    out, capture = _collect_verbose(q, plmonkeypatch, capfd)
    assert out["a"].to_list() == [1, 2]
    assert "allows skipping 1 / 2 files" in capture


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
@pytest.mark.parametrize("row_index", [False, True])
def test_include_file_paths_literal_predicate(
    tmp_path: Path, scan: Any, write: Any, row_index: bool
) -> None:
    (a, b, _), expected = _write_three_files(tmp_path, write)
    kwargs: dict[str, Any] = {"row_index_name": "i"} if row_index else {}
    lf = scan([a, b], include_file_paths="f", **kwargs)
    expected = expected.head(3)
    if row_index:
        expected = expected.with_row_index("i")

    for predicate in [
        pl.lit(False),
        pl.lit(None, dtype=pl.Boolean),
        pl.lit(False) & (pl.col("a") > 0),
        pl.lit(True),
        pl.lit(True) & (pl.col("a") > 5),
    ]:
        assert_frame_equal(lf.filter(predicate).collect(), expected.filter(predicate))


def test_include_file_paths_literal_predicate_buffers() -> None:
    bufs: list[IO[bytes]] = [io.BytesIO(), io.BytesIO()]
    pl.DataFrame({"a": [1, 2]}).write_parquet(bufs[0])
    pl.DataFrame({"a": [3]}).write_parquet(bufs[1])
    for buf in bufs:
        buf.seek(0)
    lf = pl.scan_parquet(bufs, include_file_paths="f")
    for predicate, n in [
        (pl.lit(False), 0),
        (pl.lit(None, dtype=pl.Boolean), 0),
        (pl.lit(False) & (pl.col("a") > 0), 0),
        (pl.lit(True), 3),
        (pl.col("f") == "in-mem", 3),
        (pl.col("f") == "other", 0),
    ]:
        assert lf.filter(predicate).collect().height == n


@pytest.mark.write_disk
@pytest.mark.may_fail_cloud  # reason: inspects logs
@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc),
        (pl.scan_parquet, pl.DataFrame.write_parquet),
    ],
)
def test_include_file_paths_predicate_with_hive(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    scan: Any,
    write: Any,
) -> None:
    paths = []
    frames = []
    for i in range(4):
        d = tmp_path / f"h={i % 2}"
        d.mkdir(exist_ok=True)
        path = d / f"f{i}"
        df = pl.DataFrame({"a": [i, i + 10]})
        write(df, path)
        paths.append(path)
        frames.append(
            df.with_columns(h=pl.lit(i % 2, dtype=pl.Int64), f=pl.lit(str(path)))
        )
    expected = pl.concat(frames).with_columns(normalize_path_separator_pl(pl.col("f")))

    lf = scan(paths, include_file_paths="f", hive_partitioning=True).select(
        "a", "h", "f"
    )
    f_lit = normalize_path_separator_pl(pl.lit(str(paths[2])))
    for predicate, n_skipped in [
        ((pl.col("h") == 0) & (pl.col("f") != f_lit), 3),
        ((pl.col("h") == 1) & (pl.col("f") == f_lit), 4),
        ((pl.col("h") == 0) & (pl.col("f") != f_lit) & (pl.col("a") > 0), 3),
        ((pl.col("h") == 1) | (pl.col("f") == f_lit), 1),
        ((pl.col("h") == 1) | (pl.col("f") == f_lit) | (pl.col("a") > 100), 0),
    ]:
        out, capture = _collect_verbose(lf.filter(predicate), plmonkeypatch, capfd)
        assert_frame_equal(out, expected.filter(predicate), check_row_order=False)
        if n_skipped > 0:
            assert f"allows skipping {n_skipped} / 4 files" in capture
        else:
            assert "allows skipping" not in capture


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_include_file_paths_predicate_with_row_index_and_slice(
    tmp_path: Path, scan: Any, write: Any
) -> None:
    (a, b, c), expected = _write_three_files(tmp_path, write)
    a_lit = normalize_path_separator_pl(pl.lit(str(a)))
    c_lit = normalize_path_separator_pl(pl.lit(str(c)))

    lf = scan([a, b, c], include_file_paths="f", row_index_name="i")
    expected_i = expected.with_row_index("i")
    for predicate in [pl.col("f") == c_lit, pl.col("f") != a_lit]:
        assert_frame_equal(lf.filter(predicate).collect(), expected_i.filter(predicate))
        assert_frame_equal(
            lf.filter(predicate).head(2).collect(),
            expected_i.filter(predicate).head(2),
        )

    lf = scan([a, b, c], include_file_paths="f")
    for predicate in [pl.col("f") == c_lit, pl.col("f") != a_lit]:
        assert_frame_equal(
            lf.head(4).filter(predicate).collect(), expected.head(4).filter(predicate)
        )
        assert_frame_equal(
            lf.filter(predicate).head(2).collect(), expected.filter(predicate).head(2)
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("scan", "write", "ext", "supports_missing_columns", "supports_hive_partitioning"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc, "ipc", False, True),
        (pl.scan_parquet, pl.DataFrame.write_parquet, "parquet", True, True),
        (pl.scan_csv, pl.DataFrame.write_csv, "csv", False, False),
        (pl.scan_ndjson, pl.DataFrame.write_ndjson, "jsonl", False, False),
    ],
)
@pytest.mark.parametrize("missing_column", [False, True])
@pytest.mark.parametrize("row_index", [False, True])
@pytest.mark.parametrize("include_file_paths", [False, True])
@pytest.mark.parametrize("hive", [False, True])
@pytest.mark.parametrize("col", [False, True])
@pytest.mark.write_disk
def test_multiscan_projection(
    tmp_path: Path,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, Path], Any],
    ext: str,
    supports_missing_columns: bool,
    supports_hive_partitioning: bool,
    missing_column: bool,
    row_index: bool,
    include_file_paths: bool,
    hive: bool,
    col: bool,
) -> None:
    a = pl.DataFrame({"col": [5, 10, 1996]})
    b = pl.DataFrame({"col": [13, 37]})

    if missing_column and supports_missing_columns:
        a = a.with_columns(missing=pl.Series([420, 2000, 9]))

    a_path: Path
    b_path: Path
    multiscan_path: Path

    if hive and supports_hive_partitioning:
        (tmp_path / "hive_col=0").mkdir()
        a_path = tmp_path / "hive_col=0" / f"a.{ext}"
        (tmp_path / "hive_col=1").mkdir()
        b_path = tmp_path / "hive_col=1" / f"b.{ext}"

        multiscan_path = tmp_path

    else:
        a_path = tmp_path / f"a.{ext}"
        b_path = tmp_path / f"b.{ext}"

        multiscan_path = tmp_path / f"*.{ext}"

    write(a, a_path)
    write(b, b_path)

    base_projection = []
    if missing_column and supports_missing_columns:
        base_projection += ["missing"]
    if row_index:
        base_projection += ["row_index"]
    if include_file_paths:
        base_projection += ["file_path"]
    if hive and supports_hive_partitioning:
        base_projection += ["hive_col"]
    if col:
        base_projection += ["col"]

    ifp = "file_path" if include_file_paths else None
    ri = "row_index" if row_index else None

    args = {
        "missing_columns": "insert" if missing_column else "raise",
        "include_file_paths": ifp,
        "row_index_name": ri,
        "hive_partitioning": hive,
    }

    if not supports_missing_columns:
        del args["missing_columns"]
    if not supports_hive_partitioning:
        del args["hive_partitioning"]

    for projection in [
        base_projection,
        base_projection[::-1],
    ]:
        assert_frame_equal(
            scan(multiscan_path, **args).collect(engine="streaming").select(projection),
            scan(multiscan_path, **args).select(projection).collect(engine="streaming"),
        )

    for remove in range(len(base_projection)):
        new_projection = base_projection.copy()
        new_projection.pop(remove)

        for projection in [
            new_projection,
            new_projection[::-1],
        ]:
            assert_frame_equal(
                scan(multiscan_path, **args)
                .collect(engine="streaming")
                .select(projection),
                scan(multiscan_path, **args)
                .select(projection)
                .collect(engine="streaming"),
            )


@pytest.mark.parametrize(
    ("scan", "write", "ext"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc, "ipc"),
        (pl.scan_parquet, pl.DataFrame.write_parquet, "parquet"),
    ],
)
@pytest.mark.write_disk
def test_multiscan_hive_predicate(
    tmp_path: Path,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, Path], Any],
    ext: str,
) -> None:
    a = pl.DataFrame({"col": [5, 10, 1996]})
    b = pl.DataFrame({"col": [13, 37]})
    c = pl.DataFrame({"col": [3, 5, 2024]})

    (tmp_path / "hive_col=0").mkdir()
    a_path = tmp_path / "hive_col=0" / f"0.{ext}"
    (tmp_path / "hive_col=1").mkdir()
    b_path = tmp_path / "hive_col=1" / f"0.{ext}"
    (tmp_path / "hive_col=2").mkdir()
    c_path = tmp_path / "hive_col=2" / f"0.{ext}"

    multiscan_path = tmp_path

    write(a, a_path)
    write(b, b_path)
    write(c, c_path)

    full = scan(multiscan_path).collect(engine="streaming")
    full_ri = full.with_row_index("ri", 42)

    last_pred = None
    try:
        for pred in [
            pl.col.hive_col == 0,
            pl.col.hive_col == 1,
            pl.col.hive_col == 2,
            pl.col.hive_col < 2,
            pl.col.hive_col > 0,
            pl.col.hive_col != 1,
            pl.col.hive_col != 3,
            pl.col.col == 13,
            pl.col.col != 13,
            (pl.col.col != 13) & (pl.col.hive_col == 1),
            (pl.col.col != 13) & (pl.col.hive_col != 1),
        ]:
            last_pred = pred
            assert_frame_equal(
                full.filter(pred),
                scan(multiscan_path).filter(pred).collect(engine="streaming"),
            )

            assert_frame_equal(
                full_ri.filter(pred),
                scan(multiscan_path)
                .with_row_index("ri", 42)
                .filter(pred)
                .collect(engine="streaming"),
            )
    except Exception as _:
        print(last_pred)
        raise


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
@pytest.mark.write_disk
def test_multiscan_row_index(
    tmp_path: Path,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, Path], Any],
) -> None:
    a = pl.DataFrame({"col": [5, 10, 1996]})
    b = pl.DataFrame({"col": [42]})
    c = pl.DataFrame({"col": [13, 37]})

    write(a, tmp_path / "a")
    write(b, tmp_path / "b")
    write(c, tmp_path / "c")

    col = pl.concat([a, b, c]).to_series()
    g = tmp_path / "*"

    assert_frame_equal(
        scan(g, row_index_name="ri").collect(),
        pl.DataFrame(
            [
                pl.Series("ri", range(6), get_index_type()),
                col,
            ]
        ),
    )

    start = 42
    assert_frame_equal(
        scan(g, row_index_name="ri", row_index_offset=start).collect(),
        pl.DataFrame(
            [
                pl.Series("ri", range(start, start + 6), get_index_type()),
                col,
            ]
        ),
    )

    start = 42
    assert_frame_equal(
        scan(g, row_index_name="ri", row_index_offset=start).slice(3, 3).collect(),
        pl.DataFrame(
            [
                pl.Series("ri", range(start + 3, start + 6), get_index_type()),
                col.slice(3, 3),
            ]
        ),
    )

    start = 42
    assert_frame_equal(
        scan(g, row_index_name="ri", row_index_offset=start)
        .filter(pl.col("col") < 15)
        .collect(),
        pl.DataFrame(
            [
                pl.Series("ri", [start + 0, start + 1, start + 4], get_index_type()),
                pl.Series("col", [5, 10, 13]),
            ]
        ),
    )

    with pytest.raises(
        pl.exceptions.DuplicateError, match="duplicate column name index"
    ):
        scan(g).with_row_index().with_row_index().collect()

    assert_frame_equal(
        scan(g)
        .with_row_index()
        .with_row_index("index_1", offset=1)
        .with_row_index("index_2", offset=2)
        .collect(),
        pl.DataFrame(
            [
                pl.Series("index_2", [2, 3, 4, 5, 6, 7], get_index_type()),
                pl.Series("index_1", [1, 2, 3, 4, 5, 6], get_index_type()),
                pl.Series("index", [0, 1, 2, 3, 4, 5], get_index_type()),
                col,
            ]
        ),
    )


@pytest.mark.parametrize(
    ("scan", "write", "ext"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc, "ipc"),
        (pl.scan_parquet, pl.DataFrame.write_parquet, "parquet"),
        pytest.param(
            pl.scan_csv,
            pl.DataFrame.write_csv,
            "csv",
            marks=pytest.mark.xfail(
                reason="See https://github.com/pola-rs/polars/issues/21211"
            ),
        ),
        (pl.scan_ndjson, pl.DataFrame.write_ndjson, "jsonl"),
    ],
)
@pytest.mark.write_disk
def test_schema_mismatch_type_mismatch(
    tmp_path: Path,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, Path], Any],
    ext: str,
) -> None:
    a = pl.DataFrame({"xyz_col": [5, 10, 1996]})
    b = pl.DataFrame({"xyz_col": ["a", "b", "c"]})

    a_path = tmp_path / f"a.{ext}"
    b_path = tmp_path / f"b.{ext}"

    multiscan_path = tmp_path / f"*.{ext}"

    write(a, a_path)
    write(b, b_path)

    q = scan(multiscan_path)

    # NDJSON will just parse according to `projected_schema`
    cx = (
        pytest.raises(
            pl.exceptions.ComputeError,
            match=re.escape("cannot parse 'a' (string) as Int64"),
        )
        if scan is pl.scan_ndjson
        else pytest.raises(
            pl.exceptions.SchemaError,  # type: ignore[arg-type]
            match=(
                "data type mismatch for column xyz_col: "
                "incoming: String != target: Int64"
            ),
        )
    )

    with cx:
        q.collect(engine="streaming")


@pytest.mark.parametrize(
    ("scan", "write", "ext"),
    [
        # (pl.scan_parquet, pl.DataFrame.write_parquet, "parquet"), # TODO: _
        # (pl.scan_ipc, pl.DataFrame.write_ipc, "ipc"), # TODO: _
        pytest.param(
            pl.scan_csv,
            pl.DataFrame.write_csv,
            "csv",
            marks=pytest.mark.xfail(
                reason="See https://github.com/pola-rs/polars/issues/21211"
            ),
        ),
        # (pl.scan_ndjson, pl.DataFrame.write_ndjson, "jsonl"), # TODO: _
    ],
)
@pytest.mark.write_disk
def test_schema_mismatch_order_mismatch(
    tmp_path: Path,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, Path], Any],
    ext: str,
) -> None:
    a = pl.DataFrame({"x": [5, 10, 1996], "y": ["a", "b", "c"]})
    b = pl.DataFrame({"y": ["x", "y"], "x": [1, 2]})

    a_path = tmp_path / f"a.{ext}"
    b_path = tmp_path / f"b.{ext}"

    multiscan_path = tmp_path / f"*.{ext}"

    write(a, a_path)
    write(b, b_path)

    q = scan(multiscan_path)

    with pytest.raises(pl.exceptions.SchemaError):
        q.collect(engine="streaming")


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_multiscan_head(
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, io.BytesIO | Path], Any],
) -> None:
    a = io.BytesIO()
    b = io.BytesIO()
    for f in [a, b]:
        write(pl.Series("c1", range(10)).to_frame(), f)
        f.seek(0)

    assert_frame_equal(
        scan([a, b]).head(5).collect(engine="streaming"),
        pl.Series("c1", range(5)).to_frame(),
    )


@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc),
        (pl.scan_parquet, pl.DataFrame.write_parquet),
        (pl.scan_ndjson, pl.DataFrame.write_ndjson),
        (
            pl.scan_csv,
            pl.DataFrame.write_csv,
        ),
    ],
)
def test_multiscan_tail(
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, io.BytesIO | Path], Any],
) -> None:
    a = io.BytesIO()
    b = io.BytesIO()
    for f in [a, b]:
        write(pl.Series("c1", range(10)).to_frame(), f)
        f.seek(0)

    assert_frame_equal(
        scan([a, b]).tail(5).collect(engine="streaming"),
        pl.Series("c1", range(5, 10)).to_frame(),
    )


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_multiscan_slice_middle(
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, io.BytesIO | Path], Any],
) -> None:
    fs = [io.BytesIO() for _ in range(13)]
    for f in fs:
        write(pl.Series("c1", range(7)).to_frame(), f)
        f.seek(0)

    offset = 5 * 7 - 5
    expected = (
        list(range(2, 7))  # fs[4]
        + list(range(7))  # fs[5]
        + list(range(5))  # fs[6]
    )
    expected_series = [pl.Series("c1", expected)]
    ri_expected_series = [
        pl.Series("ri", range(offset, offset + 17), get_index_type())
    ] + expected_series

    assert_frame_equal(
        scan(fs).slice(offset, 17).collect(engine="streaming"),
        pl.DataFrame(expected_series),
    )
    assert_frame_equal(
        scan(fs, row_index_name="ri").slice(offset, 17).collect(engine="streaming"),
        pl.DataFrame(ri_expected_series),
    )

    # Negative slices
    offset = -(13 * 7 - offset)
    assert_frame_equal(
        scan(fs).slice(offset, 17).collect(engine="streaming"),
        pl.DataFrame(expected_series),
    )
    assert_frame_equal(
        scan(fs, row_index_name="ri").slice(offset, 17).collect(engine="streaming"),
        pl.DataFrame(ri_expected_series),
    )


@pytest.mark.slow
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
@given(offset=st.integers(-100, 100), length=st.none() | st.integers(0, 101))
def test_multiscan_slice_parametric(
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, io.BytesIO | Path], Any],
    offset: int,
    length: int | None,
) -> None:
    ref_df = pl.Series("c1", [i % 7 for i in range(13 * 7)]).to_frame()
    ref = io.BytesIO()
    write(ref_df, ref)
    ref.seek(0)

    fs = [io.BytesIO() for _ in range(13)]
    for f in fs:
        write(pl.Series("c1", range(7)).to_frame(), f)
        f.seek(0)

    assert_frame_equal(
        ref_df.slice(offset, length),
        scan(fs).slice(offset, length).collect(engine="streaming"),
    )

    ref.seek(0)
    for f in fs:
        f.seek(0)

    assert_frame_equal(
        scan(ref, row_index_name="ri", row_index_offset=42)
        .slice(offset, length)
        .collect(),
        scan(fs, row_index_name="ri", row_index_offset=42)
        .slice(offset, length)
        .collect(engine="streaming"),
    )

    assert_frame_equal(
        scan(ref, row_index_name="ri", row_index_offset=42)
        .slice(offset, length)
        .select("ri")
        .collect(),
        scan(fs, row_index_name="ri", row_index_offset=42)
        .slice(offset, length)
        .select("ri")
        .collect(engine="streaming"),
    )


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_many_files(scan: Any, write: Any) -> None:
    f = io.BytesIO()
    write(pl.DataFrame({"a": [5, 10, 1996]}), f)
    bs = f.getvalue()

    out = scan([bs] * 1023)

    assert_frame_equal(
        out.collect(),
        pl.DataFrame(
            {
                "a": [5, 10, 1996] * 1023,
            }
        ),
    )


def test_deadlock_stop_requested(plmonkeypatch: PlMonkeyPatch) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        }
    )

    f = io.BytesIO()
    df.write_parquet(f, row_group_size=1)

    plmonkeypatch.setenv("POLARS_MAX_THREADS", "2")
    plmonkeypatch.setenv("POLARS_JOIN_SAMPLE_LIMIT", "1")

    left_fs = [io.BytesIO(f.getbuffer()) for _ in range(10)]
    right_fs = [io.BytesIO(f.getbuffer()) for _ in range(10)]

    left = pl.scan_parquet(left_fs)  # type: ignore[arg-type]
    right = pl.scan_parquet(right_fs)  # type: ignore[arg-type]

    left.join(right, pl.col.a == pl.col.a).collect(engine="streaming").height


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_deadlock_linearize(scan: Any, write: Any) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        }
    )

    f = io.BytesIO()
    write(df, f)
    fs = [io.BytesIO(f.getbuffer()) for _ in range(10)]
    lf = scan(fs).head(100)

    assert_frame_equal(
        lf.collect(
            engine="streaming", optimizations=pl.QueryOptFlags(slice_pushdown=False)
        ),
        pl.concat([df] * 10),
    )


@pytest.mark.parametrize(
    ("scan", "write"),
    SCAN_AND_WRITE_FUNCS,
)
def test_row_index_filter_22612(scan: Any, write: Any) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        }
    )

    f = io.BytesIO()

    if write is pl.DataFrame.write_parquet:
        df.write_parquet(f, row_group_size=5)
        f.seek(0)
        assert pq.read_metadata(f).num_row_groups == 2
    else:
        write(df, f)

    f.seek(0)

    for end in range(2, 10):
        assert_frame_equal(
            scan(f)
            .with_row_index()
            .filter(pl.col("index") >= end - 2, pl.col("index") <= end)
            .collect(),
            df.with_row_index().slice(end - 2, 3),
        )

        assert_frame_equal(
            scan(f)
            .with_row_index()
            .filter(pl.col("index").is_between(end - 2, end))
            .collect(),
            df.with_row_index().slice(end - 2, 3),
        )


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_row_index_name_in_file(scan: Any, write: Any) -> None:
    f = io.BytesIO()
    write(pl.DataFrame({"index": 1}), f)
    f.seek(0)

    with pytest.raises(
        pl.exceptions.DuplicateError,
        match="cannot add row_index with name 'index': column already exists in file",
    ):
        scan(f).with_row_index().collect()


def test_extra_columns_not_ignored_22218() -> None:
    dfs = [pl.DataFrame({"a": 1, "b": 1}), pl.DataFrame({"a": 2, "c": 2})]

    files: list[IO[bytes]] = [io.BytesIO(), io.BytesIO()]

    dfs[0].write_parquet(files[0])
    dfs[1].write_parquet(files[1])

    for f in files:
        f.seek(0)

    with pytest.raises(
        pl.exceptions.SchemaError,
        match=r"extra column in file outside of expected schema: c, hint: specify .*or pass",
    ):
        pl.scan_parquet(files, missing_columns="insert").select(pl.all()).collect()

    assert_frame_equal(
        pl.scan_parquet(
            files,
            missing_columns="insert",
            extra_columns="ignore",
        )
        .select(pl.all())
        .collect(),
        pl.DataFrame({"a": [1, 2], "b": [1, None]}),
    )


@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_scan_null_upcast(scan: Any, write: Any) -> None:
    dfs = [
        pl.DataFrame({"a": [1, 2, 3]}),
        pl.select(a=pl.lit(None, dtype=pl.Null)),
    ]

    files = [io.BytesIO(), io.BytesIO()]

    write(dfs[0], files[0])
    write(dfs[1], files[1])

    for f in files:
        f.seek(0)

    # Prevent CSV schema inference from loading as string (it looks at multiple
    # files).
    if scan is pl.scan_csv:
        scan = partial(scan, schema=dfs[0].schema)

    assert_frame_equal(
        scan(files).collect(),
        pl.DataFrame({"a": [1, 2, 3, None]}),
    )


@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc),
        (pl.scan_parquet, pl.DataFrame.write_parquet),
        (pl.scan_ndjson, pl.DataFrame.write_ndjson),
    ],
)
def test_scan_null_upcast_to_nested(scan: Any, write: Any) -> None:
    schema = {"a": pl.List(pl.Struct({"field": pl.Int64}))}

    dfs = [
        pl.DataFrame(
            {"a": [[{"field": 1}], [{"field": 2}], []]},
            schema=schema,
        ),
        pl.select(a=pl.lit(None, dtype=pl.Null)),
    ]

    files = [io.BytesIO(), io.BytesIO()]

    write(dfs[0], files[0])
    write(dfs[1], files[1])

    for f in files:
        f.seek(0)

    # Prevent CSV schema inference from loading as string (it looks at multiple
    # files).
    if scan is pl.scan_csv:
        scan = partial(scan, schema=schema)

    assert_frame_equal(
        scan(files).collect(),
        pl.DataFrame(
            {"a": [[{"field": 1}], [{"field": 2}], [], None]},
            schema=schema,
        ),
    )


@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_parquet, pl.DataFrame.write_parquet),
    ],
)
@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "file:" if sys.platform != "win32" else "file:/",
        "file://" if sys.platform != "win32" else "file:///",
    ],
)
@pytest.mark.parametrize("use_glob", [True, False])
def test_scan_ignore_hidden_files_21762(
    tmp_path: Path, scan: Any, write: Any, use_glob: bool, prefix: str
) -> None:
    file_names: list[str] = ["a.ext", "_a.ext", ".a.ext", "a_.ext"]

    for file_name in file_names:
        write(pl.DataFrame({"rel_path": file_name}), tmp_path / file_name)

    (tmp_path / "folder").mkdir()

    for file_name in file_names:
        write(
            pl.DataFrame({"rel_path": f"folder/{file_name}"}),
            tmp_path / "folder" / file_name,
        )

    (tmp_path / "_folder").mkdir()

    for file_name in file_names:
        write(
            pl.DataFrame({"rel_path": f"_folder/{file_name}"}),
            tmp_path / "_folder" / file_name,
        )

    suffix = "/**/*.ext" if use_glob else "/" if prefix.startswith("file:") else ""
    root = f"{prefix}{tmp_path}{suffix}"

    assert_frame_equal(
        scan(root).sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    ".a.ext",
                    "_a.ext",
                    "_folder/.a.ext",
                    "_folder/_a.ext",
                    "_folder/a.ext",
                    "_folder/a_.ext",
                    "a.ext",
                    "a_.ext",
                    "folder/.a.ext",
                    "folder/_a.ext",
                    "folder/a.ext",
                    "folder/a_.ext",
                ]
            }
        ),
    )

    assert_frame_equal(
        scan(root, hidden_file_prefix=".").sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    "_a.ext",
                    "_folder/_a.ext",
                    "_folder/a.ext",
                    "_folder/a_.ext",
                    "a.ext",
                    "a_.ext",
                    "folder/_a.ext",
                    "folder/a.ext",
                    "folder/a_.ext",
                ]
            }
        ),
    )

    assert_frame_equal(
        scan(root, hidden_file_prefix=[".", "_"]).sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    "_folder/a.ext",
                    "_folder/a_.ext",
                    "a.ext",
                    "a_.ext",
                    "folder/a.ext",
                    "folder/a_.ext",
                ]
            }
        ),
    )

    assert_frame_equal(
        scan(root, hidden_file_prefix=(".", "_")).sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    "_folder/a.ext",
                    "_folder/a_.ext",
                    "a.ext",
                    "a_.ext",
                    "folder/a.ext",
                    "folder/a_.ext",
                ]
            }
        ),
    )

    # Top-level glob only
    root = f"{tmp_path}/*.ext"

    assert_frame_equal(
        scan(root).sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    ".a.ext",
                    "_a.ext",
                    "a.ext",
                    "a_.ext",
                ]
            }
        ),
    )

    assert_frame_equal(
        scan(root, hidden_file_prefix=".").sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    "_a.ext",
                    "a.ext",
                    "a_.ext",
                ]
            }
        ),
    )

    assert_frame_equal(
        scan(root, hidden_file_prefix=[".", "_"]).sort("*"),
        pl.LazyFrame(
            {
                "rel_path": [
                    "a.ext",
                    "a_.ext",
                ]
            }
        ),
    )

    # Direct file passed
    with pytest.raises(pl.exceptions.ComputeError, match="expanded paths were empty"):
        scan(tmp_path / "_a.ext", hidden_file_prefix="_").collect()


def test_row_count_estimate_multifile(io_files_path: Path) -> None:
    src = io_files_path / "foods*.parquet"
    # test that it doesn't check only the first file
    assert "ESTIMATED ROWS: 54" in pl.scan_parquet(src).explain()


@pytest.mark.parametrize(
    ("scan", "write", "ext"),
    [
        (pl.scan_ipc, pl.DataFrame.write_ipc, "ipc"),
        (pl.scan_parquet, pl.DataFrame.write_parquet, "parquet"),
    ],
)
@pytest.mark.parametrize(
    ("predicate", "expected_indices"),
    [
        ((pl.col.x == 1) & True, [0]),
        (True & (pl.col.x == 1), [0]),
    ],
)
@pytest.mark.write_disk
def test_hive_predicate_filtering_edge_case_25630(
    tmp_path: Path,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, Path], Any],
    ext: str,
    predicate: pl.Expr,
    expected_indices: list[int],
) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "y": [0, 1, 1]}).with_row_index()

    (tmp_path / "y=0").mkdir()
    (tmp_path / "y=1").mkdir()

    # previously we could panic if hive columns were all filtered out of the projection
    write(df.filter(pl.col.y == 0).drop("y"), tmp_path / "y=0" / f"data.{ext}")
    write(df.filter(pl.col.y == 1).drop("y"), tmp_path / "y=1" / f"data.{ext}")

    res = scan(tmp_path).filter(predicate).select("index").collect(engine="streaming")
    expected = pl.DataFrame(
        data={"index": expected_indices},
        schema={"index": pl.get_index_type()},
    )
    assert_frame_equal(res, expected)


@pytest.mark.write_disk
def test_hive_join_rewrite_to_partitioned_union(tmp_path: Path) -> None:
    # Inner-joining two hive-partitioned datasets on their (first) hive column
    # should be rewritten into a union of per-partition joins, where each
    # branch only reads the intersecting partitions and filters both sides
    # down to the matching partition values.
    left_root = tmp_path / "left"
    right_root = tmp_path / "right"

    # `foo=3` has no match on the right-hand side, so it should be pruned
    # entirely and never show up in the rewritten plan.
    pl.DataFrame({"foo": [1, 2, 3], "x": [10, 20, 30]}).write_parquet(
        left_root, partition_by="foo"
    )
    pl.DataFrame({"bar": [1, 2], "y": [100, 200]}).write_parquet(
        right_root, partition_by="bar"
    )

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    q = left.join(right, left_on="foo", right_on="bar", how="inner")
    plan = q.explain()

    # The join is rewritten to a union of 2 branches, one for each matching
    # partition value (1 and 2).
    assert plan.startswith("UNION[maintain_order: false]")
    assert "PLAN 0:" in plan
    assert "PLAN 1:" in plan
    assert "PLAN 2:" not in plan
    assert plan.count("INNER JOIN:") == 2

    # Each branch only scans the matching partition on both sides.
    assert "foo=1" in plan
    assert "foo=2" in plan
    assert "foo=3" not in plan
    assert "bar=1" in plan
    assert "bar=2" in plan

    # Both sides of each branch are filtered down to the partition value.
    assert plan.count('col("foo")') > 0
    assert plan.count('col("bar")') > 0
    assert plan.count("is_in") == 4

    out = q.sort("foo")
    assert_frame_equal(
        out.collect(),
        q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort("foo"),
    )


@pytest.mark.write_disk
def test_hive_join_rewrite_pre_partition_hive_flag(tmp_path: Path) -> None:
    left_root = tmp_path / "left"
    right_root = tmp_path / "right"

    pl.DataFrame({"foo": [1, 2, 3], "x": [10, 20, 30]}).write_parquet(
        left_root, partition_by="foo"
    )
    pl.DataFrame({"bar": [1, 2], "y": [100, 200]}).write_parquet(
        right_root, partition_by="bar"
    )

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    q = left.join(right, left_on="foo", right_on="bar", how="inner")

    default_flags = pl.QueryOptFlags()
    assert default_flags.pre_partition_hive is True

    plan_enabled = q.explain(optimizations=pl.QueryOptFlags(pre_partition_hive=True))
    assert plan_enabled.startswith("UNION[maintain_order: false]")
    assert plan_enabled.count("INNER JOIN:") == 2

    plan_disabled = q.explain(optimizations=pl.QueryOptFlags(pre_partition_hive=False))
    assert "UNION" not in plan_disabled
    assert plan_disabled.count("INNER JOIN:") == 1
    assert plan_disabled.count("is_in") == 2

    out = q.sort("foo")
    assert_frame_equal(
        out.collect(optimizations=pl.QueryOptFlags(pre_partition_hive=True)).sort(
            "foo"
        ),
        out.collect(optimizations=pl.QueryOptFlags(pre_partition_hive=False)).sort(
            "foo"
        ),
    )


@pytest.mark.write_disk
def test_hive_join_rewrite_left_join(tmp_path: Path) -> None:
    left_root = tmp_path / "left"
    right_root = tmp_path / "right"

    pl.DataFrame({"foo": [1, 2, 3], "x": [10, 20, 30]}).write_parquet(
        left_root, partition_by="foo"
    )
    pl.DataFrame({"bar": [1, 2], "y": [100, 200]}).write_parquet(
        right_root, partition_by="bar"
    )

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    q = left.join(right, left_on="foo", right_on="bar", how="left")
    plan = q.explain()

    assert plan.startswith("UNION[maintain_order: false]")
    assert "PLAN 0:" in plan
    assert "PLAN 1:" in plan
    assert "PLAN 2:" in plan
    assert "PLAN 3:" not in plan
    assert plan.count("LEFT JOIN:") == 3
    assert "foo=1" in plan
    assert "foo=2" in plan
    assert "foo=3" in plan
    assert "bar=1" in plan
    assert "bar=2" in plan

    out = q.sort("foo")
    assert_frame_equal(
        out.collect().sort("foo"),
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort(
            "foo"
        ),
    )


@pytest.mark.write_disk
def test_hive_join_rewrite_right_join(tmp_path: Path) -> None:
    left_root = tmp_path / "left"
    right_root = tmp_path / "right"

    pl.DataFrame({"foo": [1, 2, 3], "x": [10, 20, 30]}).write_parquet(
        left_root, partition_by="foo"
    )
    pl.DataFrame({"bar": [1, 2, 4], "y": [100, 200, 400]}).write_parquet(
        right_root, partition_by="bar"
    )

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    q = left.join(right, left_on="foo", right_on="bar", how="right")
    plan = q.explain()

    assert plan.startswith("UNION[maintain_order: false]")
    assert "PLAN 0:" in plan
    assert "PLAN 1:" in plan
    assert "PLAN 2:" in plan
    assert "PLAN 3:" not in plan
    assert plan.count("RIGHT JOIN:") == 3
    assert "foo=1" in plan
    assert "foo=2" in plan
    assert "foo=3" not in plan
    assert "bar=1" in plan
    assert "bar=2" in plan
    assert "bar=4" in plan

    out = q.sort("bar")
    assert_frame_equal(
        out.collect().sort("bar"),
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort(
            "bar"
        ),
    )


@pytest.mark.write_disk
def test_hive_group_by_rewrite_to_partitioned_union(tmp_path: Path) -> None:
    # Grouping a hive-partitioned dataset by its (first) hive column should be
    # rewritten into a union of per-partition group-by's, where each branch
    # only reads the matching partition.
    root = tmp_path / "root"

    pl.DataFrame({"foo": [1, 1, 2, 3], "x": [10, 1, 20, 30]}).write_parquet(
        root, partition_by="foo"
    )

    lf = pl.scan_parquet(root, hive_partitioning=True)

    q = lf.group_by("foo").agg(pl.sum("x").alias("x_sum"), pl.len())
    plan = q.explain()

    assert plan.startswith("UNION[maintain_order: false]")
    assert "PLAN 0:" in plan
    assert "PLAN 1:" in plan
    assert "PLAN 2:" in plan
    assert "PLAN 3:" not in plan
    assert plan.count("AGGREGATE") == 3
    assert "foo=1" in plan
    assert "foo=2" in plan
    assert "foo=3" in plan
    assert plan.count("is_in") == 3

    out = q.sort("foo")
    expected = pl.DataFrame(
        {"foo": [1, 2, 3], "x_sum": [11, 20, 30], "len": [2, 1, 1]},
        schema_overrides={"len": pl.get_index_type()},
    )
    assert_frame_equal(out.collect(), expected)
    assert_frame_equal(
        out.collect(),
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort(
            "foo"
        ),
    )


@pytest.mark.write_disk
def test_hive_group_by_rewrite_pre_partition_hive_flag(tmp_path: Path) -> None:
    root = tmp_path / "root"

    pl.DataFrame({"foo": [1, 2, 3], "x": [10, 20, 30]}).write_parquet(
        root, partition_by="foo"
    )

    lf = pl.scan_parquet(root, hive_partitioning=True)
    q = lf.group_by("foo").agg(pl.sum("x"))

    plan_enabled = q.explain(optimizations=pl.QueryOptFlags(pre_partition_hive=True))
    assert plan_enabled.startswith("UNION[maintain_order: false]")
    assert plan_enabled.count("AGGREGATE") == 3

    plan_disabled = q.explain(optimizations=pl.QueryOptFlags(pre_partition_hive=False))
    assert "UNION" not in plan_disabled
    assert plan_disabled.count("AGGREGATE") == 1

    out = q.sort("foo")
    assert_frame_equal(
        out.collect(optimizations=pl.QueryOptFlags(pre_partition_hive=True)).sort(
            "foo"
        ),
        out.collect(optimizations=pl.QueryOptFlags(pre_partition_hive=False)).sort(
            "foo"
        ),
    )


@pytest.mark.write_disk
def test_hive_group_by_rewrite_maintain_order_disables_rewrite(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"

    pl.DataFrame({"foo": [1, 2, 3], "x": [10, 20, 30]}).write_parquet(
        root, partition_by="foo"
    )

    lf = pl.scan_parquet(root, hive_partitioning=True)

    # `maintain_order` group-by's must not be split into an unordered union.
    q = lf.group_by("foo", maintain_order=True).agg(pl.sum("x"))
    plan = q.explain()
    assert "UNION" not in plan

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )


@pytest.mark.write_disk
def test_hive_join_rewrite_semi_join(tmp_path: Path) -> None:
    # Test that hive prepartitioning is applied to semi-joins.

    left_root = tmp_path / "left.parquet"
    right_root = tmp_path / "right.parquet"

    pl.DataFrame({"foo": [1, 11, 21], "x": [10, 20, 30]}).write_parquet(
        left_root, partition_by="foo"
    )
    pl.DataFrame({"bar": [1, 11], "y": [100, 200]}).write_parquet(
        right_root, partition_by="bar"
    )

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    q = (
        left.join(right, left_on="foo", right_on="bar", how="semi")
        .slice(0, 1)
        # Collapse the two results into the same value so that we don't have to care
        # about the order of the result.
        .with_columns(foo=pl.col("foo") % 10, x=pl.col("x") % 10)
    )
    plan = q.explain()

    assert "UNION[maintain_order: false]" in plan
    assert "PLAN 0:" in plan
    assert "PLAN 1:" in plan
    assert "PLAN 2:" not in plan
    assert plan.count("SEMI JOIN:") == 2
    assert "foo=1" in plan
    assert "foo=11" in plan
    assert "foo=21" not in plan

    out = q.sort("foo")
    result = out.collect().sort("foo")
    assert result.schema == pl.Schema({"foo": pl.Int64, "x": pl.Int64})
    assert_frame_equal(
        result,
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort(
            "foo"
        ),
    )


@pytest.mark.write_disk
def test_hive_join_rewrite_repeated_partition_values_28617(tmp_path: Path) -> None:
    left_root = tmp_path / "left"
    right_root = tmp_path / "right"

    # Nested partitioning: the first hive column repeats once per file, so the
    # branches must be deduplicated on the partition value.
    pl.DataFrame(
        {
            "cohort_index": [0, 0],
            "chunk_index": [1, 2],
            "index": [1, 1],
            "value": [1, 1],
        }
    ).write_parquet(left_root, partition_by=["cohort_index", "chunk_index"])
    pl.DataFrame(
        {
            "cohort_index": [0, 0, 0, 0, 0, 0],
            "chunk_index": [1, 1, 1, 2, 2, 2],
            "index": [1, 1, 1, 1, 1, 1],
            "raster_index": [1, 2, 3, 1, 2, 3],
        }
    ).write_parquet(right_root, partition_by=["cohort_index", "chunk_index"])

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    on = ["chunk_index", "cohort_index", "index"]
    q = right.join(left, on=on, how="inner")

    out = q.sort("chunk_index", "raster_index").collect()
    assert out.height == 6
    assert_frame_equal(
        out,
        q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort(
            "chunk_index", "raster_index"
        ),
    )


@pytest.mark.write_disk
def test_hive_group_by_rewrite_repeated_partition_values(tmp_path: Path) -> None:
    root = tmp_path / "root"

    # `foo` repeats over the nested `bar` partitions, so both `foo` values must
    # end up in exactly one branch.
    pl.DataFrame(
        {"foo": [1, 1, 2, 2], "bar": [1, 2, 1, 2], "x": [1, 2, 3, 4]}
    ).write_parquet(root, partition_by=["foo", "bar"])

    lf = pl.scan_parquet(root, hive_partitioning=True)
    q = lf.group_by("foo").agg(pl.sum("x"))
    plan = q.explain()

    assert plan.startswith("UNION[maintain_order: false]")
    assert plan.count("AGGREGATE") == 2

    out = q.sort("foo").collect()
    assert_frame_equal(out, pl.DataFrame({"foo": [1, 2], "x": [3, 7]}))


@pytest.mark.write_disk
def test_hive_group_by_rewrite_null_partition(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "foo=1").mkdir(parents=True)
    (root / "foo=__HIVE_DEFAULT_PARTITION__").mkdir(parents=True)

    pl.DataFrame({"x": [10, 20]}).write_parquet(root / "foo=1" / "data.parquet")
    pl.DataFrame({"x": [5]}).write_parquet(
        root / "foo=__HIVE_DEFAULT_PARTITION__" / "data.parquet"
    )

    lf = pl.scan_parquet(root, hive_partitioning=True)
    q = lf.group_by("foo").agg(pl.sum("x")).sort("foo", nulls_last=True)

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"foo": [1, None], "x": [30, 5]}),
    )
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )


@pytest.mark.parametrize("nulls_equal", [False, True])
@pytest.mark.write_disk
def test_hive_join_rewrite_null_partition(tmp_path: Path, nulls_equal: bool) -> None:
    left_root = tmp_path / "left"
    right_root = tmp_path / "right"

    for root, name, frames in [
        (left_root, "x", {"foo=1": [10], "foo=2": [20]}),
        (right_root, "y", {"foo=1": [100]}),
    ]:
        for part, values in frames.items():
            (root / part).mkdir(parents=True)
            pl.DataFrame({name: values}).write_parquet(root / part / "data.parquet")

        (root / "foo=__HIVE_DEFAULT_PARTITION__").mkdir(parents=True)
        pl.DataFrame({name: [0]}).write_parquet(
            root / "foo=__HIVE_DEFAULT_PARTITION__" / "data.parquet"
        )

    left = pl.scan_parquet(left_root, hive_partitioning=True)
    right = pl.scan_parquet(right_root, hive_partitioning=True)

    for how in ["inner", "left"]:
        q = left.join(right, on="foo", how=how, nulls_equal=nulls_equal).sort(  # type: ignore[arg-type]
            "foo", "x", nulls_last=True
        )
        assert_frame_equal(
            q.collect(),
            q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
        )


@pytest.mark.write_disk
@pytest.mark.may_fail_cloud  # reason: inspects logs
@pytest.mark.parametrize(
    ("scan", "write", "env_var"),
    [
        (
            pl.scan_parquet,
            partial(pl.DataFrame.write_parquet, row_group_size=100),
            "POLARS_ROW_GROUP_PREFETCH_KBYTES_BUDGET",
        ),
        (
            pl.scan_ipc,
            partial(pl.DataFrame.write_ipc, record_batch_size=100),
            "POLARS_RECORD_BATCH_PREFETCH_KBYTES_BUDGET",
        ),
    ],
)
def test_prefetch_kbytes_budget_below_download_chunk_29464(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: Any,
    scan: Any,
    write: Any,
    env_var: str,
) -> None:
    plmonkeypatch.setenv(env_var, "1")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    dfs = [
        pl.DataFrame({"a": range(i * 1000, (i + 1) * 1000), "b": ["x" * 50] * 1000})
        for i in range(3)
    ]
    paths = [tmp_path / f"{i}" for i in range(len(dfs))]
    for df, path in zip(dfs, paths, strict=True):
        write(df, path)

    capfd.readouterr()
    out = scan(paths).collect(engine="streaming")
    capture = capfd.readouterr().err

    assert "prefetch_kbytes_limit: 1 (env)\n" in capture
    assert_frame_equal(out, pl.concat(dfs))


# Formats that opt in to emitting files unordered.
UNORDERED_FILES_SCAN_AND_WRITE = [
    pytest.param(pl.scan_parquet, pl.DataFrame.write_parquet, "parquet", id="parquet"),
    pytest.param(pl.scan_ipc, pl.DataFrame.write_ipc, "ipc", id="ipc"),
]


def _multiscan_unordered_frames() -> list[pl.DataFrame]:
    n_rows = 32
    # More files than the four concurrent scans.
    return [
        pl.select(
            a=pl.int_range(i * n_rows, (i + 1) * n_rows), f=pl.lit(i, dtype=pl.Int64)
        )
        for i in range(8)
    ]


def _multiscan_unordered_sources(
    write: Any, ext: str, tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> tuple[list[Path], pl.DataFrame]:
    # Files are only emitted unordered for remote sources; force the async path.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")
    plmonkeypatch.setenv("POLARS_MAX_CONCURRENT_SCANS", "4")
    dfs = _multiscan_unordered_frames()
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, df in enumerate(dfs):
        path = tmp_path / f"{i:02}.{ext}"
        write(df, path)
        paths.append(path)
    return paths, pl.concat(dfs)


def _assert_files_order(capture: str, expected: str) -> None:
    # CI also runs with reader capabilities cleared, which takes the ordered fallback.
    if os.environ.get("POLARS_FORCE_EMPTY_READER_CAPABILITIES") == "1":
        expected = "unordered_files: false (reason: no capability)"
    assert expected in capture


def _collect_verbose(
    q: pl.LazyFrame,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    optimizations: pl.QueryOptFlags | None = None,
) -> tuple[pl.DataFrame, str]:
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        out = q.collect(
            engine="streaming", optimizations=optimizations or pl.QueryOptFlags()
        )
        return out, capfd.readouterr().err


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_unordered_files(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sources, df = _multiscan_unordered_sources(write, ext, tmp_path, plmonkeypatch)
    lf = scan(sources)

    out, capture = _collect_verbose(lf.select(pl.col("a").sum()), plmonkeypatch, capfd)
    _assert_files_order(capture, "unordered_files: true, unordered_init: true")
    assert out.item() == df["a"].sum()

    # Row positions are tracked, so readers initialize in order.
    q = lf.with_row_index().filter(pl.col("a") % 3 == 0).select(pl.col("index").max())
    _, capture = _collect_verbose(q, plmonkeypatch, capfd)
    _assert_files_order(
        capture,
        "unordered_files: true, unordered_init: false (reason: row index or slice)",
    )

    # The measurement knob forces file order without touching the query.
    plmonkeypatch.setenv("POLARS_FORCE_ORDERED_MULTISCAN", "1")
    _, capture = _collect_verbose(lf.select(pl.col("a").sum()), plmonkeypatch, capfd)
    _assert_files_order(capture, "unordered_files: false (reason: forced)")
    plmonkeypatch.delenv("POLARS_FORCE_ORDERED_MULTISCAN")

    def collect(q: pl.LazyFrame) -> pl.DataFrame:
        return q.collect(engine="streaming")

    assert_frame_equal(collect(lf.sort("a")), df)
    assert_frame_equal(
        collect(lf.with_row_index().filter(pl.col("a") % 3 == 0).sort("index")),
        df.with_row_index().filter(pl.col("a") % 3 == 0),
    )
    assert_frame_equal(
        collect(lf.slice(40, 119).select(pl.col("a").sum(), pl.len())),
        df.slice(40, 119).select(pl.col("a").sum(), pl.len()),
    )
    assert_frame_equal(
        collect(lf.group_by("f").agg(pl.len(), pl.col("a").min()).sort("f")),
        df.group_by("f").agg(pl.len(), pl.col("a").min()).sort("f"),
    )
    # Order is observed.
    assert_frame_equal(collect(lf), df)


@pytest.mark.slow
@pytest.mark.write_disk
def test_multiscan_unordered_files_requires_capability(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # CSV does not opt in to emitting files unordered.
    sources, df = _multiscan_unordered_sources(
        pl.DataFrame.write_csv, "csv", tmp_path, plmonkeypatch
    )
    q = pl.scan_csv(sources).select(pl.col("a").sum())

    out, capture = _collect_verbose(q, plmonkeypatch, capfd)
    assert "unordered_files: false (reason: no capability)" in capture
    assert out.item() == df["a"].sum()


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_unordered_files_post_apply(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # File paths and missing columns go through each file's post-apply pipeline.
    plmonkeypatch.setenv("POLARS_MAX_CONCURRENT_SCANS", "4")
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")
    # Only parquet scans have a missing columns option.
    insert_missing = ext == "parquet"
    dfs = []
    for i, df in enumerate(_multiscan_unordered_frames()):
        path = tmp_path / f"{i:02}.{ext}"
        write(df.drop("f") if insert_missing and i == 5 else df, path)
        dfs.append(df.with_columns(path=pl.lit(str(path))))
    df = pl.concat(dfs).with_columns(normalize_path_separator_pl(pl.col("path")))

    kwargs: dict[str, Any] = {}
    if insert_missing:
        df = df.with_columns(
            pl.when(pl.col("f") == 5).then(None).otherwise(pl.col("f")).alias("f")
        )
        kwargs["missing_columns"] = "insert"
    lf = scan(tmp_path / f"*.{ext}", include_file_paths="path", **kwargs)
    # `f` is constant per file; `min` keeps the query order-agnostic.
    aggs = [pl.len(), pl.col("a").min(), pl.col("f").min()]
    q = lf.group_by("path").agg(aggs)

    out, capture = _collect_verbose(q, plmonkeypatch, capfd)

    _assert_files_order(capture, "unordered_files: true")
    assert_frame_equal(out.sort("path"), df.group_by("path").agg(aggs).sort("path"))
    assert_frame_equal(lf.sort("a").collect(engine="streaming"), df)


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_unordered_files_single_effective_source(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # With one file left to read there is nothing to interleave.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    sources, df = _multiscan_unordered_sources(
        write, ext, tmp_path / "flat", plmonkeypatch
    )

    capfd.readouterr()
    out = scan(sources[:1]).select(pl.col("a").sum()).collect(engine="streaming")
    assert "unordered_files: false (reason: single source)" in capfd.readouterr().err
    assert out.item() == df.filter(pl.col("f") == 0)["a"].sum()

    # The hive partition filter skips every file but one.
    hive = tmp_path / "hive"
    for i, frame in enumerate(df.partition_by("f", maintain_order=True)):
        (hive / f"f={i}").mkdir(parents=True)
        write(frame.drop("f"), hive / f"f={i}" / f"0.{ext}")
    lf = scan(hive, hive_partitioning=True)

    capfd.readouterr()
    out = (
        lf.filter(pl.col("f") == 3)
        .select(pl.col("a").sum())
        .collect(engine="streaming")
    )
    assert "unordered_files: false (reason: single source)" in capfd.readouterr().err
    assert out.item() == df.filter(pl.col("f") == 3)["a"].sum()

    capfd.readouterr()
    out = (
        lf.filter(pl.col("f") >= 3)
        .select(pl.col("a").sum())
        .collect(engine="streaming")
    )
    _assert_files_order(capfd.readouterr().err, "unordered_files: true")
    assert out.item() == df.filter(pl.col("f") >= 3)["a"].sum()


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_unordered_files_error(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sources, _ = _multiscan_unordered_sources(write, ext, tmp_path, plmonkeypatch)
    write(pl.DataFrame({"a": ["x"], "f": [0]}), sources[6])
    q = scan(sources).select(pl.col("a").sum())

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        with pytest.raises(pl.exceptions.SchemaError):
            q.collect(engine="streaming")
        capture = capfd.readouterr().err

    # The error must surface from the unordered path.
    _assert_files_order(capture, "unordered_files: true")


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_unordered_files_collect_all(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sources, df = _multiscan_unordered_sources(write, ext, tmp_path, plmonkeypatch)
    q = scan(sources).select(pl.col("a").sum())
    out = io.BytesIO()

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        _, head, count = pl.collect_all(
            [q.sink_parquet(out, lazy=True), q.head(10), q.select(pl.len())],
            engine="streaming",
        )
        capture = capfd.readouterr().err

    _assert_files_order(capture, "unordered_files: true")
    assert head.item() == df["a"].sum()
    assert count.item() == 1
    out.seek(0)
    assert pl.read_parquet(out).item() == df["a"].sum()


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_unordered_files_local_stays_ordered(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sources, df = _multiscan_unordered_sources(write, ext, tmp_path, plmonkeypatch)
    q = scan(sources).select(pl.col("a").sum())

    # Same query and sources; only the async gate flips.
    out, capture = _collect_verbose(q, plmonkeypatch, capfd)
    _assert_files_order(capture, "unordered_files: true")
    assert out.item() == df["a"].sum()

    # Local reads have no stragglers to hide, so files stay ordered.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    out, capture = _collect_verbose(q, plmonkeypatch, capfd)
    _assert_files_order(capture, "unordered_files: false (reason: not remote)")
    assert out.item() == df["a"].sum()


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_csv, pl.DataFrame.write_csv),
        (pl.scan_ndjson, pl.DataFrame.write_ndjson),
    ],
)
@pytest.mark.parametrize("max_bytes", ["1", "100", "1000000"])
def test_multiscan_max_concurrent_scan_bytes(
    scan: Any,
    write: Any,
    max_bytes: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_MAX_CONCURRENT_SCAN_BYTES", max_bytes)
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")

    dfs = [pl.DataFrame({"a": range(10 * i, 10 * i + 10)}) for i in range(5)]
    paths = [tmp_path / f"{i}.data" for i in range(5)]
    for df, path in zip(dfs, paths, strict=True):
        write(df, path)
    df = pl.concat(dfs)

    lf = scan(paths)
    assert_frame_equal(
        lf.with_row_index().filter(pl.col("a") % 3 == 0).collect(engine="streaming"),
        df.with_row_index().filter(pl.col("a") % 3 == 0),
    )
    assert_frame_equal(lf.slice(15, 20).collect(engine="streaming"), df.slice(15, 20))
    assert lf.select(pl.len()).collect(engine="streaming").item() == 50

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    # The filter runs as post work.
    pred = pl.col("a") % 3 == 0
    for q, expected in [(lf, df), (lf.filter(pred), df.filter(pred))]:
        capfd.readouterr()
        assert_frame_equal(q.collect(engine="streaming"), expected)
        log = capfd.readouterr().err.splitlines()

        acquired = [line for line in log if "acquired read bytes" in line]
        assert len(acquired) == 5
        assert len([line for line in log if "releasing read bytes" in line]) == 5
        if max_bytes == "1":
            # With one permit, the next file must wait for the current one to finish.
            active = 0
            for line in log:
                if "acquired read bytes" in line:
                    active += 1
                    assert active == 1
                elif "releasing read bytes" in line:
                    active -= 1


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
@pytest.mark.parametrize("force_post_apply", [False, True])
def test_multiscan_predicate_only_columns_not_emitted(
    tmp_path: Path,
    scan: Any,
    write: Any,
    force_post_apply: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    if force_post_apply:
        plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")

    dfs = [
        pl.DataFrame(
            {
                "a": range(i * 10, i * 10 + 10),
                "b": [x % 3 for x in range(10)],
                "c": [f"s{x}" for x in range(10)],
            }
        )
        for i in range(3)
    ]
    paths = [tmp_path / f"{i}" for i in range(3)]
    for df, path in zip(dfs, paths, strict=True):
        write(df, path)
    df = pl.concat(dfs)

    lf = scan(paths)
    pred = pl.col("b") == 1

    def check(q: pl.LazyFrame, expected: pl.DataFrame) -> None:
        assert_frame_equal(q.collect(engine="streaming"), expected)

    # CSV, IPC and NDJSON already apply these predicates after reading.
    if not force_post_apply or scan is pl.scan_parquet:
        check(lf.filter(pred).select("a", "c"), df.filter(pred).select("a", "c"))
        # Reordered
        check(lf.filter(pred).select("c", "a"), df.filter(pred).select("c", "a"))
        check(lf.filter(pred).select("c"), df.filter(pred).select("c"))
        # Predicate on several columns, some of them selected.
        p2 = (pl.col("b") == 1) & (pl.col("a") > 5)
        check(lf.filter(p2).select("c"), df.filter(p2).select("c"))
        # Predicate that is not a conjunction of single-column predicates.
        p4 = (pl.col("b") == 1) | (pl.col("a") > 25)
        check(lf.filter(p4).select("c"), df.filter(p4).select("c"))
        p5 = pl.col("a") % 2 == pl.col("b")
        check(lf.filter(p5).select("c"), df.filter(p5).select("c"))
        check(lf.filter(pred).select("a"), df.filter(pred).select("a"))
        # Predicate that no row passes
        p3 = pl.col("b") > 5
        check(lf.filter(p3).select("a"), df.filter(p3).select("a"))

    # Slices after the filter, and before.
    check(
        lf.filter(pred).select("a", "c").slice(2, 3),
        df.filter(pred).select("a", "c").slice(2, 3),
    )
    check(
        lf.filter(pred).select("a", "c").tail(4),
        df.filter(pred).select("a", "c").tail(4),
    )
    check(
        lf.head(15).filter(pred).select("a", "c"),
        df.head(15).filter(pred).select("a", "c"),
    )
    check(
        lf.slice(-12, 7).filter(pred).select("a", "c"),
        df.slice(-12, 7).filter(pred).select("a", "c"),
    )

    # Row index
    check(
        lf.with_row_index("i").filter(pred).select("c", "a"),
        df.with_row_index("i").filter(pred).select("c", "a"),
    )
    check(
        lf.with_row_index("i").filter(pred).select("i", "a"),
        df.with_row_index("i").filter(pred).select("i", "a"),
    )
    pi = pl.col("i") % 4 == 0
    check(
        lf.with_row_index("i").filter(pi).select("c", "a"),
        df.with_row_index("i").filter(pi).select("c", "a"),
    )
    check(
        lf.with_row_index("i", offset=5).filter(pi & pred).select("a"),
        df.with_row_index("i", offset=5).filter(pi & pred).select("a"),
    )

    # File paths
    lf_fp = scan(paths, include_file_paths="f")
    df_fp = pl.concat(
        [
            d.with_columns(pl.lit(str(p)).alias("f"))
            for d, p in zip(dfs, paths, strict=True)
        ]
    ).with_columns(normalize_path_separator_pl(pl.col("f")))
    pf = pl.col("f").str.ends_with("1")
    check(lf_fp.filter(pf).select("a", "c"), df_fp.filter(pf).select("a", "c"))
    check(
        lf_fp.filter(pf & pred).select("c", "f"),
        df_fp.filter(pf & pred).select("c", "f"),
    )
    check(
        lf_fp.with_row_index("i").filter(pf & pred).select("c", "f"),
        df_fp.with_row_index("i").filter(pf & pred).select("c", "f"),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_parquet, pl.DataFrame.write_parquet),
        (pl.scan_ipc, pl.DataFrame.write_ipc),
    ],
)
@pytest.mark.parametrize("force_post_apply", [False, True])
def test_multiscan_predicate_only_columns_hive(
    tmp_path: Path,
    scan: Any,
    write: Any,
    force_post_apply: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    if force_post_apply:
        plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")

    dfs = []
    for h in range(3):
        d = tmp_path / f"h={h}"
        d.mkdir()
        df = pl.DataFrame({"a": [h * 10 + x for x in range(6)], "b": [0, 1] * 3})
        write(df, d / "0")
        dfs.append(df.with_columns(h=pl.lit(h, dtype=pl.Int64)))
    df = pl.concat(dfs)

    lf = scan(tmp_path, hive_partitioning=True)

    h_gt0 = pl.col("h") > 0
    b1 = pl.col("b") == 1
    for q, e in [
        (lf.filter(h_gt0).select("a", "b"), df.filter(h_gt0).select("a", "b")),
        (lf.filter(h_gt0 & b1).select("a"), df.filter(h_gt0 & b1).select("a")),
        (
            lf.filter((pl.col("h") != 1) | b1).select("a"),
            df.filter((pl.col("h") != 1) | b1).select("a"),
        ),
        (lf.filter(b1).select("h", "a"), df.filter(b1).select("h", "a")),
        (
            lf.with_row_index().filter(pl.col("h") == 2).select("a", "index"),
            df.with_row_index().filter(pl.col("h") == 2).select("a", "index"),
        ),
    ]:
        assert_frame_equal(q.collect(engine="streaming"), e, check_row_order=False)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("scan", "write"),
    [
        (pl.scan_parquet, pl.DataFrame.write_parquet),
        (pl.scan_ipc, pl.DataFrame.write_ipc),
    ],
)
@pytest.mark.parametrize("force_post_apply", [False, True])
def test_multiscan_predicate_only_columns_differing_schemas(
    tmp_path: Path,
    scan: Any,
    write: Any,
    force_post_apply: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    if force_post_apply:
        plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")

    b_dtype = pl.Int8 if scan is pl.scan_parquet else pl.Int64
    dfs = [
        pl.DataFrame({"a": [1, 2, 3, 4], "b": [1, 0, 1, 0], "c": ["w", "x", "y", "z"]}),
        # Columns in a different order, and `b` has another (castable) dtype.
        pl.DataFrame(
            {
                "c": ["p", "q", "r"],
                "b": pl.Series([1, 1, 0], dtype=b_dtype),
                "a": [5, 6, 7],
            }
        ),
    ]
    paths = [tmp_path / "0", tmp_path / "1"]
    for df, path in zip(dfs, paths, strict=True):
        write(df, path)

    cast_options = pl.ScanCastOptions(integer_cast="upcast")
    is_parquet = scan is pl.scan_parquet
    lf = scan(paths, **({"cast_options": cast_options} if is_parquet else {}))
    expected = pl.concat([d.select("a", "b", "c").cast({"b": pl.Int64}) for d in dfs])
    pred = pl.col("b") == 1

    assert_frame_equal(
        lf.filter(pred).select("c", "a").collect(engine="streaming"),
        expected.filter(pred).select("c", "a"),
    )

    if scan is pl.scan_parquet:
        # Column `c` is missing from the second file.
        write(dfs[1].drop("c"), paths[1])
        lf = scan(paths, missing_columns="insert", cast_options=cast_options)
        expected = pl.concat(
            [
                d.select("a", "b", "c").cast({"b": pl.Int64})
                for d in [dfs[0], dfs[1].with_columns(c=pl.lit(None, dtype=pl.String))]
            ]
        )
        for p in [pl.col("c").is_null(), pl.col("c").is_null() | (pl.col("b") == 1)]:
            assert_frame_equal(
                lf.filter(p).select("a").collect(engine="streaming"),
                expected.filter(p).select("a"),
            )
            assert_frame_equal(
                lf.filter(p).select("b", "a").collect(engine="streaming"),
                expected.filter(p).select("b", "a"),
            )


@pytest.mark.write_disk
@pytest.mark.parametrize("force_post_apply", [False, True])
def test_multiscan_predicate_only_columns_parquet_rest_predicate(
    tmp_path: Path,
    force_post_apply: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    if force_post_apply:
        plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")

    n = 1000
    df = pl.DataFrame(
        {
            "a": range(n),
            "b": [x % 7 for x in range(n)],
            "c": [f"s{x}" for x in range(n)],
            "d": [x % 5 for x in range(n)],
            "e": [x * 2 for x in range(n)],
        }
    )
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=100)
    lf = pl.scan_parquet(path)

    # `b`: column predicate only; `d`: rest predicate only; `a`: both.
    preds = [
        (pl.col("b") == 1)
        & (pl.col("a") > 50)
        & ((pl.col("a") + pl.col("d")) % 3 == 0),
        (pl.col("b") < 3) & ((pl.col("d") == pl.col("b")) | (pl.col("a") < 10)),
        (pl.col("b") == 2) & (pl.col("d") + pl.col("e") > 100),
    ]
    for p in preds:
        for cols in [["c"], ["c", "e"], ["e", "a"], ["c", "a"]]:
            assert_frame_equal(
                lf.filter(p).select(cols).collect(engine="streaming"),
                df.filter(p).select(cols),
            )


@pytest.mark.write_disk
@pytest.mark.parametrize("dtype", [pl.Int32, pl.Int64])
def test_multiscan_predicate_only_integer_is_null(
    tmp_path: Path, dtype: pl.DataType
) -> None:
    df = pl.DataFrame(
        {"a": range(12), "b": [1, None, 2, None, 3, 4, 5, 6, None, None, None, None]},
        schema_overrides={"b": dtype},
    )
    path = tmp_path / "data.parquet"
    df.write_parquet(path, row_group_size=4)
    lf = pl.scan_parquet(path, parallel="prefiltered", use_statistics=False)
    predicate = pl.col("b").is_null()

    assert_frame_equal(
        lf.filter(predicate).select("a").collect(engine="streaming"),
        df.filter(predicate).select("a"),
    )
    assert_frame_equal(
        lf.filter(predicate).select("a", "b").collect(engine="streaming"),
        df.filter(predicate).select("a", "b"),
    )

    rest = (pl.col("a") + pl.col("b").fill_null(0)) % 2 == 0
    assert_frame_equal(
        lf.filter(predicate & rest).select("a").collect(engine="streaming"),
        df.filter(predicate & rest).select("a"),
    )
    assert_frame_equal(
        lf.head(2).filter(predicate).select("a").collect(engine="streaming"),
        df.head(2).filter(predicate).select("a"),
    )


@pytest.mark.write_disk
def test_multiscan_predicate_only_parquet_select_file_path(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"b": [0, 1, 0, 0, 1, 1]}).write_parquet(path, row_group_size=2)
    out = (
        pl.scan_parquet(
            path,
            include_file_paths="path",
            parallel="prefiltered",
            use_statistics=False,
        )
        .filter(pl.col("b") == 1)
        .select("path")
        .collect(engine="streaming")
    )
    assert_frame_equal(
        out,
        pl.DataFrame({"path": [str(path)] * 3}).with_columns(
            normalize_path_separator_pl(pl.col("path"))
        ),
    )


@pytest.mark.write_disk
def test_multiscan_predicate_only_columns_missing_column_raises(
    tmp_path: Path,
) -> None:
    pl.DataFrame({"a": [1, 2], "b": [1, 2]}).write_parquet(tmp_path / "0")
    pl.DataFrame({"a": [3, 4]}).write_parquet(tmp_path / "1")

    lf = pl.scan_parquet([tmp_path / "0", tmp_path / "1"])
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        lf.filter(pl.col("b") > 1).select("a").collect(engine="streaming")


def _post_ops_variants(capture: str) -> set[str]:
    return set(re.findall(r"ApplyExtraOps::(\w+)", capture))


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
def test_multiscan_post_column_only_ops(
    tmp_path: Path,
    scan: Any,
    write: Any,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    dfs = [
        pl.DataFrame(
            {
                "a": range(i * 30, (i + 1) * 30),
                "b": [x % 4 for x in range(30)],
                "c": [f"s{i}_{x}" for x in range(30)],
            }
        )
        for i in range(3)
    ]
    paths = [tmp_path / f"{i}" for i in range(3)]
    for df, path in zip(dfs, paths, strict=True):
        if scan is pl.scan_parquet:
            # Several morsels per file.
            df.write_parquet(path, row_group_size=7)
        else:
            write(df, path)
    df = pl.concat(dfs)
    df_fp = pl.concat(
        [d.with_columns(f=pl.lit(str(p))) for d, p in zip(dfs, paths, strict=True)]
    ).with_columns(normalize_path_separator_pl(pl.col("f")))

    def check(q: pl.LazyFrame, expected: pl.DataFrame, variant: str) -> None:
        out, capture = _collect_verbose(q, plmonkeypatch, capfd)
        assert_frame_equal(out, expected)
        assert _post_ops_variants(capture) == {variant}

    lf = scan(paths)
    # The CSV reader emits the columns in projection order.
    reorder = "Noop" if scan is pl.scan_csv else "Columns"
    check(lf.select("c", "a"), df.select("c", "a"), reorder)
    check(lf.select("a", "c"), df.select("a", "c"), "Noop")

    lf_fp = scan(paths, include_file_paths="f")
    check(lf_fp.select("f", "c", "a"), df_fp.select("f", "c", "a"), "Columns")

    # Row-level work keeps the post stage.
    pred = pl.col("b") == 1
    pushdown = (
        scan is pl.scan_parquet
        and os.environ.get("POLARS_FORCE_EMPTY_READER_CAPABILITIES") != "1"
    )
    check(
        lf.filter(pred).select("c", "a"),
        df.filter(pred).select("c", "a"),
        "Columns" if pushdown else "Initialized",
    )

    # The reader does the slice and row index.
    if scan is pl.scan_parquet:
        variant = "Columns" if pushdown else "Initialized"
        check(
            lf.select("c", "a").slice(20, 50),
            df.select("c", "a").slice(20, 50),
            variant,
        )
        # A row index only reaches the scan together with a predicate.
        check(
            lf.with_row_index().filter(pred).select("c", "index", "a"),
            df.with_row_index().filter(pred).select("c", "index", "a"),
            variant,
        )


@pytest.mark.write_disk
def test_multiscan_post_column_only_ops_hive_missing(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    dfs = []
    for h in range(3):
        (tmp_path / f"h={h}").mkdir()
        df = pl.DataFrame({"a": range(h * 10, h * 10 + 10), "b": [h] * 10})
        df.write_parquet(tmp_path / f"h={h}" / "0.parquet", row_group_size=4)
        dfs.append(df.with_columns(h=pl.lit(h, dtype=pl.Int64)))
    df = pl.concat(dfs)

    def check(
        q: pl.LazyFrame, expected: pl.DataFrame, variant: str = "Columns"
    ) -> None:
        out, capture = _collect_verbose(q, plmonkeypatch, capfd)
        assert_frame_equal(out, expected)
        assert _post_ops_variants(capture) == {variant}

    lf = pl.scan_parquet(tmp_path, hive_partitioning=True)
    check(lf.select("h", "a"), df.select("h", "a"))
    # File skipping drops the predicate, leaving the narrowing.
    pred = pl.col("h") > 0
    check(lf.filter(pred).select("b", "a"), df.filter(pred).select("b", "a"))
    # Narrowing to the columns as read changes nothing.
    check(lf.filter(pred).select("a", "b"), df.filter(pred).select("a", "b"), "Noop")

    # Column `b` is missing from the second file.
    paths = [tmp_path / "0.parquet", tmp_path / "1.parquet"]
    pl.DataFrame({"a": [1, 2], "b": [3, 4]}).write_parquet(paths[0])
    pl.DataFrame({"a": [5, 6]}).write_parquet(paths[1])
    check(
        pl.scan_parquet(paths, missing_columns="insert").select("b", "a"),
        pl.DataFrame({"b": [3, 4, None, None], "a": [1, 2, 5, 6]}),
    )


@pytest.mark.write_disk
def test_multiscan_post_column_only_ops_mapped(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Mapped projections run in post.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")

    def field(name: str, dtype: pa.DataType, field_id: int) -> pa.Field:
        return pa.field(name, dtype, metadata={b"PARQUET:field_id": str(field_id)})

    path = tmp_path / "0.parquet"
    file_schema = pa.schema([field("old", pa.int32(), 1), field("b", pa.int64(), 2)])
    pq.write_table(pa.table({"old": [1, 2], "b": [3, 4]}, schema=file_schema), path)

    def check(
        table_schema: pa.Schema, expected: pl.DataFrame, variant: str, **kwargs: Any
    ) -> None:
        lf = pl.scan_parquet(
            path,
            schema=pl.DataFrame(table_schema.empty_table()).schema,
            _column_mapping=("iceberg-column-mapping", table_schema),
            **kwargs,
        )
        out, capture = _collect_verbose(lf.select("b", "new"), plmonkeypatch, capfd)
        assert_frame_equal(out, expected)
        assert _post_ops_variants(capture) == {variant}

    # Rename only.
    check(
        pa.schema([field("new", pa.int32(), 1), field("b", pa.int64(), 2)]),
        pl.DataFrame(
            {"b": [3, 4], "new": [1, 2]}, schema={"b": pl.Int64, "new": pl.Int32}
        ),
        "Columns",
    )
    # A rename over a cast is row-level work.
    check(
        pa.schema([field("new", pa.int64(), 1), field("b", pa.int64(), 2)]),
        pl.DataFrame({"b": [3, 4], "new": [1, 2]}),
        "Initialized",
        cast_options=pl.ScanCastOptions(integer_cast="upcast"),
    )

    # A failing cast on a dropped column still raises.
    path = tmp_path / "t.parquet"
    file_schema = pa.schema(
        [field("a", pa.int64(), 1), field("t", pa.timestamp("us"), 2)]
    )
    pq.write_table(
        pa.table({"a": [1], "t": [datetime(3000, 1, 1)]}, schema=file_schema), path
    )
    table_schema = pa.schema(
        [field("a", pa.int64(), 1), field("t", pa.timestamp("ns"), 2)]
    )
    q = (
        pl.scan_parquet(
            path,
            schema=pl.DataFrame(table_schema.empty_table()).schema,
            cast_options=pl.ScanCastOptions(datetime_cast="microsecond-upcast"),
            _column_mapping=("iceberg-column-mapping", table_schema),
            _hive_partitions=pl.DataFrame({"h": [1]}),
        )
        .filter(pl.col("h") > 0)
        .select("a")
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect(
            engine="streaming",
            optimizations=pl.QueryOptFlags(projection_pushdown=False),
        )


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_FILES_SCAN_AND_WRITE)
def test_multiscan_post_column_only_ops_unordered(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sources, _ = _multiscan_unordered_sources(write, ext, tmp_path, plmonkeypatch)
    lf = scan(sources, include_file_paths="p")

    q = lf.group_by("p").agg(pl.col("a").sum(), pl.col("f").max())
    out, capture = _collect_verbose(q, plmonkeypatch, capfd)
    _assert_files_order(capture, "unordered_files: true")
    assert _post_ops_variants(capture) == {"Columns"}
    # Each file's path lands on that file's rows.
    expected = (
        pl.concat(
            [
                d.with_columns(p=pl.lit(str(path)))
                for d, path in zip(_multiscan_unordered_frames(), sources, strict=True)
            ]
        )
        .with_columns(normalize_path_separator_pl(pl.col("p")))
        .group_by("p")
        .agg(pl.col("a").sum(), pl.col("f").max())
    )
    assert_frame_equal(out, expected, check_row_order=False)


def _write_files(
    tmp_path: Path, dfs: list[pl.DataFrame], write: Any, row_group_size: int = 7
) -> list[Path]:
    paths = [tmp_path / f"{i}" for i in range(len(dfs))]
    for df, path in zip(dfs, paths, strict=True):
        if write is pl.DataFrame.write_parquet:
            df.write_parquet(path, row_group_size=row_group_size)
        else:
            write(df, path)
    return paths


def _post_frames(sizes: list[int]) -> list[pl.DataFrame]:
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    return [
        pl.DataFrame(
            {"a": range(s, s + n), "b": [x % 5 for x in range(n)]},
            schema={"a": pl.Int64, "b": pl.Int64},
        )
        for s, n in zip(starts, sizes, strict=True)
    ]


@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write"), SCAN_AND_WRITE_FUNCS)
@pytest.mark.parametrize("max_concurrent_scans", ["1", "2", "8"])
def test_multiscan_ordered_post_queue(
    tmp_path: Path,
    scan: Any,
    write: Any,
    max_concurrent_scans: str,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_MAX_CONCURRENT_SCANS", max_concurrent_scans)
    # Predicate, row index and slice run in post.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")

    dfs = _post_frames([40, 1, 0, 95, 3, 61])
    paths = _write_files(tmp_path, dfs, write)
    if scan in (pl.scan_csv, pl.scan_ndjson):
        lf = scan(paths, schema=dfs[0].schema)
    else:
        lf = scan(paths)
    df = pl.concat(dfs)

    pred = pl.col("b") != 2
    for q, expected in [
        (lf.filter(pred), df.filter(pred)),
        (lf.with_row_index().filter(pred), df.with_row_index().filter(pred)),
        (lf.slice(30, 120), df.slice(30, 120)),
        # Ends in a middle file.
        (lf.slice(30, 60), df.slice(30, 60)),
        (lf.filter(pred).head(50), df.filter(pred).head(50)),
    ]:
        out, capture = _collect_verbose(q, plmonkeypatch, capfd)
        assert_frame_equal(out, expected)
        assert capture.count("[PostQueue]: ordered") == 1


@pytest.mark.write_disk
def test_multiscan_ordered_post_queue_mixed_files(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    dfs = _post_frames([30, 25, 0, 41, 12])
    paths = _write_files(tmp_path, dfs, pl.DataFrame.write_parquet, row_group_size=5)

    # File 1 starts the queue. Later files must stay in order even without deletes.
    deletes = {1: [3, 4, 5, 6, 24], 3: [0, 9, 10, 11, 40]}
    delete_paths = {}
    for i, positions in deletes.items():
        delete_paths[i] = [str(tmp_path / f"delete_{i}")]
        pl.DataFrame({"file_path": "", "pos": positions}).write_parquet(
            delete_paths[i][0]
        )
    lf = pl.scan_parquet(
        paths,
        _deletion_files=("iceberg", (delete_paths, {})),  # type: ignore[arg-type]
    )
    expected = pl.concat(
        [
            df.with_row_index("i")
            .filter(~pl.col("i").is_in(deletes.get(i, [])))
            .drop("i")
            for i, df in enumerate(dfs)
        ]
    )

    for q, exp in [
        (lf.select("b", "a"), expected.select("b", "a")),
        (lf.with_row_index(), expected.with_row_index()),
    ]:
        out, capture = _collect_verbose(q, plmonkeypatch, capfd)
        assert_frame_equal(out, exp)
        assert "Initialized" in _post_ops_variants(capture)
        assert capture.count("[PostQueue]: ordered") == 1


@pytest.mark.write_disk
@pytest.mark.parametrize("with_row_index", [False, True])
def test_multiscan_ordered_post_queue_errors(
    tmp_path: Path, with_row_index: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_MAX_CONCURRENT_SCANS", "2")

    def scan_csv(dfs: list[pl.DataFrame], ragged: int | None = None) -> pl.LazyFrame:
        paths = _write_files(tmp_path, dfs, pl.DataFrame.write_csv)
        if ragged is not None:
            paths[ragged].write_text("a,s\n1,1,1\n")
        lf = pl.scan_csv(paths, schema={"a": pl.Int64, "s": pl.String})
        return lf.with_row_index() if with_row_index else lf

    dfs = [pl.DataFrame({"a": range(100), "s": ["1"] * 100}) for _ in range(6)]

    dfs_bad = [*dfs[:3], dfs[3].with_columns(s=pl.lit("x")), *dfs[4:]]
    q = scan_csv(dfs_bad).filter(pl.col("s").cast(pl.Int64) > 0)
    for _ in range(5):
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect(engine="streaming")

    # The ragged file fails before its first morsel.
    q = scan_csv(dfs, ragged=3).filter(pl.col("a") > 0)
    for _ in range(5):
        with pytest.raises(pl.exceptions.ComputeError):
            q.collect(engine="streaming")

    # The cast in file 3 should surface before the reader error in file 4.
    q = scan_csv(dfs_bad, ragged=4).filter(pl.col("s").cast(pl.Int64) > 0)
    for _ in range(5):
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect(engine="streaming")


@pytest.mark.write_disk
def test_multiscan_ordered_post_queue_start_error(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")
    dfs = _post_frames([20] * 6)
    dfs[4] = dfs[4].drop("b")
    lf = pl.scan_parquet(_write_files(tmp_path, dfs, pl.DataFrame.write_parquet))
    for _ in range(5):
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            lf.filter(pl.col("b") != 2).collect(engine="streaming")

    # File 1's cast error should win over file 4's missing column.
    dfs[1] = dfs[1].with_columns(b=-pl.col("b") - 1)
    lf = pl.scan_parquet(_write_files(tmp_path, dfs, pl.DataFrame.write_parquet))
    for _ in range(5):
        with pytest.raises(pl.exceptions.InvalidOperationError):
            lf.filter(pl.col("b").cast(pl.UInt8) != 2).collect(engine="streaming")


@pytest.mark.write_disk
def test_multiscan_ordered_post_queue_phases(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    dfs = _post_frames([60, 0, 45, 80, 7])
    paths = _write_files(tmp_path, dfs, pl.DataFrame.write_csv)
    lf = pl.scan_csv(paths, schema=dfs[0].schema)
    df = pl.concat(dfs)

    # Predicates on CSV files run in post.
    pred = pl.col("b") != 2
    lf, df = lf.filter(pred), df.filter(pred)
    lf2 = lf.select(pl.col("a") * 10, "b")
    df2 = df.select(pl.col("a") * 10, "b")

    # Without common-subplan elimination, each side is its own scan with its own queue.
    no_cse = pl.QueryOptFlags(comm_subplan_elim=False)
    for q, expected, check_row_order in [
        (pl.concat([lf, lf2]), pl.concat([df, df2]), True),
        (lf.merge_sorted(lf2, key="a"), df.merge_sorted(df2, key="a"), True),
        (lf.join(lf2, on="b"), df.join(df2, on="b"), False),
    ]:
        out, capture = _collect_verbose(q, plmonkeypatch, capfd, no_cse)
        assert_frame_equal(out, expected, check_row_order=check_row_order)
        assert capture.count("[PostQueue]: ordered") == 2

    q = lf.select(pl.col("a").cum_sum()).head(5)
    assert_frame_equal(
        q.collect(engine="streaming"), df.select(pl.col("a").cum_sum()).head(5)
    )


@pytest.mark.write_disk
def test_multiscan_ordered_post_queue_one_thread(tmp_path: Path) -> None:
    dfs = _post_frames([60, 0, 45, 80, 7])
    paths = _write_files(tmp_path, dfs, pl.DataFrame.write_csv)
    df = pl.concat(dfs)
    df.filter(pl.col("b") != 2).write_parquet(tmp_path / "expected")

    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            f"""\
import os
os.environ["POLARS_MAX_THREADS"] = "1"

import polars as pl
from polars.testing import assert_frame_equal

assert pl.thread_pool_size() == 1
paths = {[str(p) for p in paths]!r}
expected = pl.read_parquet({str(tmp_path / "expected")!r})
schema = {{"a": pl.Int64, "b": pl.Int64}}
out = pl.scan_csv(paths, schema=schema).filter(pl.col("b") != 2).collect(engine="streaming")
assert_frame_equal(out, expected)
print("OK", end="")
""",
        ],
    )
    assert out == b"OK"


# IPC leaves every filter to post work; Parquet with `parallel="columns"` filters in the
# reader and again in post. Small batches give each file several morsels.
UNORDERED_POST_SCAN_AND_WRITE = [
    pytest.param(
        pl.scan_ipc,
        partial(pl.DataFrame.write_ipc, record_batch_size=7),
        "ipc",
        id="ipc",
    ),
    pytest.param(
        partial(pl.scan_parquet, parallel="columns"),
        partial(pl.DataFrame.write_parquet, row_group_size=7),
        "parquet",
        id="parquet",
    ),
]


def _ran_unordered(capture: str) -> bool:
    _assert_files_order(capture, "unordered_files: true")
    return "unordered_files: true" in capture


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(("scan", "write", "ext"), UNORDERED_POST_SCAN_AND_WRITE)
def test_multiscan_unordered_post_queue(
    scan: Any,
    write: Any,
    ext: str,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    sources, df = _multiscan_unordered_sources(write, ext, tmp_path, plmonkeypatch)
    lf = scan(sources)
    pred = pl.col("a") % 3 == 0
    aggs = [pl.col("a").sum(), pl.len()]

    out, capture = _collect_verbose(lf.filter(pred).select(aggs), plmonkeypatch, capfd)
    assert_frame_equal(out, df.filter(pred).select(aggs))
    if _ran_unordered(capture):
        assert "Initialized" in _post_ops_variants(capture)
        assert capture.count("[PostQueue]: unordered") == 1

    # A join of two scans, each with its own queue.
    q = lf.filter(pred).join(lf.filter(pl.col("a") % 2 == 0), on="a").select(aggs)
    no_cse = pl.QueryOptFlags(comm_subplan_elim=False)
    out, capture = _collect_verbose(q, plmonkeypatch, capfd, no_cse)
    assert_frame_equal(out, df.filter(pl.col("a") % 6 == 0).select(aggs))
    if _ran_unordered(capture):
        assert capture.count("[PostQueue]: unordered") == 2

    # Early stop.
    batches = []

    def stop(batch: pl.DataFrame) -> bool:
        batches.append(batch)
        return True

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        lf.filter(pred).sink_batches(
            stop, chunk_size=1, maintain_order=False, engine="streaming"
        )
        _assert_files_order(capfd.readouterr().err, "unordered_files: true")
    assert len(batches) == 1
    assert batches[0].height == 1
    assert batches[0]["a"].item() % 3 == 0


@pytest.mark.slow
@pytest.mark.write_disk
def test_multiscan_unordered_post_queue_error(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # IPC leaves the filter to post work, so file 6 fails in its post work.
    write = partial(pl.DataFrame.write_ipc, record_batch_size=7)
    sources, _ = _multiscan_unordered_sources(write, "ipc", tmp_path, plmonkeypatch)
    for i, path in enumerate(sources):
        write(pl.read_ipc(path).with_columns(s=pl.lit("x" if i == 6 else "1")), path)
    q = (
        pl.scan_ipc(sources)
        .filter(pl.col("s").cast(pl.Int64) > 0)
        .select(pl.col("a").sum())
    )

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect(engine="streaming")
        capture = capfd.readouterr().err

    _assert_files_order(capture, "unordered_files: true")
    assert "scan_source_idx: 6, ApplyExtraOps::Initialized" in capture


@pytest.mark.slow
@pytest.mark.write_disk
def test_multiscan_unordered_post_queue_releases_slot(tmp_path: Path) -> None:
    # A file's slot is released when its reader is done, so with a paused consumer more
    # files than slots start while their post work waits on the consumer.
    dfs = [
        pl.select(a=pl.int_range(i * 32, (i + 1) * 32), f=pl.lit(i, dtype=pl.Int64))
        for i in range(16)
    ]
    paths = _write_files(
        tmp_path, dfs, partial(pl.DataFrame.write_ipc, record_batch_size=7)
    )

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""\
import os
import sys
import time
os.environ.update(
    POLARS_MAX_THREADS="2",
    POLARS_MAX_CONCURRENT_SCANS="2",
    POLARS_FORCE_ASYNC="1",
    POLARS_VERBOSE="1",
)

import polars as pl

assert pl.thread_pool_size() == 2
batches = []

def accept(batch):
    if not batches:
        time.sleep(0.3)
        print("first batch accepted", file=sys.stderr, flush=True)
    batches.append(batch)

pl.scan_ipc({[str(p) for p in paths]!r}).filter(pl.col("a") % 3 == 0).sink_batches(
    accept, maintain_order=False, engine="streaming"
)
assert sorted(pl.concat(batches)["a"]) == list(range(0, 16 * 32, 3))
print("OK", end="")
""",
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert out.stdout == b"OK"

    capture = out.stderr.decode()
    if _ran_unordered(capture):
        paused = capture.split("first batch accepted")[0]
        assert paused.count("received reader") > 2
