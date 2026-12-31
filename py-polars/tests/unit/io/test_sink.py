from __future__ import annotations

import gzip
import io
import os
import re
import subprocess
import sys
import threading
import time
from functools import partial
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import pyarrow.ipc
import pytest

import polars as pl
from polars.exceptions import ComputeError, InvalidOperationError
from polars.testing import assert_frame_equal
from tests.unit.io.conftest import format_file_uri

if TYPE_CHECKING:
    from polars._typing import EngineType
    from polars.io.partition import SinkedPath, SinkedPathsCallbackArgs
    from tests.conftest import PlMonkeyPatch


SINKS = [
    (pl.scan_ipc, pl.LazyFrame.sink_ipc),
    (pl.scan_parquet, pl.LazyFrame.sink_parquet),
    (pl.scan_csv, pl.LazyFrame.sink_csv),
    (pl.scan_ndjson, pl.LazyFrame.sink_ndjson),
]


@pytest.mark.parametrize(("scan", "sink"), SINKS)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.write_disk
def test_mkdir(tmp_path: Path, scan: Any, sink: Any, engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],
        }
    )

    with pytest.raises(FileNotFoundError):
        sink(df.lazy(), tmp_path / "a" / "b" / "c" / "file", engine=engine)

    f = tmp_path / "a" / "b" / "c" / "file2"
    sink(df.lazy(), f, mkdir=True)

    assert_frame_equal(scan(f).collect(), df)


def test_write_mkdir(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],
        }
    )

    with pytest.raises(FileNotFoundError):
        df.write_parquet(tmp_path / "a" / "b" / "c" / "file")

    f = tmp_path / "a" / "b" / "c" / "file2"
    df.write_parquet(f, mkdir=True)

    assert_frame_equal(pl.read_parquet(f), df)


skip_if_permissions_unenforced = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="file permissions are not enforced here",
)


def _read_only_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A read-only directory, reachable by a relative path from the working directory.

    Paths over 88 characters are truncated out of IO error messages, which `tmp_path`
    alone already exceeds on some platforms. Sinking relative to it keeps the paths
    short enough that the assertions below see them in full.
    """
    d = tmp_path / "read-only"
    d.mkdir()
    d.chmod(0o555)
    monkeypatch.chdir(tmp_path)
    return Path("read-only")


@skip_if_permissions_unenforced
@pytest.mark.write_disk
def test_mkdir_permission_denied_names_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    d = _read_only_dir(tmp_path, monkeypatch) / "a"

    with pytest.raises(PermissionError) as exc_info:
        df.lazy().sink_parquet(d / "file", mkdir=True)

    # The directory that could not be created, not the file underneath it.
    assert str(exc_info.value).endswith(str(d))


@skip_if_permissions_unenforced
@pytest.mark.write_disk
def test_partitioned_mkdir_permission_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The partitioned sink must report why the directory could not be made.

    It used to discard that error and let the file open fail afterwards, reporting a
    missing directory instead of the permissions that stopped it being created.
    """
    df = pl.DataFrame({"a": [1, 2, 3]})
    base = _read_only_dir(tmp_path, monkeypatch) / "a"

    with pytest.raises(PermissionError) as exc_info:
        df.lazy().sink_parquet(pl.PartitionBy(base, key="a"))

    # A partition directory, not a file inside one - opening the file is what used to
    # raise, and it named `<base>/a=<key>/<part>.parquet`. Which key fails first is not
    # deterministic.
    assert re.search(rf"{re.escape(str(base))}/a=\d+$", str(exc_info.value))


@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.write_disk
def test_mkdir_resolves_homedir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partitioned: bool
) -> None:
    """`mkdir` must create the resolved directory, not a literal `~`."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Any literal `~` is created relative to the working directory, so keep that inside
    # `tmp_path` - a regression must not leave one behind in the repository.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    df = pl.DataFrame({"a": [1, 2, 3]})

    if partitioned:
        df.lazy().sink_parquet(pl.PartitionBy("~/sink-homedir", key="a"))
        out = pl.read_parquet(tmp_path / "sink-homedir").sort("a")
    else:
        df.lazy().sink_parquet("~/sink-homedir/file.parquet", mkdir=True)
        out = pl.read_parquet(tmp_path / "sink-homedir" / "file.parquet")

    assert_frame_equal(out, df)
    assert not (cwd / "~").exists()


@pytest.mark.parametrize(("scan", "sink"), SINKS)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.write_disk
def test_lazy_sinks(tmp_path: Path, scan: Any, sink: Any, engine: EngineType) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    lf1 = sink(df.lazy(), tmp_path / "a", lazy=True)
    lf2 = sink(df.lazy(), tmp_path / "b", lazy=True)

    assert not Path(tmp_path / "a").exists()
    assert not Path(tmp_path / "b").exists()

    pl.collect_all([lf1, lf2], engine=engine)

    assert_frame_equal(scan(tmp_path / "a").collect(), df)
    assert_frame_equal(scan(tmp_path / "b").collect(), df)


@pytest.mark.parametrize(
    "sink",
    [
        pl.LazyFrame.sink_ipc,
        pl.LazyFrame.sink_parquet,
        pl.LazyFrame.sink_csv,
        pl.LazyFrame.sink_ndjson,
    ],
)
@pytest.mark.write_disk
def test_double_lazy_error(sink: Any) -> None:
    df = pl.DataFrame({})

    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match="cannot create a sink on top of another sink",
    ):
        sink(sink(df.lazy(), "a", lazy=True), "b")


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lazy_sink_as_input_error_29910(engine: EngineType) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    sink = df.lazy().sink_parquet("a.parquet", lazy=True)

    for q in [
        sink.select(pl.len()),
        sink.cache().select(pl.len()),
        pl.concat([sink, sink]),
        sink.join(df.lazy(), how="cross"),
        sink.join(df.lazy(), left_on=pl.lit(1), right_on="a", how="left"),
        sink.join_where(df.lazy(), pl.col("a") > 0),
        sink.unique(subset=pl.lit(1)),
    ]:
        with pytest.raises(
            pl.exceptions.InvalidOperationError,
            match="a sink cannot be used as the input of another operation",
        ):
            q.collect(engine=engine)

    sink.collect_schema()
    with pytest.raises(pl.exceptions.InvalidOperationError):
        sink.select(pl.len()).collect(engine=engine)

    for q in [
        df.lazy()
        .pipe_with_schema(lambda q, _: q.sink_parquet("a.parquet", lazy=True))
        .select(pl.len()),
        pl.collect_all(
            [df.lazy().sink_parquet("a.parquet", lazy=True)], lazy=True
        ).select(pl.len()),
    ]:
        with pytest.raises(pl.exceptions.InvalidOperationError):
            q.collect(engine=engine)

    group = pl.collect_all([df.lazy().sink_parquet("a.parquet", lazy=True)], lazy=True)
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.collect_all([group], engine=engine)

    out = (
        pl.SQLContext(t=sink)
        .execute("WITH t AS (SELECT 1 AS a) SELECT * FROM t")
        .collect(engine=engine)
    )
    assert_frame_equal(out, pl.DataFrame({"a": [1]}), check_dtypes=False)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.write_disk
def test_lazy_sink_pipe_with_schema_29910(tmp_path: Path, engine: EngineType) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    sink = df.lazy().sink_parquet(tmp_path / "a.parquet", lazy=True)
    sink.pipe_with_schema(lambda q, _: q).collect(engine=engine)
    assert_frame_equal(pl.read_parquet(tmp_path / "a.parquet"), df)


@pytest.mark.parametrize(("scan", "sink"), SINKS)
def test_sink_to_memory(sink: Any, scan: Any) -> None:
    df = pl.DataFrame(
        {
            "a": [5, 10, 1996],
        }
    )

    f = io.BytesIO()
    sink(df.lazy(), f)

    f.seek(0)
    assert_frame_equal(
        scan(f).collect(),
        df,
    )


@pytest.mark.parametrize(("scan", "sink"), SINKS)
@pytest.mark.write_disk
def test_sink_to_file(tmp_path: Path, sink: Any, scan: Any) -> None:
    df = pl.DataFrame(
        {
            "a": [5, 10, 1996],
        }
    )

    with (tmp_path / "f").open("w+") as f:
        sink(df.lazy(), f, sync_on_close="all")
        f.seek(0)
        assert_frame_equal(
            scan(f).collect(),
            df,
        )


@pytest.mark.parametrize(("scan", "sink"), SINKS)
@pytest.mark.write_disk
def test_sink_to_scanned_file_7841(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sink: Any, scan: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    df = pl.DataFrame({"a": [1, 2, 3]})
    path = tmp_path / "f"
    sink(df.lazy(), path)

    for scan_path, sink_path in [
        (path, path),
        (tmp_path / "*", path),
        ("f", path),
        (format_file_uri(path), path),
        (path, format_file_uri(path)),
    ]:
        with pytest.raises(InvalidOperationError, match="also reads from this file"):
            sink(scan(scan_path), sink_path)

    with pytest.raises(InvalidOperationError, match="also reads from this file"):
        pl.collect_all([sink(df.lazy(), path, lazy=True), scan(path).select(pl.len())])

    assert_frame_equal(scan(path).collect(), df)


@pytest.mark.parametrize(("scan", "sink"), SINKS)
def test_sink_empty(sink: Any, scan: Any) -> None:
    df = pl.LazyFrame(data={"col1": ["a"]})

    df_empty = pl.LazyFrame(
        data={"col1": []},
        schema={"col1": str},
    )

    expected = df_empty.join(df, how="cross").collect()
    expected_schema = expected.schema

    kwargs = {}
    if scan == pl.scan_ndjson:
        kwargs["schema"] = expected_schema

    # right empty
    f = io.BytesIO()
    sink(df.join(df_empty, how="cross"), f)
    f.seek(0)
    assert_frame_equal(scan(f, **kwargs), expected.lazy())

    # left empty
    f.seek(0)
    sink(df_empty.join(df, how="cross"), f)
    f.truncate()
    f.seek(0)
    assert_frame_equal(scan(f, **kwargs), expected.lazy())

    # both empty
    f.seek(0)
    sink(df_empty.join(df_empty, how="cross"), f)
    f.truncate()
    f.seek(0)
    assert_frame_equal(scan(f, **kwargs), expected.lazy())


@pytest.mark.parametrize(("scan", "sink"), SINKS)
def test_sink_boolean_panic_25806(sink: Any, scan: Any) -> None:
    morsel_size = int(os.environ.get("POLARS_IDEAL_MORSEL_SIZE", 100_000))
    df = pl.select(bool=pl.repeat(True, 3 * morsel_size))

    f = io.BytesIO()
    sink(df.lazy(), f)
    f.seek(0)

    assert_frame_equal(scan(f).collect(), df)


def test_collect_all_lazy() -> None:
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        a = pl.LazyFrame({"a": [1, 2, 3, 4, 5, 6]})
        b = a.filter(pl.col("a") % 2 == 0).sink_csv(tmp_path / "b.csv", lazy=True)
        c = a.filter(pl.col("a") % 3 == 0).sink_csv(tmp_path / "c.csv", lazy=True)
        d = a.sink_csv(tmp_path / "a.csv", lazy=True)

        q = pl.collect_all([d, b, c], lazy=True)

        assert q._ldf._node_name() == "SinkMultiple"  # type: ignore[attr-defined]
        q.collect()
        df_a = pl.read_csv(tmp_path / "a.csv")
        df_b = pl.read_csv(tmp_path / "b.csv")
        df_c = pl.read_csv(tmp_path / "c.csv")

        assert_frame_equal(df_a, pl.DataFrame({"a": [1, 2, 3, 4, 5, 6]}))
        assert_frame_equal(df_b, pl.DataFrame({"a": [2, 4, 6]}))
        assert_frame_equal(df_c, pl.DataFrame({"a": [3, 6]}))

    with pytest.raises(ValueError, match="all LazyFrames must end with a sink to use"):
        pl.collect_all([a, a], lazy=True)


def check_compression(content: bytes, expected_format: str) -> None:
    if expected_format == "gzip":
        assert content[:2] == bytes([0x1F, 0x8B])
    elif expected_format == "zstd":
        assert content[:4] == bytes([0x28, 0xB5, 0x2F, 0xFD])
    else:
        pytest.fail("Unreachable")


def write_fn(df: pl.DataFrame, write_fn_name: str) -> Any:
    if write_fn_name == "write_csv":
        return df.write_csv
    elif write_fn_name == "sink_csv":
        return df.lazy().sink_csv
    if write_fn_name == "write_ndjson":
        return df.write_ndjson
    elif write_fn_name == "sink_ndjson":
        return df.lazy().sink_ndjson
    else:
        pytest.fail("unreachable")


def scan_fn(write_fn_name: str) -> Any:
    if "csv" in write_fn_name:
        return pl.scan_csv
    elif "ndjson" in write_fn_name:
        return pl.scan_ndjson
    else:
        pytest.fail("unreachable")


@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize("fmt", ["gzip", "zstd"])
@pytest.mark.parametrize("level", [None, 0, 9])
def test_write_compressed(write_fn_name: str, fmt: str, level: int | None) -> None:
    original = pl.DataFrame([pl.Series("A", [3.2, 6.2]), pl.Series("B", ["a", "z"])])
    buf = io.BytesIO()
    write_fn(original, write_fn_name)(buf, compression=fmt, compression_level=level)
    buf.seek(0)
    check_compression(buf.read(), fmt)
    buf.seek(0)
    df = scan_fn(write_fn_name)(buf).collect()
    assert_frame_equal(df, original)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize(("fmt", "suffix"), [("gzip", ".gz"), ("zstd", ".zst")])
@pytest.mark.parametrize("with_suffix", [True, False])
def test_write_compressed_disk(
    tmp_path: Path, write_fn_name: str, fmt: str, suffix: str, with_suffix: bool
) -> None:
    original = pl.DataFrame([pl.Series("A", [3.2, 6.2]), pl.Series("B", ["a", "z"])])
    path = tmp_path / (f"test_file.{suffix}" if with_suffix else "test_file")
    write_fn(original, write_fn_name)(path, compression=fmt)
    with path.open("rb") as file:
        check_compression(file.read(), fmt)
    df = scan_fn(write_fn_name)(path).collect()
    assert_frame_equal(df, original)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize("fmt", ["gzip", "zstd"])
def test_write_uncommon_file_suffix_ignore(
    tmp_path: Path, write_fn_name: str, fmt: str
) -> None:
    path = tmp_path / "x"
    write_fn(pl.DataFrame(), write_fn_name)(
        path, compression=fmt, check_extension=False
    )
    with Path.open(path, "rb") as file:
        check_compression(file.read(), fmt)


@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize("fmt", ["gzip", "zstd"])
def test_write_uncommon_file_suffix_raise(write_fn_name: str, fmt: str) -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        write_fn(pl.DataFrame(), write_fn_name)("x.csv", compression=fmt)


@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize("extension", ["gz", "zst", "zstd"])
def test_write_intended_compression(write_fn_name: str, extension: str) -> None:
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="use the compression parameter"
    ):
        write_fn(pl.DataFrame(), write_fn_name)(f"x.csv.{extension}")


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize("extension", ["tsv", "xslb", "cs"])
def test_write_alternative_extension(
    tmp_path: Path, write_fn_name: str, extension: str
) -> None:
    path = tmp_path / f"x.{extension}"
    write_fn(pl.DataFrame(), write_fn_name)(path)
    assert Path.exists(path)


@pytest.mark.parametrize(
    "write_fn_name", ["write_csv", "sink_csv", "write_ndjson", "sink_ndjson"]
)
@pytest.mark.parametrize("fmt", ["gzipd", "zs", ""])
def test_write_unsupported_compression(write_fn_name: str, fmt: str) -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        write_fn(pl.DataFrame(), write_fn_name)("x", compression=fmt)


@pytest.mark.write_disk
@pytest.mark.parametrize("file_name", ["凸变英雄X", "影分身の術"])
def test_sink_path_slicing_utf8_boundaries_26324(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, file_name: str
) -> None:
    monkeypatch.chdir(tmp_path)

    df = pl.DataFrame({"a": 1})
    df.write_parquet(file_name)

    assert_frame_equal(pl.scan_parquet(file_name).collect(), df)


@pytest.mark.parametrize("file_format", ["parquet", "ipc", "csv", "ndjson"])
@pytest.mark.parametrize("partitioned", [True, False])
@pytest.mark.debug
@pytest.mark.write_disk
def test_sink_metrics(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    file_format: str,
    tmp_path: Path,
    partitioned: bool,
) -> None:
    path = tmp_path / "a"

    df = pl.DataFrame({"a": 1})

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_LOG_METRICS", "1")
        cx.setenv("POLARS_FORCE_ASYNC", "1")
        capfd.readouterr()
        getattr(pl.LazyFrame, f"sink_{file_format}")(
            df.lazy(),
            path
            if not partitioned
            else pl.PartitionBy("", file_path_provider=(lambda _: path), key="a"),
        )
        capture = capfd.readouterr().err

    [line] = (x for x in capture.splitlines() if x.startswith("io-sink"))

    logged_bytes_sent = int(
        pl.select(pl.lit(line).str.extract(r"total_bytes_sent=(\d+)")).item()
    )

    assert logged_bytes_sent == path.stat().st_size

    assert_frame_equal(getattr(pl, f"scan_{file_format}")(path).collect(), df)


@pytest.mark.parametrize(
    ("base_path", "provided_path"),
    [
        *permutations(["/", "s3://", "file:///"], 2),
        ("/a/", "/b/"),
    ],
)
def test_sink_file_provider_absolute_path_not_under_base_path(
    base_path: str, provided_path: str
) -> None:
    df = pl.DataFrame({"a": 1})

    with pytest.raises(
        ComputeError,
        match=r"provided path.*is absolute but does not start with base path",
    ):
        df.lazy().sink_parquet(
            pl.PartitionBy(
                base_path,
                file_path_provider=lambda _: provided_path,
                max_rows_per_file=1,
            )
        )


@pytest.mark.parametrize(
    "s",
    ["/", "\\"],
)
def test_sink_file_provider_forbid_parent_dir_component(s: str) -> None:
    df = pl.DataFrame({"a": 1})

    err_cx = pytest.raises(
        ComputeError,
        match=r"provided path.*contained parent dir component",
    )

    def expect_err(p: str) -> None:
        with err_cx:
            df.lazy().sink_parquet(
                pl.PartitionBy(
                    "",
                    file_path_provider=lambda _: p,
                    max_rows_per_file=1,
                )
            )

    expect_err("..")
    expect_err(f"{s}..")
    expect_err(f"..{s}")
    expect_err(f"{s}..{s}")


@pytest.mark.write_disk
def test_sinked_paths_callback(tmp_path: Path) -> None:
    lf = pl.LazyFrame({"a": [0, 1, 2, 3, 4]})

    out_path = tmp_path / "a.parquet"
    lst: list[SinkedPathsCallbackArgs] = []
    lf.sink_parquet(out_path, sinked_paths_callback=lst.append)

    assert [Path(x.path) for x in lst[0].paths] == [out_path]

    out_dir = tmp_path / "multiple"
    lst = []
    lf.sink_parquet(
        pl.PartitionBy(
            out_dir,
            max_rows_per_file=1,
        ),
        sinked_paths_callback=lst.append,
    )

    assert [Path(x.path) for x in lst[0].paths] == [
        out_dir / "00000000.parquet",
        out_dir / "00000001.parquet",
        out_dir / "00000002.parquet",
        out_dir / "00000003.parquet",
        out_dir / "00000004.parquet",
    ]

    with pytest.raises(ComputeError, match="encountered non-path sink target"):
        lf.sink_parquet(
            pl.PartitionBy(
                out_dir,
                file_path_provider=lambda _: io.BytesIO(),
                max_rows_per_file=1,
            ),
            sinked_paths_callback=lambda _: None,
        )


@pytest.mark.write_disk
def test_sinked_paths_callback_sizes(tmp_path: Path) -> None:
    paths: list[SinkedPath] = []

    def callback(args: SinkedPathsCallbackArgs) -> None:
        nonlocal paths
        paths.extend(args.paths)

    lf = pl.LazyFrame({"a": [0, 1, 2, 3, 4]})

    for ext in ["parquet", "ipc"]:
        Path.mkdir(tmp_path / ext)
        sink_lf = partial(getattr(lf, f"sink_{ext}"), sinked_paths_callback=callback)
        sink_lf(tmp_path / ext / f"single.{ext}")
        sink_lf(
            tmp_path / ext / f"single_uncompressed.{ext}", compression="uncompressed"
        )
        sink_lf(tmp_path / ext / f"single_zstd.{ext}", compression="zstd")

        sink_lf(pl.PartitionBy(tmp_path / f"{ext}_max_rows_2", max_rows_per_file=2))
        sink_lf(pl.PartitionBy(tmp_path / f"{ext}_key_a", key="a"))

    assert len(paths) == 22

    df = pl.DataFrame(paths, orient="row")

    check = df.select("path").with_columns(
        num_rows=pl.col("path").map_elements(
            lambda x: (
                getattr(pl, f"scan_{Path(x).suffix[1:]}")(x)
                .select(pl.len())
                .collect()
                .item()
            ),
            return_dtype=df.schema["num_rows"],
        ),
        num_bytes=pl.col("path").map_elements(
            lambda x: Path(x).stat().st_size, return_dtype=df.schema["num_bytes"]
        ),
    )

    assert_frame_equal(df, check)


def test_sink_predicate_pushdown_streaming_flag_27922() -> None:
    q = (
        pl.LazyFrame({"role": ["ST"]})
        .join(
            pl.LazyFrame({"key": ["cb", "st"], "tags": [["CB"], ["ST"]]}), how="cross"
        )
        .filter(pl.col("tags").list.contains(pl.col("role")))
    )

    f = io.BytesIO()
    q.sink_ipc(f)
    f.seek(0)

    assert_frame_equal(
        pl.scan_ipc(f).collect(),
        pl.DataFrame({"role": ["ST"], "key": ["st"], "tags": [["ST"]]}),
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("input_chunk_lengths", "expected_written_chunk_lengths"),
    [
        ([0], []),
        ([1], [1]),
        # Note: Following numbers expect a default target sink morsel size (rows)
        # of 122_880.
        ([81_920], [81_920]),
        ([163_840], [163_840]),
        ([163_841], [81_921, 81_920]),  # Cutoff @ (4/3)*122_880
        ([250_000, 250_000], [125_000, 125_000, 125_000, 125_000]),
        # Tiny<>Large chunk splitting
        ([1, 350], [351]),
        ([1, 351], [1, 351]),
        ([1, 351, 6475], [1, 6826]),
        ([1, 351, 6476], [1, 351, 6476]),
        ([1, 351, 6476, 25903], [1, 351, 32379]),
        ([1, 351, 6476, 25904], [1, 351, 6476, 25904]),
        ([1, 351, 6476, 25904, 51807], [1, 351, 6476, 77711]),
        ([1, 351, 6476, 25904, 51808], [1, 351, 6476, 25904, 51808]),
        ([1, 351, 6476, 25904, 51808, 71073], [1, 351, 6476, 25904, 51808, 71073]),
        (
            [1, 351, 6476, 25904, 51808, 71073, 71073],
            [1, 351, 6476, 25904, 51808, 142146],
        ),
        (
            [1, 351, 6476, 25904, 51808, 71073, 71074],
            [1, 351, 6476, 25904, 51808, 71073, 71074],
        ),
        # Does not accept LHS(large)>RHS(tiny), this protects against
        # [tiny, large, tiny, large] from creating too many chunks.
        ([351, 1], [352]),
        ([351, 1, 6474], [6826]),
        # From 352<>6475 threshold at 3rd chunk prevents combining
        ([351, 1, 6475], [352, 6475]),
        # Ideal morsel size is 100_000; ensure we don't split morsels of this size.
        ([100_000, 100_000, 100_000], [100_000, 100_000, 100_000]),
    ],
)
def test_sink_morsel_splitting_without_user_configuration(
    input_chunk_lengths: list[int],
    expected_written_chunk_lengths: list[int],
) -> None:
    s = pl.Series("x", [1], dtype=pl.UInt8)
    df = pl.concat(s.new_from_index(0, n) for n in input_chunk_lengths).to_frame()

    assert df.to_series(0).chunk_lengths() == input_chunk_lengths

    buf = io.BytesIO()
    df.write_ipc(buf)

    with pyarrow.ipc.open_file(buf) as f:
        record_batch_lengths = [
            f.get_record_batch(i).num_rows for i in range(f.num_record_batches)
        ]

    assert record_batch_lengths == expected_written_chunk_lengths


@pytest.mark.parametrize(
    ("input_chunk_lengths", "expected_written_chunk_lengths"),
    [
        ([250_000, 250_000], [122_880, 122_880, 122_880, 122_880, 8480]),
    ],
)
def test_sink_morsel_splitting_with_user_configuration(
    input_chunk_lengths: list[int],
    expected_written_chunk_lengths: list[int],
) -> None:

    s = pl.Series("x", [1], dtype=pl.UInt8)
    df = pl.concat(s.new_from_index(0, n) for n in input_chunk_lengths).to_frame()

    assert df.to_series(0).chunk_lengths() == input_chunk_lengths

    # We must split exactly when the user requests a specific record batch size,
    # even if this causes the morsels to span across chunk boundaries.
    buf = io.BytesIO()
    df.write_ipc(buf, record_batch_size=122_880)

    with pyarrow.ipc.open_file(buf) as f:
        record_batch_lengths = [
            f.get_record_batch(i).num_rows for i in range(f.num_record_batches)
        ]

    assert record_batch_lengths == expected_written_chunk_lengths


@pytest.mark.write_disk
def test_sink_deadlock_28284(tmp_path: Path) -> None:
    data_path = tmp_path / "lineitem.parquet"
    out_path = tmp_path / "out.parquet"

    pl.DataFrame(
        {
            "l_extendedprice": [1.0, 2.0, 3.0, 4.0],
            "l_discount": [0.05, 0.06, 0.05, 0.07],
            "l_quantity": [10, 20, 30, 5],
        }
    ).write_parquet(data_path)

    assert (
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                """\
import sys

import polars as pl

(_, data_path, out_path) = sys.argv

q = (
    pl.scan_parquet(data_path)
    .filter(pl.col("l_discount").is_between(0.05, 0.07), pl.col("l_quantity") < 24)
    .select(
        (pl.col("l_extendedprice") * pl.col("l_discount")).sum().alias("revenue")
    )
)

sink = q.sink_parquet(out_path, lazy=True)
preview = q.head(10)
count = q.select(pl.len())

pl.collect_all([sink, preview, count], engine="streaming")
print("OK", end="")
""",
                str(data_path),
                str(out_path),
            ],
            timeout=3,
        ).decode()
        == "OK"
    )


@pytest.mark.slow
@pytest.mark.write_disk
def test_sink_upload_chunk_size_config(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    capfd.readouterr()
    pl.LazyFrame({"x": 1}).sink_ipc(format_file_uri(tmp_path / "data.ipc"))
    capture = capfd.readouterr().err

    assert capture[19 + capture.index("upload_chunk_size: ") :].startswith("None")

    capfd.readouterr()
    with pytest.raises(OSError):
        pl.LazyFrame({"x": 1}).sink_ipc(
            "s3://.../...",
            storage_options={
                "max_retries": 0,
                "aws_endpoint_url": "https://localhost:333",
            },
            credential_provider=None,
        )
    capture = capfd.readouterr().err

    assert capture[19 + capture.index("upload_chunk_size: ") :].startswith(
        "Some(33554432)"
    )

    plmonkeypatch.setenv("POLARS_UPLOAD_CHUNK_SIZE", "13579")

    capfd.readouterr()
    pl.LazyFrame({"x": 1}).sink_ipc(format_file_uri(tmp_path / "data.ipc"))
    capture = capfd.readouterr().err

    assert capture[19 + capture.index("upload_chunk_size: ") :].startswith(
        "Some(13579)"
    )


@pytest.mark.slow
@pytest.mark.write_disk
def test_sink_upload_chunk_size_config_partitioned(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    capfd.readouterr()
    pl.LazyFrame({"x": 1}).sink_ipc(
        pl.PartitionBy(
            format_file_uri(tmp_path / "data.ipc"),
            max_rows_per_file=1,
        )
    )
    capture = capfd.readouterr().err

    assert capture[19 + capture.index("upload_chunk_size: ") :].startswith("None")

    capfd.readouterr()
    with pytest.raises(OSError):
        pl.LazyFrame({"x": 1}).sink_ipc(
            pl.PartitionBy(
                "s3://.../...",
                max_rows_per_file=1,
            ),
            storage_options={
                "max_retries": 0,
                "aws_endpoint_url": "https://localhost:333",
            },
            credential_provider=None,
        )
    capture = capfd.readouterr().err

    assert capture[19 + capture.index("upload_chunk_size: ") :].startswith(
        "Some(6291456)"
    )

    plmonkeypatch.setenv("POLARS_PARTITIONED_UPLOAD_CHUNK_SIZE", "13579")

    capfd.readouterr()
    pl.LazyFrame({"x": 1}).sink_ipc(
        pl.PartitionBy(
            format_file_uri(tmp_path / "data.ipc"),
            max_rows_per_file=1,
        )
    )
    capture = capfd.readouterr().err

    assert capture[19 + capture.index("upload_chunk_size: ") :].startswith(
        "Some(13579)"
    )


@pytest.mark.write_disk
def test_sink_max_blocking_threads_28526(tmp_path: Path) -> None:
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import sys

import polars as pl

(_, path) = sys.argv

pl.DataFrame(
    {
        "a": range(10000),
        "b": range(10000, 20000),
    }
).write_parquet(path, row_group_size=2500)

print("OK", end="")
""",
            format_file_uri(tmp_path / "a.parquet"),
        ],
        env={
            **os.environ,
            "POLARS_MAX_BLOCKING_THREAD_COUNT": "5",
        },
    )

    assert out == b"OK"


@pytest.mark.parametrize(
    ("sink", "read"),
    [
        (pl.LazyFrame.sink_parquet, pl.read_parquet),
        (pl.LazyFrame.sink_ipc, pl.read_ipc),
    ],
)
@pytest.mark.write_disk
def test_sink_failed_query_does_not_finish_file(
    tmp_path: Path, sink: Any, read: Any
) -> None:
    path = tmp_path / "out"
    lf = pl.LazyFrame({"x": ["a"]}).select(pl.col("x").cast(pl.Int32))
    with pytest.raises(InvalidOperationError):
        sink(lf, path)
    # An empty or missing file raises OSError.
    with pytest.raises((ComputeError, OSError)):
        read(path)


@pytest.mark.write_disk
def test_sink_partitioned_failed_query_does_not_finish_files(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Small morsels, so that files are open when the query fails.
    plmonkeypatch.setenv("POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS", "1000")
    n = 200_000
    rows = pl.LazyFrame({"k": pl.int_range(n, eager=True) % 2, "x": range(n)})
    failing = pl.LazyFrame({"k": [1], "x": ["a"]}).select(
        pl.col("k").cast(pl.Int64), pl.col("x").cast(pl.Int64)
    )
    with pytest.raises(InvalidOperationError):
        pl.concat([rows, failing]).sink_parquet(
            pl.PartitionBy(tmp_path, key="k"), mkdir=True
        )
    for path in tmp_path.rglob("*.parquet"):
        with pytest.raises((ComputeError, OSError)):
            pl.read_parquet(path)


@pytest.mark.parametrize("sink", [pl.LazyFrame.sink_csv, pl.LazyFrame.sink_ndjson])
@pytest.mark.write_disk
def test_sink_failed_query_does_not_finish_gzip(tmp_path: Path, sink: Any) -> None:
    path = tmp_path / "out.gz"
    rows = pl.LazyFrame({"x": pl.int_range(1_000_000, eager=True)})
    failing = pl.LazyFrame({"x": ["a"]}).select(pl.col("x").cast(pl.Int64))
    with pytest.raises(InvalidOperationError):
        sink(pl.concat([rows, failing], parallel=False), path, compression="gzip")
    # What was written before the failure has no gzip trailer; the file may not exist.
    data = path.read_bytes() if path.exists() else b""
    if data:
        # A file cut off inside the gzip magic raises BadGzipFile.
        with pytest.raises((EOFError, gzip.BadGzipFile)):
            gzip.decompress(data)


@pytest.mark.parametrize("sink", [sink for _, sink in SINKS])
@pytest.mark.parametrize("partitioned", [False, True])
def test_sink_failed_query_stops_writing_30305(
    plmonkeypatch: PlMonkeyPatch, sink: Any, partitioned: bool
) -> None:
    class SlowFile(io.BytesIO):
        writes = 0

        def write(self, data: Any) -> int:
            time.sleep(0.01)
            self.writes += 1
            return super().write(data)

    # Small morsels, so that the writer has a queue when the query fails.
    plmonkeypatch.setenv("POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS", "10000")
    rows = pl.LazyFrame({"x": pl.int_range(100_000, eager=True)})
    failing = pl.LazyFrame({"x": ["a"]}).select(pl.col("x").cast(pl.Int64))

    file = SlowFile()
    target: Any = file
    if partitioned:
        target = pl.PartitionBy(
            "", file_path_provider=lambda _: file, max_rows_per_file=1_000_000
        )
    with pytest.raises(InvalidOperationError):
        sink(pl.concat([rows, failing], parallel=False), target)

    writes = file.writes
    time.sleep(0.1)
    assert file.writes == writes


def fail_after(event: threading.Event, delay: float = 0) -> pl.LazyFrame:
    """Sink that fails its query some seconds after the event is set."""

    def fail(_: pl.DataFrame) -> pl.DataFrame:
        assert event.wait(timeout=10)
        time.sleep(delay)
        msg = "expected"
        raise InvalidOperationError(msg)

    return pl.LazyFrame({"x": [1]}).map_batches(fail).sink_csv(io.BytesIO(), lazy=True)


@pytest.mark.write_disk
def test_sink_failed_query_waits_for_file_provider(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    opening = threading.Event()
    opened = threading.Event()

    def open_slowly(_: Any) -> Any:
        opening.set()
        time.sleep(0.2)
        path.write_bytes(b"")
        opened.set()
        return io.BytesIO()

    target = pl.PartitionBy("", file_path_provider=open_slowly, max_rows_per_file=1)
    sink = pl.LazyFrame({"x": [1]}).sink_csv(target, lazy=True)
    with pytest.raises(InvalidOperationError, match="expected"):
        pl.collect_all([sink, fail_after(opening)])

    retried = pl.DataFrame({"x": [2]})
    retried.lazy().sink_csv(path)
    assert opened.wait(timeout=10)
    assert_frame_equal(pl.read_csv(path), retried)


@pytest.mark.parametrize(("scan", "sink"), SINKS)
@pytest.mark.write_disk
def test_sink_failed_query_finishes_closed_file(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, scan: Any, sink: Any
) -> None:
    # The first file is closed to open the second one. The query fails while it waits
    # for that.
    plmonkeypatch.setenv("POLARS_MAX_OPEN_SINKS", "1")
    opening = threading.Event()

    def get_path_slowly(args: Any) -> str:
        opening.set()
        time.sleep(0.4)
        return str(args.index_in_partition)

    df = pl.DataFrame({"x": [1, 2]})
    target = pl.PartitionBy(
        tmp_path, file_path_provider=get_path_slowly, max_rows_per_file=1
    )
    with pytest.raises(InvalidOperationError, match="expected"):
        pl.collect_all([sink(df.lazy(), target, lazy=True), fail_after(opening, 0.2)])

    assert_frame_equal(scan(tmp_path / "0").collect(), df[:1])


@pytest.mark.skipif(sys.platform == "win32", reason="can't send SIGINT to itself")
def test_sink_interrupted_query_stops_writing() -> None:
    code = """\
import io
import os
import signal
import time

# Polars also calls the handler that was there before its own.
signal.signal(signal.SIGINT, lambda *_: None)
os.environ["POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS"] = "10000"

import polars as pl


class SlowFile(io.BytesIO):
    writes = 0

    def write(self, data):
        time.sleep(0.02)
        self.writes += 1
        if self.writes == 3:
            os.kill(os.getpid(), signal.SIGINT)
        return super().write(data)


lf = pl.LazyFrame({"x": pl.int_range(1_000_000, eager=True)})
for sink in [lf.sink_csv, lf.sink_ndjson, lf.sink_ipc, lf.sink_parquet]:
    file = SlowFile()
    try:
        sink(file)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError(f"{sink.__name__} was not interrupted")
    writes = file.writes
    time.sleep(0.2)
    assert file.writes == writes, sink.__name__
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
