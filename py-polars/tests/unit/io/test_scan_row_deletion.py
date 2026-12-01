from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from datetime import date, datetime
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch


@pytest.fixture(scope="session")
def data_files_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Creates: 5 parquet files, 5 rows each."""
    tmp_path = tmp_path_factory.mktemp("data-files")
    _create_data_files(tmp_path)

    return tmp_path


@pytest.fixture
def write_position_deletes(tmp_path: Path) -> WritePositionDeletes:
    return WritePositionDeletes(tmp_path=tmp_path)


class WritePositionDeletes:  # noqa: D101
    def __init__(self, *, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.i = 0

    def __call__(self, positions: pl.Series) -> str:
        path = self.tmp_path / f"{self.i}"

        (
            positions.alias("pos")
            .to_frame()
            .select(pl.lit("").alias("file_path"), "pos")
            .write_parquet(path)
        )

        self.i += 1

        return str(path)


# 5 files x 5 rows each. Contains `physical_index` [0, 1, .., 24].
def _create_data_files(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True, parents=True)
    df = pl.select(physical_index=pl.int_range(25, dtype=pl.UInt32))

    parts = []

    for i in [0, 5, 10, 15, 20]:
        O = "0" if i < 10 else ""  # noqa: E741
        path = tmp_path / f"offset={O}{i}/data.parquet"
        path.parent.mkdir(exist_ok=True, parents=True)

        part_df = df.slice(i, 5)
        part_df.write_parquet(path)

        parts.append(part_df.with_columns(offset=pl.lit(i, dtype=pl.Int64)))

    assert_frame_equal(pl.scan_parquet(tmp_path).collect(), pl.concat(parts))


@pytest.mark.parametrize("row_index_offset", [0, 27, 38, 73])
def test_scan_row_deletions(
    data_files_path: Path,
    write_position_deletes: WritePositionDeletes,
    row_index_offset: int,
) -> None:
    deletion_files = (  # type: ignore[var-annotated]
        "iceberg",
        (
            {
                0: [
                    write_position_deletes(pl.Series([1, 2])),
                ],
                1: [
                    write_position_deletes(pl.Series([0, 1, 2])),
                ],
                4: [
                    write_position_deletes(pl.Series([2, 3])),
                ],
            },
            {},
        ),
    )

    def apply_row_index_offset(values: list[int]) -> list[int]:
        return [x + row_index_offset for x in values]

    q = pl.scan_parquet(
        data_files_path,
        _deletion_files=deletion_files,  # type: ignore[arg-type]
        hive_partitioning=False,
    ).with_row_index(offset=row_index_offset)

    assert q.select(pl.len()).collect().item() == 18

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([
                    0, 1, 2,
                    3, 4,
                    5, 6, 7, 8, 9,
                    10, 11, 12, 13, 14,
                    15, 16, 17
                ]),
                "physical_index": [
                    0, 3, 4,
                    8, 9,
                    10, 11, 12, 13, 14,
                    15, 16, 17, 18, 19,
                    20, 21, 24
                ],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        )
    )  # fmt: skip

    # head()

    assert_frame_equal(
        q.head(3).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([0, 1, 2]),
                "physical_index": [0, 3, 4],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    assert_frame_equal(
        q.head(10).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
                "physical_index": [0, 3, 4, 8, 9, 10, 11, 12, 13, 14],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    # tail()

    assert_frame_equal(
        q.tail(3).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([15, 16, 17]),
                "physical_index": [20, 21, 24],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    assert_frame_equal(
        q.tail(10).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset(
                    [8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
                ),
                "physical_index": [
                    13, 14, 15, 16, 17, 18, 19, 20, 21,
                    24
                ],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )  # fmt: skip

    # slice(positive_offset)

    assert_frame_equal(
        q.slice(2, 10).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
                "physical_index": [4, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    assert_frame_equal(
        q.slice(5, 10).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
                "physical_index": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    assert_frame_equal(
        q.slice(10, 10).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([10, 11, 12, 13, 14, 15, 16, 17]),
                "physical_index": [15, 16, 17, 18, 19, 20, 21, 24],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    # slice(negative_offset)
    assert_frame_equal(
        q.slice(-3, 2).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([15, 16]),
                "physical_index": [20, 21],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    assert_frame_equal(
        q.slice(-23, 10).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([0, 1, 2, 3, 4]),
                "physical_index": [0, 3, 4, 8, 9],
            },
            schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
        ),
    )

    # filter: skip_files
    q = pl.scan_parquet(
        data_files_path,
        _deletion_files=deletion_files,  # type: ignore[arg-type]
    ).with_row_index(offset=row_index_offset)

    assert_frame_equal(
        q.filter(pl.col("offset").is_in([10, 20])).collect(),
        pl.DataFrame(
            {
                "index": apply_row_index_offset([5, 6, 7, 8, 9, 15, 16, 17]),
                "physical_index": [10, 11, 12, 13, 14, 20, 21, 24],
                "offset": [10, 10, 10, 10, 10, 20, 20, 20],
            },
            schema={
                "index": pl.get_index_type(),
                "physical_index": pl.UInt32,
                "offset": pl.Int64,
            },
        ),
    )


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("ideal_morsel_size", [999, 50, 33])
@pytest.mark.parametrize("force_empty_capabilities", [True, False])
def test_scan_row_deletion_single_large(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    ideal_morsel_size: int,
    force_empty_capabilities: bool,
) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"physical_index": range(100)}).write_parquet(path)

    positions = pl.Series([
        0,   1,  2,  3,  4,  5,  6,  7,  8, 22,
        23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
        33, 45, 46, 47, 48, 49, 50, 51, 52, 53,
        54, 64, 65, 66, 67, 68, 69, 70, 71, 79,
        80, 81, 82, 83, 84, 90, 91, 92, 93, 97,
        98
    ])  # fmt: skip

    deletion_positions_path = write_position_deletes(positions)

    script_args: list[str] = [
        str(ideal_morsel_size),
        "1" if force_empty_capabilities else "0",
        str(path),
        deletion_positions_path,
    ]

    # Use a process to ensure ideal morsel size is set correctly.
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import os
import sys

(
    _,
    ideal_morsel_size,
    force_empty_capabilities,
    data_file_path,
    deletion_positions_path,
) = sys.argv

os.environ["POLARS_VERBOSE"] = "0"
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["POLARS_IDEAL_MORSEL_SIZE"] = ideal_morsel_size
os.environ["POLARS_FORCE_EMPTY_READER_CAPABILITIES"] = force_empty_capabilities

import polars as pl
from polars.testing import assert_frame_equal

full_expected_physical = [
     9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    19, 20, 21, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 55, 56, 57, 58, 59, 60,
    61, 62, 63, 72, 73, 74, 75, 76, 77, 78,
    85, 86, 87, 88, 89, 94, 95, 96, 99
]  # fmt: skip

deletion_files = (
    "iceberg",
    ({0: [deletion_positions_path]}, {}),
)

q = pl.scan_parquet(data_file_path, _deletion_files=deletion_files).with_row_index()

assert_frame_equal(
    q.collect(),
    pl.DataFrame({"physical_index": full_expected_physical}).with_row_index(),
)

assert_frame_equal(
    q.tail(999).collect(),
    pl.DataFrame({"physical_index": full_expected_physical}).with_row_index(),
)

# Note: The negative slice is important here. Otherwise row_index does not get
# lowered into the post-apply pipeline.
for negative_offset in range(1, 49):
    assert_frame_equal(
        q.tail(negative_offset).collect(),
        pl.DataFrame(
            {"physical_index": full_expected_physical[-negative_offset:]}
        ).with_row_index(offset=49 - negative_offset),
    )

assert_frame_equal(
    q.slice(20).collect(),
    pl.DataFrame({"physical_index": full_expected_physical[20:]}).with_row_index(
        offset=20
    ),
)

print("OK", end="")
    """,
            *script_args,
        ],
        stderr=subprocess.STDOUT,
    )

    assert out == b"OK"


@pytest.mark.write_disk
def test_scan_row_deletion_skips_file_with_all_rows_deleted(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
) -> None:
    # Create our own copy because we mutate one of the data files
    data_files_path = tmp_path / "data-files"
    _create_data_files(data_files_path)

    # Corrupt a parquet file
    def remove_data(path: Path) -> None:
        v = path.read_bytes()
        metadata_and_footer_len = 8 + int.from_bytes(v[-8:][:4], "little")
        path.write_bytes(b"\x00" * (len(v) - metadata_and_footer_len))
        path.write_bytes(v[-metadata_and_footer_len:])

    remove_data(data_files_path / "offset=05/data.parquet")

    q = pl.scan_parquet(
        data_files_path / "offset=05/data.parquet", hive_partitioning=False
    )

    # Baseline: The metadata is readable but the row groups are not

    assert q.collect_schema() == {"physical_index": pl.UInt32}
    assert q.select(pl.len()).collect().item() == 5

    with pytest.raises(pl.exceptions.ComputeError, match="Invalid thrift"):
        q.collect()

    q = pl.scan_parquet(data_files_path, hive_partitioning=False)

    with pytest.raises(pl.exceptions.ComputeError, match="Invalid thrift"):
        q.collect()

    q = pl.scan_parquet(
        data_files_path,
        _deletion_files=(
            "iceberg",
            (
                {
                    1: [
                        write_position_deletes(pl.Series([0, 1, 2])),
                        write_position_deletes(pl.Series([3, 4])),
                    ]
                },
                {},
            ),
        ),
        hive_partitioning=False,
    )

    expect = pl.DataFrame(
        {
            "index": [
                0, 1, 2, 3, 4,
                5, 6, 7, 8, 9,
                10, 11, 12, 13, 14,
                15, 16, 17, 18, 19,
            ],
            "physical_index": [
                0, 1, 2, 3, 4,
                10, 11, 12, 13, 14,
                15, 16, 17, 18, 19,
                20, 21, 22, 23, 24,
            ],
        },
        schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
    )  # fmt: skip

    assert_frame_equal(q.collect(), expect.drop("index"))
    assert_frame_equal(q.with_row_index().collect(), expect)

    expect = pl.DataFrame(
        {
            "index": [
                10, 11, 12, 13, 14,
                15, 16, 17, 18, 19,
            ],
            "physical_index": [
                15, 16, 17, 18, 19,
                20, 21, 22, 23, 24,
            ],
        },
        schema={"index": pl.get_index_type(), "physical_index": pl.UInt32},
    )  # fmt: skip

    assert_frame_equal(q.slice(10).collect(), expect.drop("index"))
    assert_frame_equal(q.with_row_index().slice(10).collect(), expect)


@pytest.mark.write_disk
def test_scan_row_deletions_force_maintain_order(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # The deletion mask is applied by physical row position after the reader,
    # so the reader must keep file order even when the query does not observe it.
    data_path = tmp_path / "data.parquet"
    pl.select(physical_index=pl.int_range(25, dtype=pl.UInt32)).write_parquet(
        data_path, row_group_size=5
    )
    deletion_files = (  # type: ignore[var-annotated]
        "iceberg",
        ({0: [write_position_deletes(pl.Series([1, 2]))]}, {}),
    )

    q = pl.scan_parquet(
        data_path,
        _deletion_files=deletion_files,  # type: ignore[arg-type]
    ).select(pl.col("physical_index").sum(), pl.len())

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        out = q.collect(engine="streaming")
        capture = capfd.readouterr().err

    assert out.row(0) == (sum(range(25)) - 3, 23)
    reader_lines = [
        x
        for x in capture.splitlines()
        if x.startswith("[ParquetFileReader]") and "maintain_order:" in x
    ]
    assert reader_lines
    assert all("maintain_order: true" in x for x in reader_lines)


@pytest.mark.write_disk
@pytest.mark.parametrize("row_index", [False, True])
def test_scan_row_deletions_position_past_end_of_file_30407(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    row_index: bool,
) -> None:
    paths = [tmp_path / "0.parquet", tmp_path / "1.parquet"]
    pl.DataFrame({"a": [0, 1, 2, 3]}).write_parquet(paths[0])
    pl.DataFrame({"a": [4, 5, 6, 7]}).write_parquet(paths[1])

    q = pl.scan_parquet(
        paths,
        _deletion_files=(
            "iceberg",
            ({0: [write_position_deletes(pl.Series([2, 100]))]}, {}),
        ),
    )

    expect = pl.DataFrame({"a": [0, 1, 3, 4, 5, 6, 7]})

    if row_index:
        q = q.with_row_index()
        expect = expect.with_row_index()

    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(q.head(5).collect(), expect.head(5))
    assert_frame_equal(q.slice(3, 2).collect(), expect.slice(3, 2))
    assert_frame_equal(q.tail(5).collect(), expect.tail(5))
    assert_frame_equal(q.slice(-6, 2).collect(), expect.slice(-6, 2))
    assert q.select(pl.len()).collect().item() == 7


def _iceberg_parquet(
    path: Path, *, row_group_size: int | None = None, **columns: tuple[int, Any]
) -> str:
    """Write `name=(field_id, values)` columns with Parquet field IDs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    arrays = [
        values if isinstance(values, pa.Array) else pa.array(values)
        for _, values in columns.values()
    ]
    schema = pa.schema(
        [
            pa.field(name, array.type, metadata={"PARQUET:field_id": str(field_id)})
            for (name, (field_id, _)), array in zip(
                columns.items(), arrays, strict=True
            )
        ]
    )
    pq.write_table(
        pa.Table.from_arrays(arrays, schema=schema), path, row_group_size=row_group_size
    )
    return str(path)


def _iceberg_schema(**fields: tuple[int, Any]) -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            pa.field(name, dtype, metadata={"PARQUET:field_id": str(field_id)})
            for name, (field_id, dtype) in fields.items()
        ]
    )


def _scan_with_equality_deletes(
    sources: list[str],
    table_schema: Any,
    groups: list[Any],
    files: dict[int, tuple[int, list[int]]],
    position_deletes: dict[int, list[str]] | None = None,
    name_mapping: dict[int, list[str]] | None = None,
    default_values: Any = None,
    include_file_paths: str | None = None,
    extra_columns: Literal["ignore", "raise"] = "ignore",
    parallel: Literal["auto", "columns", "row_groups"] = "auto",
) -> pl.LazyFrame:
    from polars.io.scan_options.cast_options import ScanCastOptions

    return pl.scan_parquet(
        sources,
        parallel=parallel,
        include_file_paths=include_file_paths,
        schema=pl.DataFrame(table_schema.empty_table()).schema,
        cast_options=ScanCastOptions._default_iceberg(),
        missing_columns="insert",
        extra_columns=extra_columns,
        _column_mapping=("iceberg-column-mapping", table_schema, name_mapping),  # type: ignore[arg-type]
        _default_values=None if default_values is None else ("iceberg", default_values),
        _deletion_files=(  # type: ignore[arg-type]
            "iceberg",
            (position_deletes or {}, {}, (groups, files)),
        ),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("reverse_deletes", [False, True])
def test_scan_equality_deletes(tmp_path: Path, reverse_deletes: bool) -> None:
    import pyarrow as pa

    def data(name: str, ids: list[int | None], v: list[str]) -> str:
        # Several row groups, so several morsels per file.
        return _iceberg_parquet(
            tmp_path / name,
            row_group_size=2,
            id=(1, pa.array(ids, pa.int64())),
            v=(2, v),
        )

    sources = [
        data("d0.parquet", [1, 2, 3, None, 5], ["a", "b", "c", "n", "e"]),
        data("d1.parquet", [2, 5, 6], ["b2", "e2", "f"]),
        data("d2.parquet", [5, 7], ["e3", "g"]),
    ]
    deletes = [
        (
            _iceberg_parquet(
                tmp_path / "e1.parquet", id=(1, pa.array([2, None, 5], pa.int64()))
            ),
            2,
        ),
        (
            _iceberg_parquet(
                tmp_path / "e2.parquet", id=(1, pa.array([5], pa.int64()))
            ),
            4,
        ),
    ]
    if reverse_deletes:
        deletes.reverse()
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
        [(_iceberg_schema(id=(1, pa.int64())), None, deletes)],
        # Data sequence numbers 1, 3, 4: key 5 (deleted at 2 and 4) goes from d0 and d1.
        {0: (1, [0]), 1: (3, [0]), 2: (4, [0])},
    )

    expect = pl.DataFrame(
        {"id": [1, 3, 2, 6, 5, 7], "v": ["a", "c", "b2", "f", "e3", "g"]}
    )
    assert_frame_equal(q.collect(), expect)
    assert q.select(pl.len()).collect().item() == 6
    assert_frame_equal(q.with_row_index().collect(), expect.with_row_index())
    assert_frame_equal(q.head(3).collect(), expect.head(3))
    assert_frame_equal(q.tail(3).collect(), expect.tail(3))
    assert_frame_equal(q.slice(-4, 2).collect(), expect.slice(-4, 2))
    assert_frame_equal(q.select("v").collect(), expect.select("v"))
    assert_frame_equal(
        q.filter(pl.col("v") > "b").collect(), expect.filter(pl.col("v") > "b")
    )
    assert_frame_equal(
        pl.LazyFrame.deserialize(io.BytesIO(q.serialize())).collect(), expect
    )


@pytest.mark.write_disk
def test_scan_equality_deletes_multiple_key_columns_with_nulls(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    a = pa.array([None, None, 1, 1], pa.int64())
    b = pa.array([1, 2, None, 1], pa.int64())
    source = _iceberg_parquet(tmp_path / "d.parquet", a=(1, a), b=(2, b))
    delete = _iceberg_parquet(
        tmp_path / "e.parquet",
        a=(1, pa.array([None, 1], pa.int64())),
        b=(2, pa.array([1, None], pa.int64())),
    )
    schema = _iceberg_schema(a=(1, pa.int64()), b=(2, pa.int64()))
    scan = partial(
        _scan_with_equality_deletes,
        [source],
        schema,
        [(schema, None, [(delete, 2)])],
        {0: (1, [0])},
    )

    assert_frame_equal(scan().collect(), pl.DataFrame({"a": [None, 1], "b": [2, 1]}))
    _assert_mask_path_agrees(scan, 1, write_position_deletes, plmonkeypatch, capfd)


@pytest.mark.write_disk
def test_scan_equality_deletes_two_groups(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(
        tmp_path / "d.parquet",
        a=(1, pa.array([1, 2, 3], pa.int64())),
        b=(2, pa.array([10, 20, 30], pa.int64())),
    )
    delete_a = _iceberg_parquet(
        tmp_path / "ea.parquet", a=(1, pa.array([1], pa.int64()))
    )
    delete_b = _iceberg_parquet(
        tmp_path / "eb.parquet", b=(2, pa.array([20], pa.int64()))
    )
    scan = partial(
        _scan_with_equality_deletes,
        [source],
        _iceberg_schema(a=(1, pa.int64()), b=(2, pa.int64())),
        [
            (_iceberg_schema(a=(1, pa.int64())), None, [(delete_a, 2)]),
            (_iceberg_schema(b=(2, pa.int64())), None, [(delete_b, 2)]),
        ],
        {0: (1, [0, 1])},
    )

    assert_frame_equal(scan().collect(), pl.DataFrame({"a": [3], "b": [30]}))
    _assert_mask_path_agrees(scan, 1, write_position_deletes, plmonkeypatch, capfd)


@pytest.mark.write_disk
@pytest.mark.parametrize("positions", [[0], [0, 100]])
def test_scan_equality_and_position_deletes(
    tmp_path: Path, write_position_deletes: WritePositionDeletes, positions: list[int]
) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(
        tmp_path / "d.parquet", row_group_size=4, id=(1, pa.array(range(6), pa.int64()))
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([3], pa.int64())))
    schema = _iceberg_schema(id=(1, pa.int64()))
    q = _scan_with_equality_deletes(
        [source],
        schema,
        [(schema, None, [(delete, 2)])],
        {0: (1, [0])},
        # Shorter than the file, or past its end.
        position_deletes={0: [write_position_deletes(pl.Series(positions))]},
    )

    expect = pl.DataFrame({"id": [1, 2, 4, 5]})
    assert_frame_equal(q.collect(), expect)
    assert q.select(pl.len()).collect().item() == 4
    assert_frame_equal(q.with_row_index().collect(), expect.with_row_index())
    assert_frame_equal(q.slice(1, 2).collect(), expect.slice(1, 2))


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("default_values", "expect_ids"),
    [
        # The missing key reads as null.
        (None, [4]),
        # Or as its initial default.
        (({}, {2: pl.Series([5], dtype=pl.Int64)}, {}), [1, 2, 4]),
        # Or as the file's identity-partition value.
        (({2: pl.Series([5, None], dtype=pl.Int64)}, {}, {}), [1, 2, 4]),
    ],
)
def test_scan_equality_deletes_key_missing_from_data_file(
    tmp_path: Path, default_values: Any, expect_ids: list[int]
) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(tmp_path / "d0.parquet", id=(1, pa.array([1, 2], pa.int64()))),
        _iceberg_parquet(
            tmp_path / "d1.parquet",
            id=(1, pa.array([3, 4], pa.int64())),
            k=(2, pa.array([None, 7], pa.int64())),
        ),
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", k=(2, pa.array([None, 9], pa.int64()))
    )
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(id=(1, pa.int64()), k=(2, pa.int64())),
        [(_iceberg_schema(k=(2, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        default_values=default_values,
    )

    assert q.select("id").collect().to_series().to_list() == expect_ids
    # Only the key is read, as a constant in `d0`.
    assert q.select(pl.len()).collect().item() == len(expect_ids)
    assert_frame_equal(
        q.filter(pl.col("k").is_null()).select("id").collect(),
        _two_passes(q).filter(pl.col("k").is_null()).select("id").collect(),
    )


@pytest.mark.write_disk
def test_scan_equality_deletes_promoted_key(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(
        tmp_path / "d.parquet", id=(1, pa.array([1, 2], pa.int32()))
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    schema = _iceberg_schema(id=(1, pa.int64()))
    scan = partial(
        _scan_with_equality_deletes,
        [source],
        schema,
        [(schema, None, [(delete, 2)])],
        {0: (1, [0])},
    )

    assert_frame_equal(scan().collect(), pl.DataFrame({"id": [1]}))
    _assert_mask_path_agrees(scan, 1, write_position_deletes, plmonkeypatch, capfd)
    # The reader casts the key for the filter.
    log = _assert_mask_path_agrees(
        scan,
        1,
        write_position_deletes,
        plmonkeypatch,
        capfd,
        query=lambda q: q.filter(pl.col("id") > 0),
    )
    _assert_filter_in_data_reads(log, 1)


@pytest.mark.write_disk
def test_scan_equality_deletes_name_mapped_data_file(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    source = tmp_path / "d.parquet"
    pl.DataFrame({"old_id": [1, 2, 3], "v": ["a", "b", "c"]}).write_parquet(source)
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    scan = partial(
        _scan_with_equality_deletes,
        [str(source)],
        _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
        name_mapping={1: ["old_id"], 2: ["v"]},
    )
    q = scan()

    expect = pl.DataFrame({"id": [1, 3], "v": ["a", "c"]})
    assert_frame_equal(q.collect(), expect)
    # The key is not projected.
    assert_frame_equal(q.select("v").collect(), expect.select("v"))
    assert q.select(pl.len()).collect().item() == 2
    _assert_mask_path_agrees(scan, 1, write_position_deletes, plmonkeypatch, capfd)
    # The reader renames the key for the filter.
    assert_frame_equal(q.filter(pl.col("id") >= 2).collect(), expect.tail(1))
    log = _assert_mask_path_agrees(
        scan,
        1,
        write_position_deletes,
        plmonkeypatch,
        capfd,
        query=lambda q: q.filter(pl.col("id") >= 2).select("v"),
    )
    _assert_filter_in_data_reads(log, 1)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("case", "error", "match"),
    [
        (
            "default_of_other_type",
            pl.exceptions.ComputeError,
            "the default of key field 2",
        ),
        ("delete_file_without_key", pl.exceptions.ColumnNotFoundError, r"x\.parquet"),
        ("unknown_group", pl.exceptions.ComputeError, "unknown group"),
        ("key_with_two_types", pl.exceptions.ComputeError, "has types"),
    ],
)
def test_scan_equality_deletes_invalid(
    tmp_path: Path, case: str, error: type[Exception], match: str
) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(tmp_path / "d.parquet", id=(1, pa.array([1], pa.int64())))
    schema = _iceberg_schema(id=(1, pa.int64()))
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([1], pa.int64())))
    k_delete = _iceberg_parquet(
        tmp_path / "k.parquet", k=(2, pa.array([1], pa.int64()))
    )
    x_delete = _iceberg_parquet(
        tmp_path / "x.parquet", x=(5, pa.array([1], pa.int64()))
    )
    args: tuple[Any, ...] = {
        # The data file has no `k`, whose default is not of the key's type.
        "default_of_other_type": (
            _iceberg_schema(id=(1, pa.int64()), k=(2, pa.int64())),
            [(_iceberg_schema(k=(2, pa.int64())), None, [(k_delete, 2)])],
            [0],
            ({}, {2: pl.Series([1], dtype=pl.Int32)}, {}),
        ),
        "delete_file_without_key": (
            schema,
            [(schema, None, [(x_delete, 2)])],
            [0],
            None,
        ),
        "unknown_group": (schema, [], [0], None),
        "key_with_two_types": (
            schema,
            [
                (schema, None, [(delete, 2)]),
                (_iceberg_schema(id=(1, pa.int32())), None, [(delete, 2)]),
            ],
            [0, 1],
            None,
        ),
    }[case]
    table_schema, groups, group_ids, default_values = args
    q = _scan_with_equality_deletes(
        [source],
        table_schema,
        groups,
        {0: (1, group_ids)},
        default_values=default_values,
    )

    with pytest.raises(error, match=match):
        q.collect()


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("kept", "deleted"),
    [
        (date(2024, 1, 1), date(2024, 1, 2)),
        (datetime(2024, 1, 1), datetime(2024, 1, 1, 0, 0, 0, 1)),
        (Decimal("1.25"), Decimal("1.26")),
        (True, False),
        (b"a", b"ab"),
    ],
)
def test_scan_equality_deletes_key_types(
    tmp_path: Path, kept: Any, deleted: Any
) -> None:
    import pyarrow as pa

    keys = pa.array([kept, deleted, None])
    source = _iceberg_parquet(
        tmp_path / "d.parquet", k=(1, keys), v=(2, pa.array([1, 2, 3], pa.int64()))
    )
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", k=(1, pa.array([deleted], keys.type))
    )
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(k=(1, keys.type), v=(2, pa.int64())),
        [(_iceberg_schema(k=(1, keys.type)), None, [(delete, 2)])],
        {0: (1, [0])},
    )

    expect = pl.DataFrame({"k": [kept, None], "v": [1, 3]}, schema=q.collect_schema())
    assert_frame_equal(q.collect(), expect)


@pytest.mark.write_disk
def test_scan_equality_deletes_string_key(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(
            tmp_path / "d0.parquet",
            row_group_size=2,
            k=(1, pa.array(["a", "bb", None, "ccc", ""], pa.string())),
            v=(2, pa.array([1, 2, 3, 4, 5], pa.int64())),
        ),
        _iceberg_parquet(
            tmp_path / "d1.parquet",
            k=(1, pa.array(["bb", "a", "zz"], pa.string())),
            v=(2, pa.array([6, 7, 8], pa.int64())),
        ),
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", k=(1, pa.array(["a", None, "zz", "c"], pa.string()))
    )
    scan = partial(
        _scan_with_equality_deletes,
        sources,
        _iceberg_schema(k=(1, pa.string()), v=(2, pa.int64())),
        [(_iceberg_schema(k=(1, pa.string())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
    )

    # The key is read for the probe only.
    out, log = _collect_verbose(scan().select("v"), plmonkeypatch, capfd)
    assert out["v"].to_list() == [2, 4, 5, 6]
    assert_frame_equal(
        scan().collect(),
        pl.DataFrame({"k": ["bb", "ccc", "", "bb"], "v": [2, 4, 5, 6]}),
    )
    _assert_mask_path_agrees(scan, 2, write_position_deletes, plmonkeypatch, capfd)
    assert "(row-encoded)" in log
    assert log.count("single pass") == 2


@pytest.mark.write_disk
@pytest.mark.parametrize("field_ids", [True, False])
def test_scan_equality_deletes_dropped_key_name_in_use(
    tmp_path: Path,
    field_ids: bool,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    # Key `id` (field 1) was dropped, then a new `id` (field 3) added.
    if field_ids:
        source = _iceberg_parquet(
            tmp_path / "d.parquet",
            id=(1, pa.array([1, 2, 3], pa.int64())),
            v=(2, ["a", "b", "c"]),
        )
        name_mapping = key_names = None
    else:
        # Name mapping gives `id` to both fields: such a file uses the mask.
        source = str(tmp_path / "d.parquet")
        pl.DataFrame({"id": [1, 2, 3], "v": ["a", "b", "c"]}).write_parquet(source)
        name_mapping = {2: ["v"], 3: ["id"]}
        key_names = {1: ["id"]}
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(v=(2, pa.string()), id=(3, pa.int64())),
        [(_iceberg_schema(id=(1, pa.int64())), key_names, [(delete, 2)])],
        {0: (1, [0])},
        name_mapping=name_mapping,
    )

    out, log = _collect_verbose(q, plmonkeypatch, capfd)
    assert_frame_equal(out, _two_passes(q).collect())
    assert_frame_equal(q.select("v").collect(), pl.DataFrame({"v": ["a", "c"]}))
    assert q.select(pl.len()).collect().item() == 2
    if field_ids:
        assert "scan_source_idx: 0, single pass" in log
    else:
        assert (
            "scan_source_idx: 0, two passes (key name shared under name mapping)" in log
        )


def _two_passes(q: pl.LazyFrame) -> pl.LazyFrame:
    # With a slice in the scan, a data file's keys are read for a mask before its data.
    return q.head(10**9)


def _collect_verbose(
    q: pl.LazyFrame, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> tuple[pl.DataFrame, str]:
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        out = q.collect(engine="streaming")
        return out, capfd.readouterr().err


def _assert_mask_path_agrees(
    scan: Callable[..., pl.LazyFrame],
    n_sources: int,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    query: Callable[[pl.LazyFrame], pl.LazyFrame] = lambda q: q,
) -> str:
    """Compare the single-pass read of `query(scan())` with reads that use a mask."""
    expect, log = _collect_verbose(query(scan()), plmonkeypatch, capfd)
    # Past the end of every file: deletes no row.
    positions = write_position_deletes(pl.Series([1_000_000]))
    # From a new scan each: once its schema is resolved, a scan takes no row index.
    for reason, variant in [
        ("slice", _two_passes(scan())),
        (
            "row index",
            scan().with_row_index().filter(pl.col("index") >= 0).drop("index"),
        ),
        (
            "position deletes",
            scan(position_deletes={i: [positions] for i in range(n_sources)}),
        ),
    ]:
        out, variant_log = _collect_verbose(query(variant), plmonkeypatch, capfd)
        assert_frame_equal(out, expect)
        assert f"two passes ({reason})" in variant_log
        assert "single pass" not in variant_log
    assert "two passes" not in log
    assert "single pass" in log
    return log


def _probe_lines(log: str) -> dict[int, list[str]]:
    """The `[EqualityDeletes]` lines of each data file, by `scan_source_idx`."""
    lines: dict[int, list[str]] = {}
    for m in re.finditer(
        r"^\[EqualityDeletes\]: scan_source_idx: (\d+), (.*)$", log, re.MULTILINE
    ):
        lines.setdefault(int(m[1]), []).append(m[2])
    return lines


@pytest.mark.write_disk
def test_scan_equality_deletes_read_path(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            row_group_size=2,
            id=(1, pa.array(ids, pa.int64())),
            v=(2, [str(x) for x in ids]),
        )
        for i, ids in enumerate([[1, 2, 3, 4], [5, 6, 7, 8]])
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array([2, 7], pa.int64()))
    )
    key_schema = _iceberg_schema(id=(1, pa.int64()))

    def scan(position_deletes: dict[int, list[str]] | None = None) -> pl.LazyFrame:
        return _scan_with_equality_deletes(
            sources,
            _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
            [(key_schema, None, [(delete, 2)])],
            {0: (1, [0]), 1: (1, [0])},
            position_deletes=position_deletes,
        )

    # One read per data file, not in order, and the filter is pushed to it.
    out, log = _collect_verbose(
        scan().filter(pl.col("v") != "x").select(pl.col("id").sum(), pl.len()),
        plmonkeypatch,
        capfd,
    )
    assert out.row(0) == (27, 6)
    assert _probe_lines(log) == {
        i: ["single pass, rows probed: 4, deleted: 1"] for i in range(2)
    }
    data_reads = [x for x in log.splitlines() if "project: 2 / 2" in x]
    assert len(data_reads) == 2
    assert all("maintain_order: false" in x for x in data_reads)
    assert all(_reader_predicate() in x for x in data_reads)
    assert "project: 1 / 2" not in log

    # A function in the filter keeps it after the probe.
    out, log = _collect_verbose(
        scan().filter(pl.col("v").str.len_bytes() > 0).select(pl.len()),
        plmonkeypatch,
        capfd,
    )
    assert out.item() == 6
    data_reads = [x for x in log.splitlines() if "project: 2 / 2" in x]
    assert len(data_reads) == 2
    assert all("predicate: None" in x for x in data_reads)

    # A slice or a row index in the scan counts deleted rows by position.
    out, log = _collect_verbose(scan().head(3), plmonkeypatch, capfd)
    assert out["id"].to_list() == [1, 3, 4]
    assert "two passes (slice)" in log
    out, log = _collect_verbose(
        scan().with_row_index().filter(pl.col("v") != "1"), plmonkeypatch, capfd
    )
    assert out["index"].to_list() == [1, 2, 3, 4, 5]
    assert "two passes (row index)" in log

    # Files with position deletes keep the mask, the others are read in one pass.
    out, log = _collect_verbose(
        scan({0: [write_position_deletes(pl.Series([0]))]}), plmonkeypatch, capfd
    )
    assert out["id"].to_list() == [3, 4, 5, 6, 8]
    assert "scan_source_idx: 0, two passes (position deletes)" in log
    assert "scan_source_idx: 1, single pass" in log


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "query",
    [
        lambda q: q,
        # The key is read for the probe only.
        lambda q: q.select("v"),
        lambda q: q.filter(pl.col("id") > 2).select("v"),
        lambda q: q.filter(pl.col("id") > 2),
        lambda q: q.select(pl.len()),
        lambda q: q.filter(pl.col("v") > "b").select(pl.len()),
        # Deleted rows would be the top 2.
        lambda q: q.sort("v").head(2),
        # Ends the scan early.
        lambda q: q.filter(pl.col("id") > 1).head(2),
        lambda q: q.with_row_index(),
        lambda q: q.with_row_index().filter(pl.col("v") > "b"),
    ],
)
def test_scan_equality_deletes_queries(tmp_path: Path, query: Any) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            row_group_size=2,
            id=(1, pa.array(ids, pa.int64())),
            v=(2, v),
        )
        for i, (ids, v) in enumerate(
            [
                ([1, 2, 3, 4, 5], ["a", "b", "c", "d", "e"]),
                ([6, 7, None, 9], ["a", "f", "g", "h"]),
            ]
        )
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array([1, 6, None, 4], pa.int64()))
    )
    key_schema = _iceberg_schema(id=(1, pa.int64()))
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
        [(key_schema, None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"id": [2, 3, 5, 7, 9], "v": ["b", "c", "e", "f", "h"]}),
    )
    assert_frame_equal(query(q).collect(), query(_two_passes(q)).collect())


def _reader_predicate(pushed: bool = True) -> str:
    # CI also runs with reader capabilities cleared: no filter goes to the reader.
    if pushed and os.environ.get("POLARS_FORCE_EMPTY_READER_CAPABILITIES") != "1":
        return 'predicate: Some("<predicate>")'
    return "predicate: None"


def _assert_filter_in_data_reads(log: str, n_data_files: int) -> None:
    """Each data file is read with the filter, and no other file."""
    empty = os.environ.get("POLARS_FORCE_EMPTY_READER_CAPABILITIES") == "1"
    reads = [
        x for x in log.splitlines() if x.startswith("[ParquetFileReader]: project:")
    ]
    n = sum('predicate: Some("<predicate>")' in x for x in reads)
    assert n == (0 if empty else n_data_files)


def _data_reads(log: str, n_columns: int) -> list[str]:
    return [
        x
        for x in log.splitlines()
        if x.startswith("[ParquetFileReader]: project:") and f" / {n_columns}," in x
    ]


_DELETED_IDS = {3, 17, 42, 150, 151, 197, 198, 199}
_STRICT_S = pl.col("s").cast(pl.Int64, strict=True)
# Holds every live `s`, not "bad".
_S_ENUM = pl.Enum([str(x) for x in range(200)])


def _filter_in_reader_scan(
    tmp_path: Path, parallel: Literal["auto", "columns", "row_groups"] = "auto"
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """A scan of two files of 100 rows, and its live rows."""
    import pyarrow as pa

    # 10 rows per row group, so that the reader skips row groups.
    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            row_group_size=10,
            id=(1, pa.array(ids, pa.int64())),
            v=(2, [f"v{x % 7}" for x in ids]),
            x=(3, pa.array([x * 10 for x in ids], pa.int64())),
            s=(4, ["bad" if x in _DELETED_IDS else str(x) for x in ids]),
        )
        for i, ids in enumerate([range(100), range(100, 200)])
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array(sorted(_DELETED_IDS), pa.int64()))
    )
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(
            id=(1, pa.int64()),
            v=(2, pa.string()),
            x=(3, pa.int64()),
            s=(4, pa.string()),
        ),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        parallel=parallel,
    )
    live = (
        pl.DataFrame({"id": [x for x in range(200) if x not in _DELETED_IDS]})
        .with_columns(
            v=pl.format("v{}", pl.col("id") % 7),
            x=pl.col("id") * 10,
            s=pl.col("id").cast(pl.String),
        )
        .lazy()
    )
    return q, live


def _assert_filter_in_reader(
    q: pl.LazyFrame,
    live: pl.LazyFrame,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    pushed: bool | None,
    n_columns: int,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Compare `query(q)` with the live rows and two passes, and the reader's filter."""
    expect = query(live).collect()
    out, log = _collect_verbose(query(q), plmonkeypatch, capfd)
    assert_frame_equal(out, expect)
    assert_frame_equal(query(_two_passes(q)).collect(), expect)
    assert "single pass" in log
    if pushed is not None:
        data_reads = _data_reads(log, n_columns)
        assert data_reads
        assert all(_reader_predicate(pushed) in x for x in data_reads)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("query", "pushed"),
    [
        # The key is only in the filter.
        (lambda q: q.filter(pl.col("id") < 45).select("v"), True),
        (lambda q: q.filter(pl.col("id") == 42).select("v"), True),
        (lambda q: q.filter(pl.col("id").is_in([3, 4, 150])).select(pl.len()), True),
        (lambda q: q.filter(pl.col("id").is_between(15, 20)).select("v"), True),
        (lambda q: q.filter(pl.col("id").is_null()).select("v"), True),
        # The key is not in the scan's projection.
        (lambda q: q.filter(pl.col("x") > 1400).select("v"), True),
        (lambda q: q.filter((pl.col("x") < 500) & (pl.col("v") != "v1")), True),
        # The key is in the output, another column only in the filter.
        (lambda q: q.filter(pl.col("x") > 300).select("id"), True),
        (lambda q: q.filter((pl.col("id") > 10) & (pl.col("x") < 1600)), True),
        (lambda q: q.filter(pl.col("id") == 150).select("id", "v"), True),
        (lambda q: q.filter(~(pl.col("id") >= 20) | (pl.col("id") == 160)), True),
        # Deleted rows hold an `s` that does not cast to an integer.
        (
            lambda q: q.filter((_STRICT_S > 150) | (pl.col("id") < 10)).select("v"),
            False,
        ),
        (lambda q: q.filter(pl.col("s").cast(pl.Int64, strict=False) > 50), False),
        (
            lambda q: q.filter(
                pl.col("s").map_batches(
                    lambda s: s.cast(pl.Int64) > 50,
                    return_dtype=pl.Boolean,
                    is_elementwise=True,
                )
            ).select("v"),
            False,
        ),
        # Enum operands stay after the probe: comparing "bad" to an Enum raises.
        (lambda q: q.filter(pl.col("s") < pl.lit("40", dtype=_S_ENUM)), False),
        (
            lambda q: q.filter(
                pl.col("s").is_in(pl.Series(["5", "40"], dtype=_S_ENUM).implode())
            ),
            False,
        ),
        # Deleted rows would be the top k.
        (lambda q: q.sort("x", descending=True).head(3), True),
        (lambda q: q.select(pl.col("id").bottom_k(4).sort()), None),
        (
            lambda q: (
                q.filter(pl.col("x") > 1000)
                .sort("id", descending=True)
                .head(4)
                .select("v")
            ),
            True,
        ),
        # Ends the scan early.
        (lambda q: q.filter(pl.col("id") > 140).head(5), None),
    ],
)
def test_scan_equality_deletes_filter_in_reader(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    pushed: bool | None,
) -> None:
    q, live = _filter_in_reader_scan(tmp_path)
    _assert_filter_in_reader(q, live, query, pushed, 4, plmonkeypatch, capfd)


@pytest.mark.write_disk
@pytest.mark.parametrize("parallel", ["columns", "row_groups"])
@pytest.mark.parametrize(
    ("query", "pushed"),
    [
        (lambda q: q.filter(pl.col("id") < 45).select("v"), True),
        (lambda q: q.filter(pl.col("id") == 150).select("id", "v"), True),
        (lambda q: q.filter((pl.col("x") < 500) & (pl.col("v") != "v1")), True),
        (
            lambda q: q.filter((_STRICT_S > 150) | (pl.col("id") < 10)).select("v"),
            False,
        ),
        (lambda q: q.sort("x", descending=True).head(3), True),
        (lambda q: q.filter(pl.col("id") > 140).head(5), None),
    ],
)
def test_scan_equality_deletes_filter_in_reader_and_after_probe(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    parallel: Literal["columns", "row_groups"],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    pushed: bool | None,
) -> None:
    # The reader filters only partly: the filter runs again after the probe.
    q, live = _filter_in_reader_scan(tmp_path, parallel)
    _assert_filter_in_reader(q, live, query, pushed, 4, plmonkeypatch, capfd)


_DTYPE_DELETED_IDS = [0, 7, 13, 14, 35, 42, 50, 58]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("query", "pushed"),
    [
        (lambda q: q.filter(pl.col("n").is_not_null()).select("id"), True),
        (lambda q: q.filter(pl.col("n").eq_missing(pl.col("m"))).select("id"), True),
        (lambda q: q.filter(pl.col("f") > 2.5).select("id"), True),
        (lambda q: q.filter(pl.col("f") == float("nan")).select("id"), True),
        (lambda q: q.filter(pl.col("f").is_nan()).select("id"), False),
        (lambda q: q.filter(pl.col("d") > Decimal("1.50")).select("id"), True),
        (lambda q: q.filter(pl.col("d") <= 2).select("id"), True),
        # Casts the column to the bounds' type.
        (
            lambda q: q.filter(
                pl.col("d").is_between(Decimal("0.5"), Decimal("1.25"))
            ).select("id"),
            False,
        ),
        # The needle is cast to the literal's type, or matches nothing.
        (
            lambda q: q.filter(
                pl.col("id").is_in(pl.Series([13, 14, 40], dtype=pl.Int32).implode())
            ).select("id"),
            True,
        ),
        (lambda q: q.filter(pl.col("w").is_in([14, 15, 2**40])).select("id"), True),
    ],
)
def test_scan_equality_deletes_filter_in_reader_dtypes(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    pushed: bool | None,
) -> None:
    import pyarrow as pa

    ids = range(60)
    columns = {
        "id": (pa.int64(), list(ids)),
        "n": (pa.int64(), [None if x % 5 == 0 else x for x in ids]),
        "m": (pa.int64(), [x % 4 for x in ids]),
        "f": (pa.float64(), [float("nan") if x % 7 == 0 else x / 10 for x in ids]),
        "d": (pa.decimal128(10, 2), [Decimal(x * 5).scaleb(-2) for x in ids]),
        "w": (pa.int32(), list(ids)),
    }
    table = pa.table({k: pa.array(v, t) for k, (t, v) in columns.items()})
    field_ids = {k: i + 1 for i, k in enumerate(columns)}
    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            row_group_size=10,
            **{
                k: (field_ids[k], table[k].combine_chunks().slice(30 * i, 30))
                for k in columns
            },
        )
        for i in range(2)
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array(_DTYPE_DELETED_IDS, pa.int64()))
    )
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(**{k: (field_ids[k], t) for k, (t, _) in columns.items()}),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
    )
    live = pl.DataFrame(table).filter(~pl.col("id").is_in(_DTYPE_DELETED_IDS)).lazy()

    _assert_filter_in_reader(q, live, query, pushed, 6, plmonkeypatch, capfd)


@pytest.mark.write_disk
def test_scan_equality_deletes_is_in_of_other_type(tmp_path: Path) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(
        tmp_path / "d.parquet", id=(1, pa.array([1, 2, 3], pa.int64()))
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    schema = _iceberg_schema(id=(1, pa.int64()))
    q = _scan_with_equality_deletes(
        [source], schema, [(schema, None, [(delete, 2)])], {0: (1, [0])}
    )

    # Float values in integer data raise, in both reads.
    for scan in [q, _two_passes(q)]:
        with pytest.raises(
            pl.exceptions.InvalidOperationError, match="cannot check for Int64 values"
        ):
            scan.filter(pl.col("id").is_in([1.0, 2.5])).collect()


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("predicate", "columns"),
    [
        (pl.col("k1") < 3, ["k2"]),
        (pl.col("k1") >= 9, ["y"]),
        (pl.col("k2") == "b3", ["y"]),
        (pl.col("y") > 30, ["y"]),
    ],
)
def test_scan_equality_deletes_filter_in_reader_composite_key(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    predicate: pl.Expr,
    columns: list[str],
) -> None:
    import pyarrow as pa

    rows = [(i // 4, f"b{i % 4}", i) for i in range(40)]
    source = _iceberg_parquet(
        tmp_path / "d.parquet",
        row_group_size=4,
        k1=(1, pa.array([r[0] for r in rows], pa.int64())),
        k2=(2, pa.array([r[1] for r in rows], pa.string())),
        y=(3, pa.array([r[2] for r in rows], pa.int64())),
    )
    deleted = [(0, "b1"), (2, "b0"), (9, "b3"), (5, "zz")]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet",
        k1=(1, pa.array([d[0] for d in deleted], pa.int64())),
        k2=(2, pa.array([d[1] for d in deleted], pa.string())),
    )
    key_schema = _iceberg_schema(k1=(1, pa.int64()), k2=(2, pa.string()))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(k1=(1, pa.int64()), k2=(2, pa.string()), y=(3, pa.int64())),
        [(key_schema, None, [(delete, 2)])],
        {0: (1, [0])},
    )
    live = pl.DataFrame(
        [r for r in rows if r[:2] not in deleted],
        schema={"k1": pl.Int64, "k2": pl.String, "y": pl.Int64},
        orient="row",
    )

    expect = live.filter(predicate).select(columns)
    out, log = _collect_verbose(
        q.filter(predicate).select(columns), plmonkeypatch, capfd
    )
    assert_frame_equal(out, expect)
    assert_frame_equal(
        _two_passes(q).filter(predicate).select(columns).collect(), expect
    )
    data_reads = _data_reads(log, 3)
    assert len(data_reads) == 1
    assert _reader_predicate() in data_reads[0]


@pytest.mark.write_disk
def test_scan_equality_deletes_all_rows_deleted_or_empty_file(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(tmp_path / "d0.parquet", id=(1, pa.array([1, 2], pa.int64()))),
        _iceberg_parquet(tmp_path / "d1.parquet", id=(1, pa.array([], pa.int64()))),
    ]
    schema = _iceberg_schema(id=(1, pa.int64()))
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array([1, 2], pa.int64()))
    )
    q = _scan_with_equality_deletes(
        sources, schema, [(schema, None, [(delete, 2)])], {0: (1, [0]), 1: (1, [0])}
    )
    assert_frame_equal(q.collect(), pl.DataFrame({"id": []}, schema={"id": pl.Int64}))
    assert q.select(pl.len()).collect().item() == 0
    # One line per data file, also for the empty file that is not read.
    out, log = _collect_verbose(q, plmonkeypatch, capfd)
    assert out.height == 0
    assert "scan_source_idx: 1: skip read (0 rows)" in log
    assert _probe_lines(log) == {
        0: ["single pass, rows probed: 2, deleted: 2"],
        1: ["single pass, rows probed: 0, deleted: 0"],
    }

    # A delete file that cannot be read raises, also for an empty data file.
    missing = str(tmp_path / "missing.parquet")
    for files in [{1: (1, [0])}, {0: (1, [0]), 1: (1, [0])}]:
        q = _scan_with_equality_deletes(
            sources, schema, [(schema, None, [(missing, 2)])], files
        )
        with pytest.raises((OSError, pl.exceptions.ComputeError)):
            q.collect()
        with pytest.raises((OSError, pl.exceptions.ComputeError)):
            q.select(pl.len()).collect()


@pytest.mark.write_disk
def test_scan_equality_deletes_name_mapping_shared_by_reused_key(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    import pyarrow as pa

    # `b` precedes the key `a` and maps the same name: the key reads as missing in
    # the data read and as `x` in the key read.
    source = str(tmp_path / "d.parquet")
    pl.DataFrame({"x": [1, 2, 3]}).write_parquet(source)
    delete = _iceberg_parquet(tmp_path / "e.parquet", a=(2, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(b=(1, pa.int64()), a=(2, pa.int64())),
        [(_iceberg_schema(a=(2, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
        name_mapping={1: ["x"], 2: ["x"]},
    )

    out, log = _collect_verbose(q, plmonkeypatch, capfd)
    assert_frame_equal(out, _two_passes(q).collect())
    assert q.select(pl.len()).collect().item() == 2
    assert "scan_source_idx: 0, two passes (key name shared under name mapping)" in log


@pytest.mark.write_disk
def test_scan_equality_deletes_extra_columns_of_scan_projection(tmp_path: Path) -> None:
    import pyarrow as pa

    # A file without field IDs: under the name mapping, the key read for the probe
    # only maps `k` to a table field.
    source = str(tmp_path / "d.parquet")
    pl.DataFrame({"k": [1, 2], "v": ["a", "b"]}).write_parquet(source)
    delete = _iceberg_parquet(tmp_path / "e.parquet", k=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(k=(1, pa.int64()), v=(2, pa.string())),
        [(_iceberg_schema(k=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
        name_mapping={1: ["k"], 2: ["v"]},
        extra_columns="raise",
    )

    def outcome(q: pl.LazyFrame) -> Any:
        try:
            return q.collect().rows()
        except pl.exceptions.SchemaError as e:
            return str(e)

    assert outcome(q) == [(1, "a")]
    assert outcome(q.select("v")) == outcome(_two_passes(q).select("v"))


@pytest.mark.write_disk
def test_scan_equality_deletes_renamed_key_and_key_of_other_type(
    tmp_path: Path,
) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(
        tmp_path / "d.parquet", old=(1, pa.array([1, 2, 3], pa.int32()))
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", k=(1, pa.array([2], pa.int32())))
    for key_type in [pa.int64(), pa.int32()]:
        q = _scan_with_equality_deletes(
            [source],
            _iceberg_schema(id=(1, pa.int64())),
            [(_iceberg_schema(id=(1, key_type)), None, [(delete, 2)])],
            {0: (1, [0])},
        )
        expect = pl.DataFrame({"id": [1, 3]})
        assert_frame_equal(q.collect(), expect)
        assert_frame_equal(_two_passes(q).collect(), expect)


@pytest.mark.write_disk
def test_scan_equality_deletes_hidden_key_name_in_use(tmp_path: Path) -> None:
    import pyarrow as pa

    source = _iceberg_parquet(
        tmp_path / "d.parquet",
        id=(1, pa.array([1, 2], pa.int64())),
        __polars_equality_key_1=(2, ["a", "b"]),
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(id=(1, pa.int64()), __polars_equality_key_1=(2, pa.string())),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
        include_file_paths="path",
    ).select("__polars_equality_key_1", "path")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"__polars_equality_key_1": ["a"], "path": [source]}),
    )


@pytest.mark.write_disk
def test_scan_equality_deletes_fallible_ops_see_live_rows_only(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import pyarrow as pa

    # The deleted row holds a `v` that does not cast to an integer, and a timestamp
    # that overflows microseconds.
    source = _iceberg_parquet(
        tmp_path / "d.parquet",
        id=(1, pa.array([1, 2, 3], pa.int64())),
        v=(2, ["1", "x", "3"]),
        t=(3, pa.array([1, 9_300_000_000_000_000, 3], pa.timestamp("ms"))),
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(
            id=(1, pa.int64()), v=(2, pa.string()), t=(3, pa.timestamp("us"))
        ),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
    )

    def query(q: pl.LazyFrame) -> pl.LazyFrame:
        return q.filter(pl.col("v").cast(pl.Int64, strict=True) > 1).select("id")

    expect = pl.DataFrame({"id": [3]})
    assert_frame_equal(query(q).collect(), expect)
    assert_frame_equal(query(_two_passes(q)).collect(), expect)

    # Casts applied after the reader.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")
    expect = pl.DataFrame(
        {"id": [1, 3], "t": [1000, 3000]}, schema={"id": pl.Int64, "t": pl.Datetime()}
    )
    assert_frame_equal(q.select("id", "t").collect(), expect)
    assert_frame_equal(_two_passes(q).select("id", "t").collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("k_type", "layout"), [("int32", "packed"), ("string", "row-encoded")]
)
@pytest.mark.parametrize(
    ("partition_value", "expect_ids"), [(None, [1, 3, 3]), (7, [2, 3])]
)
def test_scan_equality_deletes_composite_key_missing_from_data_file(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    k_type: str,
    layout: str,
    partition_value: int | None,
    expect_ids: list[int],
) -> None:
    import pyarrow as pa

    def k(*values: int | None) -> Any:
        return pa.array(values, pa.int32()).cast(pa.type_for_alias(k_type))

    # Key `(id, k)`: `k` is missing from `d0`, a constant next to `id` there.
    sources = [
        _iceberg_parquet(
            tmp_path / "d0.parquet", id=(1, pa.array([1, 2, 3], pa.int64()))
        ),
        _iceberg_parquet(
            tmp_path / "d1.parquet",
            id=(1, pa.array([1, 2, 3], pa.int64())),
            k=(2, k(7, None, 8)),
        ),
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet",
        id=(1, pa.array([1, 2, 3], pa.int64())),
        k=(2, k(7, None, 7)),
    )
    key_schema = _iceberg_schema(id=(1, pa.int64()), k=(2, pa.type_for_alias(k_type)))
    scan = partial(
        _scan_with_equality_deletes,
        sources,
        key_schema,
        [(key_schema, None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        # `k` reads as null in `d0`, or as its identity-partition value.
        default_values=None
        if partition_value is None
        else ({2: pl.Series(k(partition_value, None))}, {}, {}),
    )

    out, log = _collect_verbose(scan().select("id"), plmonkeypatch, capfd)
    assert out["id"].to_list() == expect_ids
    assert scan().select(pl.len()).collect().item() == len(expect_ids)
    _assert_mask_path_agrees(scan, 2, write_position_deletes, plmonkeypatch, capfd)
    assert f"({layout})" in log
    assert log.count("single pass") == 2

    # Filters on the key, with `k` a constant in `d0`.
    for predicate in [pl.col("id") >= 2, pl.col("k").is_null() | (pl.col("id") == 1)]:
        log = _assert_mask_path_agrees(
            scan,
            2,
            write_position_deletes,
            plmonkeypatch,
            capfd,
            query=lambda q, p=predicate: q.filter(p).select("id"),
        )
        _assert_filter_in_data_reads(log, 2)


@pytest.mark.write_disk
def test_scan_equality_deletes_two_groups_one_constant(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    # `k` is missing from `d0` and `d1`: their identity-partition values 5 and null.
    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet", id=(1, pa.array(ids, pa.int64())), **k
        )
        for i, (ids, k) in enumerate(
            [
                ([1, 2, 3], {}),
                ([4, 5, 6], {}),
                ([7, 8, 9], {"k": (2, pa.array([9, 10, 11], pa.int64()))}),
            ]
        )
    ]
    delete_k = _iceberg_parquet(
        tmp_path / "ek.parquet", k=(2, pa.array([5, 10], pa.int64()))
    )
    delete_id = _iceberg_parquet(
        tmp_path / "eid.parquet", id=(1, pa.array([5, 7], pa.int64()))
    )
    scan = partial(
        _scan_with_equality_deletes,
        sources,
        _iceberg_schema(id=(1, pa.int64()), k=(2, pa.int64())),
        # The group of `k` first: it deletes all of `d0` and nothing of `d1`.
        [
            (_iceberg_schema(k=(2, pa.int64())), None, [(delete_k, 2)]),
            (_iceberg_schema(id=(1, pa.int64())), None, [(delete_id, 2)]),
        ],
        dict.fromkeys(range(3), (1, [0, 1])),
        default_values=({2: pl.Series([5, None, None], dtype=pl.Int64)}, {}, {}),
    )

    assert_frame_equal(
        scan().collect(), pl.DataFrame({"id": [4, 6, 9], "k": [None, None, 11]})
    )
    assert scan().select(pl.len()).collect().item() == 3
    _assert_mask_path_agrees(scan, 3, write_position_deletes, plmonkeypatch, capfd)


@pytest.mark.write_disk
def test_scan_equality_deletes_hidden_key_with_struct_field_selection(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    s_type = pa.struct(
        [
            pa.field("x", pa.int64(), metadata={"PARQUET:field_id": "3"}),
            pa.field("y", pa.string(), metadata={"PARQUET:field_id": "4"}),
        ]
    )
    source = _iceberg_parquet(
        tmp_path / "d.parquet",
        id=(1, pa.array([1, 2, 3], pa.int64())),
        s=(2, pa.array([{"x": i, "y": str(i)} for i in [10, 20, 30]], s_type)),
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    scan = partial(
        _scan_with_equality_deletes,
        [source],
        _iceberg_schema(id=(1, pa.int64()), s=(2, s_type)),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
    )

    def query(q: pl.LazyFrame) -> pl.LazyFrame:
        return q.select(pl.col("s").struct.field("x"))

    assert "PROJECT FIELDS: s{x}" in query(scan()).explain()
    out, log = _collect_verbose(query(scan()), plmonkeypatch, capfd)
    assert out["x"].to_list() == [10, 30]
    _assert_mask_path_agrees(
        scan, 1, write_position_deletes, plmonkeypatch, capfd, query=query
    )
    assert "single pass" in log
    assert len(_data_reads(log, 2)) == 1
    assert "project: 2 / 2" in _data_reads(log, 2)[0]


@pytest.mark.write_disk
def test_scan_equality_deletes_file_paths_filter_and_hidden_key(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            row_group_size=2,
            id=(1, pa.array(ids, pa.int64())),
            v=(2, v),
        )
        for i, (ids, v) in enumerate(
            [([1, 2, 3], ["a", "b", "c"]), ([4, 5], ["d", "e"])]
        )
    ]
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array([2, 4], pa.int64()))
    )
    scan = partial(
        _scan_with_equality_deletes,
        sources,
        _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        include_file_paths="path",
    )

    for query, expect in [
        (
            lambda q: q.filter(pl.col("v") != "a").select("path", "v"),
            pl.DataFrame({"path": sources, "v": ["c", "e"]}),
        ),
        (
            lambda q: q.filter(pl.col("path") == sources[1]).select("v"),
            pl.DataFrame({"v": ["e"]}),
        ),
    ]:
        out, log = _collect_verbose(query(scan()), plmonkeypatch, capfd)
        assert_frame_equal(out, expect)
        _assert_mask_path_agrees(
            scan, 2, write_position_deletes, plmonkeypatch, capfd, query=query
        )
        assert "single pass" in log
        data_reads = _data_reads(log, 2)
        assert data_reads
        assert all("project: 2 / 2" in x for x in data_reads)


@pytest.mark.write_disk
def test_scan_equality_deletes_early_stop_while_key_maps_build(tmp_path: Path) -> None:
    import pyarrow as pa

    # `d0` has a group of one key, the other files a group of many keys. The query
    # can end once `d0` is read, while the large map builds.
    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            id=(1, pa.array(range(10 * i, 10 * i + 4), pa.int64())),
        )
        for i in range(8)
    ]
    small = _iceberg_parquet(tmp_path / "e0.parquet", id=(1, pa.array([0], pa.int64())))
    # The odd keys from 11 on.
    large = _iceberg_parquet(
        tmp_path / "e1.parquet",
        id=(1, pl.int_range(11, 1_000_011, 2, eager=True).to_arrow()),
    )
    key_schema = _iceberg_schema(id=(1, pa.int64()))
    q = _scan_with_equality_deletes(
        sources,
        key_schema,
        [(key_schema, None, [(small, 2)]), (key_schema, None, [(large, 2)])],
        {0: (1, [0]), **{i: (1, [1]) for i in range(1, 8)}},
    )

    # The slice is above the filter, not in the scan.
    assert q.filter(pl.col("id") > 0).head(1).collect()["id"].to_list() == [1]
    assert q.select(pl.len()).collect().item() == 3 + 7 * 2
