from __future__ import annotations

import io
import re
import subprocess
import sys
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal

import pytest

import polars as pl
from polars.testing import assert_frame_equal
from tests.unit.io.conftest import normalize_path_separator_pl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars._typing import EngineType, IcebergPositionDeleteFiles, RowLineage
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
    position_deletes: IcebergPositionDeleteFiles | None = None,
    name_mapping: dict[int, list[str]] | None = None,
    default_values: Any = None,
    include_file_paths: str | None = None,
    extra_columns: Literal["ignore", "raise"] = "ignore",
    parallel: Literal["auto", "columns", "row_groups"] = "auto",
    file_row_position: str | None = None,
    row_lineage: RowLineage | None = None,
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
        _file_row_position=file_row_position,
        _row_lineage=row_lineage,
        _expand_paths=row_lineage is None,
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
def test_scan_equality_deletes_multiple_key_columns_with_nulls(tmp_path: Path) -> None:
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
    q = _scan_with_equality_deletes(
        [source], schema, [(schema, None, [(delete, 2)])], {0: (1, [0])}
    )

    expect = pl.DataFrame({"a": [None, 1], "b": [2, 1]})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)


@pytest.mark.write_disk
def test_scan_equality_deletes_two_groups(tmp_path: Path) -> None:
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
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(a=(1, pa.int64()), b=(2, pa.int64())),
        [
            (_iceberg_schema(a=(1, pa.int64())), None, [(delete_a, 2)]),
            (_iceberg_schema(b=(2, pa.int64())), None, [(delete_b, 2)]),
        ],
        {0: (1, [0, 1])},
    )

    expect = pl.DataFrame({"a": [3], "b": [30]})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("positions", [[0], [0, 100]])
def test_scan_equality_and_position_deletes(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    positions: list[int],
    shared: bool,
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
        position_deletes=(
            # The delete rows name the data file path "".
            {0: ("", [(write_position_deletes(pl.Series(positions)), True)])}
            if shared
            else {0: [write_position_deletes(pl.Series(positions))]}
        ),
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
    # Only the key is read, and it is a constant in `d0`.
    assert q.select(pl.len()).collect().item() == len(expect_ids)
    assert_frame_equal(
        q.filter(pl.col("k").is_null()).select("id").collect(),
        _two_passes(q).filter(pl.col("k").is_null()).select("id").collect(),
    )


@pytest.mark.write_disk
def test_scan_equality_deletes_promoted_key(tmp_path: Path) -> None:
    import pyarrow as pa

    # The file holds the key as int32, under an older name.
    source = _iceberg_parquet(
        tmp_path / "d.parquet", old=(1, pa.array([1, 2], pa.int32()))
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    schema = _iceberg_schema(id=(1, pa.int64()))
    q = _scan_with_equality_deletes(
        [source], schema, [(schema, None, [(delete, 2)])], {0: (1, [0])}
    )

    expect = pl.DataFrame({"id": [1]})
    # The reader casts the key for the filter.
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda q: q,
        lambda q: q.filter(pl.col("id") > 0),
    ]
    for query in queries:
        assert_frame_equal(query(q).collect(), expect)
        assert_frame_equal(query(_two_passes(q)).collect(), expect)


@pytest.mark.write_disk
def test_scan_equality_deletes_name_mapped_data_file(tmp_path: Path) -> None:
    import pyarrow as pa

    source = tmp_path / "d.parquet"
    pl.DataFrame({"old_id": [1, 2, 3], "v": ["a", "b", "c"]}).write_parquet(source)
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [str(source)],
        _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
        name_mapping={1: ["old_id"], 2: ["v"]},
    )

    expect = pl.DataFrame({"id": [1, 3], "v": ["a", "c"]})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)
    # The key is not projected.
    assert_frame_equal(q.select("v").collect(), expect.select("v"))
    assert q.select(pl.len()).collect().item() == 2
    # The reader renames the key for the filter.
    for query in [q, _two_passes(q)]:
        out = query.filter(pl.col("id") >= 2).select("v").collect()
        assert_frame_equal(out, pl.DataFrame({"v": ["c"]}))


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
    assert_frame_equal(_two_passes(q).collect(), expect)


@pytest.mark.write_disk
def test_scan_equality_deletes_string_key(tmp_path: Path) -> None:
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
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(k=(1, pa.string()), v=(2, pa.int64())),
        [(_iceberg_schema(k=(1, pa.string())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
    )

    expect = pl.DataFrame({"k": ["bb", "ccc", "", "bb"], "v": [2, 4, 5, 6]})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)
    # The key is not projected.
    assert_frame_equal(q.select("v").collect(), expect.select("v"))


@pytest.mark.write_disk
@pytest.mark.parametrize("field_ids", [True, False])
def test_scan_equality_deletes_dropped_key_name_in_use(
    tmp_path: Path,
    field_ids: bool,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    # Key `id` (field 1) was dropped, then a new `id` (field 3) was added.
    if field_ids:
        source = _iceberg_parquet(
            tmp_path / "d.parquet",
            id=(1, pa.array([1, 2, 3], pa.int64())),
            v=(2, ["a", "b", "c"]),
        )
        name_mapping = key_names = None
    else:
        # The name mapping gives `id` to both fields.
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

    expect = pl.DataFrame(
        {"v": ["a", "c"], "id": [None, None] if field_ids else [1, 3]},
        schema={"v": pl.String, "id": pl.Int64},
    )
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)
    assert_frame_equal(q.select("v").collect(), expect.select("v"))
    assert q.select(pl.len()).collect().item() == 2
    if not field_ids:
        _, log = _collect_verbose(q, plmonkeypatch, capfd)
        assert _probe_lines(log) == {
            0: "two passes (key name shared under name mapping)"
        }


def _two_passes(q: pl.LazyFrame) -> pl.LazyFrame:
    # A slice in the scan makes every file use two passes.
    return q.head(10**9)


def _collect_verbose(
    q: pl.LazyFrame, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> tuple[pl.DataFrame, str]:
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        # The reader gets filters only with its capabilities.
        cx.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "0")
        capfd.readouterr()
        out = q.collect(engine="streaming")
        return out, capfd.readouterr().err


def _probe_lines(log: str) -> dict[int, str]:
    """The read path per data file, by its index, and where a single pass filters."""
    return {
        int(m[1]): m[2]
        for m in re.finditer(
            r"^\[EqualityDeletes\]: scan_source_idx: (\d+), "
            r"(single pass(?:, filter: [^,]+)?|two passes \([^)]*\))",
            log,
            re.MULTILINE,
        )
    }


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

    # A new scan per query: a scan whose schema is resolved takes no row index.
    def scan(position_deletes: dict[int, list[str]] | None = None) -> pl.LazyFrame:
        return _scan_with_equality_deletes(
            sources,
            _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
            [(key_schema, None, [(delete, 2)])],
            {0: (1, [0]), 1: (1, [0])},
            position_deletes=position_deletes,
        )

    ids = [1, 3, 4, 5, 6, 8]
    expect = pl.LazyFrame({"id": ids, "v": [str(x) for x in ids]})
    cases: list[tuple[Callable[[pl.LazyFrame], pl.LazyFrame], str]] = [
        (lambda q: q, "single pass"),
        (_two_passes, "two passes (slice)"),
        # The filter takes the row index into the scan.
        (
            lambda q: q.with_row_index().filter(pl.col("v") != "x"),
            "two passes (row index)",
        ),
    ]
    for query, path in cases:
        out, log = _collect_verbose(query(scan()), plmonkeypatch, capfd)
        assert_frame_equal(out, query(expect).collect())
        assert _probe_lines(log) == {0: path, 1: path}

    out, log = _collect_verbose(
        scan({0: [write_position_deletes(pl.Series([0]))]}), plmonkeypatch, capfd
    )
    assert out["id"].to_list() == [3, 4, 5, 6, 8]
    assert _probe_lines(log) == {0: "two passes (position deletes)", 1: "single pass"}


_DELETED_IDS = {3, 17, 42, 150, 151, 197, 198, 199}
_STRICT_S = pl.col("s").cast(pl.Int64, strict=True)
# Holds the `s` of every live row, but not "bad".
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


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("query", "parallel", "filter_at"),
    [
        # The key is only in the filter.
        (lambda q: q.filter(pl.col("id") < 45).select("v"), "auto", "reader"),
        (lambda q: q.filter(pl.col("id") == 42).select("v"), "auto", None),
        (
            lambda q: q.filter(pl.col("id").is_in([3, 4, 150])).select(pl.len()),
            "auto",
            None,
        ),
        (lambda q: q.filter(pl.col("id").is_null()).select("v"), "auto", None),
        # The key is not in the scan's projection.
        (lambda q: q.filter(pl.col("x") > 1400).select("v"), "auto", "reader"),
        # The key is in the output, and another column is only in the filter.
        (lambda q: q.filter(pl.col("x") > 300).select("id"), "auto", None),
        (
            lambda q: q.filter(~(pl.col("id") >= 20) | (pl.col("id") == 160)),
            "auto",
            None,
        ),
        # Deleted rows hold an `s` that does not cast to an integer, or compare with
        # the Enum: these filters raise if the reader applies them.
        (
            lambda q: q.filter((_STRICT_S > 150) | (pl.col("id") < 10)).select("v"),
            "auto",
            "after probe (fallible)",
        ),
        (
            lambda q: q.filter(pl.col("s") < pl.lit("40", dtype=_S_ENUM)),
            "auto",
            None,
        ),
        # Deleted rows would be the top k.
        (lambda q: q.sort("x", descending=True).head(3), "auto", "reader"),
        (lambda q: q.filter(pl.col("id") > 140).head(5), "auto", None),
        # The reader filters only partly, so the filter also runs after the probe.
        (
            lambda q: q.filter(pl.col("id") < 45).select("v"),
            "row_groups",
            "reader and after probe",
        ),
        (
            lambda q: q.filter((_STRICT_S > 150) | (pl.col("id") < 10)).select("v"),
            "row_groups",
            None,
        ),
    ],
)
def test_scan_equality_deletes_filter_in_reader(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    parallel: Literal["auto", "row_groups"],
    filter_at: str | None,
) -> None:
    q, live = _filter_in_reader_scan(tmp_path, parallel)

    expect = query(live).collect()
    assert_frame_equal(query(q).collect(), expect)
    assert_frame_equal(query(_two_passes(q)).collect(), expect)
    if filter_at is not None:
        out, log = _collect_verbose(query(q), plmonkeypatch, capfd)
        assert_frame_equal(out, expect)
        path = f"single pass, filter: {filter_at}"
        assert _probe_lines(log) == {0: path, 1: path}


@pytest.mark.write_disk
def test_scan_equality_deletes_all_rows_deleted_or_empty_file(tmp_path: Path) -> None:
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

    expect = pl.DataFrame({"id": []}, schema={"id": pl.Int64})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)
    assert q.select(pl.len()).collect().item() == 0


@pytest.mark.write_disk
def test_scan_equality_deletes_fallible_ops_see_live_rows_only(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import pyarrow as pa

    # The deleted row holds a timestamp that overflows microseconds.
    source = _iceberg_parquet(
        tmp_path / "d.parquet",
        id=(1, pa.array([1, 2, 3], pa.int64())),
        t=(2, pa.array([1, 9_300_000_000_000_000, 3], pa.timestamp("ms"))),
    )
    delete = _iceberg_parquet(tmp_path / "e.parquet", id=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        [source],
        _iceberg_schema(id=(1, pa.int64()), t=(2, pa.timestamp("us"))),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0])},
    )

    # The cast runs after the reader.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")
    expect = pl.DataFrame(
        {"id": [1, 3], "t": [1000, 3000]}, schema={"id": pl.Int64, "t": pl.Datetime()}
    )
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("k_type", "partition_value", "expect_ids"),
    [("int32", None, [1, 3, 3]), ("string", 7, [2, 3])],
)
def test_scan_equality_deletes_composite_key_missing_from_data_file(
    tmp_path: Path, k_type: str, partition_value: int | None, expect_ids: list[int]
) -> None:
    import pyarrow as pa

    def k(*values: int | None) -> Any:
        return pa.array(values, pa.int32()).cast(pa.type_for_alias(k_type))

    # The key is `(id, k)`, and `k` is missing from `d0`, where it is a constant.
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
    q = _scan_with_equality_deletes(
        sources,
        key_schema,
        [(key_schema, None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        # `k` reads as null in `d0`, or as its identity-partition value.
        default_values=None
        if partition_value is None
        else ({2: pl.Series(k(partition_value, None))}, {}, {}),
    )

    assert q.select("id").collect()["id"].to_list() == expect_ids
    assert q.select(pl.len()).collect().item() == len(expect_ids)
    for predicate in [
        pl.col("id") >= 2,
        pl.col("k").is_null() | (pl.col("id") == 1),
        # A constant key next to a key column.
        pl.col("id") == 3,
    ]:
        assert_frame_equal(
            q.filter(predicate).select("id").collect(),
            _two_passes(q).filter(predicate).select("id").collect(),
        )


@pytest.mark.write_disk
def test_scan_equality_deletes_two_groups_one_constant(tmp_path: Path) -> None:
    import pyarrow as pa

    # `k` is missing from `d0` and `d1`, whose identity-partition values are 5 and null.
    sources = [
        _iceberg_parquet(tmp_path / "d0.parquet", id=(1, [1, 2, 3])),
        _iceberg_parquet(tmp_path / "d1.parquet", id=(1, [4, 5, 6])),
        _iceberg_parquet(
            tmp_path / "d2.parquet",
            id=(1, [7, 8, 9]),
            k=(2, [9, 10, 11]),
        ),
    ]
    delete_k = _iceberg_parquet(
        tmp_path / "ek.parquet", k=(2, pa.array([5, 10], pa.int64()))
    )
    delete_id = _iceberg_parquet(
        tmp_path / "eid.parquet", id=(1, pa.array([5, 7], pa.int64()))
    )
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(id=(1, pa.int64()), k=(2, pa.int64())),
        # The group of `k` comes first. It deletes all of `d0` and nothing of `d1`.
        [
            (_iceberg_schema(k=(2, pa.int64())), None, [(delete_k, 2)]),
            (_iceberg_schema(id=(1, pa.int64())), None, [(delete_id, 2)]),
        ],
        dict.fromkeys(range(3), (1, [0, 1])),
        default_values=({2: pl.Series([5, None, None], dtype=pl.Int64)}, {}, {}),
    )

    expect = pl.DataFrame({"id": [4, 6, 9], "k": [None, None, 11]})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(_two_passes(q).collect(), expect)
    assert q.select(pl.len()).collect().item() == 3


@pytest.mark.write_disk
def test_scan_equality_deletes_file_paths_filter_and_hidden_key(tmp_path: Path) -> None:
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
    q = _scan_with_equality_deletes(
        sources,
        _iceberg_schema(id=(1, pa.int64()), v=(2, pa.string())),
        [(_iceberg_schema(id=(1, pa.int64())), None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        include_file_paths="path",
    )

    # No file is skipped by its path, and the key is read for the probe only. Paths
    # are compared by file name, as the path column holds the normalized path.
    predicate = pl.col("path").str.ends_with("d1.parquet") | (pl.col("v") == "c")
    expect = pl.DataFrame({"path": ["d0.parquet", "d1.parquet"], "v": ["c", "e"]})
    for query in [q, _two_passes(q)]:
        out = query.filter(predicate).select(
            pl.col("path").str.extract(r"([^/\\]+)$"), "v"
        )
        assert_frame_equal(out.collect(), expect)


@pytest.mark.write_disk
def test_scan_equality_deletes_early_stop_while_key_maps_build(tmp_path: Path) -> None:
    import pyarrow as pa

    # `d0` uses a small group and the other files a large one, so the query can end
    # while the large map builds.
    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            id=(1, pa.array(range(10 * i, 10 * i + 4), pa.int64())),
        )
        for i in range(8)
    ]
    small = _iceberg_parquet(tmp_path / "e0.parquet", id=(1, pa.array([0], pa.int64())))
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


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("rows", "data_file_path", "match"),
    [
        # Limited to `a` by its metadata, names `b`.
        ({"file_path": ["b"], "pos": [0]}, "a", "metadata limits it"),
        # Several data files, without a data file path.
        ({"file_path": ["a", "b"], "pos": [0, 1]}, None, "several data files"),
        ({"file_path": ["a"], "pos": [-1]}, "a", "negative position"),
        ({"file_path": [None], "pos": [0]}, "a", "null"),
    ],
)
def test_scan_row_deletions_invalid_position_delete_file(
    tmp_path: Path,
    rows: dict[str, list[Any]],
    data_file_path: str | None,
    match: str,
) -> None:
    data = tmp_path / "data.parquet"
    pl.DataFrame({"x": [1, 2, 3]}).write_parquet(data)
    deletes = tmp_path / "deletes.parquet"
    pl.DataFrame(rows, schema={"file_path": pl.String, "pos": pl.Int64}).write_parquet(
        deletes
    )
    files: Any = (
        [str(deletes)]
        if data_file_path is None
        else (data_file_path, [(str(deletes), False)])
    )

    q = pl.scan_parquet(data, _deletion_files=("iceberg", ({0: files}, {})))

    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect()


def _position_scan(
    tmp_path: Path, write_position_deletes: WritePositionDeletes, with_deletes: bool
) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """A scan of four files with file paths and positions, and its live rows."""
    # Row groups of 2 rows, so the reader skips row groups and emits several morsels.
    sizes = [7, 0, 3, 6]
    sources = []
    for i, n in enumerate(sizes):
        path = tmp_path / f"d{i}.parquet"
        pl.DataFrame({"v": [10 * i + j for j in range(n)]}).write_parquet(
            path, row_group_size=2
        )
        sources.append(str(path))
    # File 2 loses every row.
    deletes = {0: [1, 2, 5], 2: [0, 1, 2], 3: [0, 4]} if with_deletes else {}
    q = pl.scan_parquet(
        sources,
        include_file_paths="path",
        _deletion_files=(  # type: ignore[arg-type]
            "iceberg",
            (
                {i: [write_position_deletes(pl.Series(p))] for i, p in deletes.items()},
                {},
            ),
        ),
        _file_row_position="pos",
    )
    expect = pl.DataFrame(
        [
            (10 * i + j, sources[i], j)
            for i, n in enumerate(sizes)
            for j in range(n)
            if j not in deletes.get(i, [])
        ],
        schema={"v": pl.Int64, "path": pl.String, "pos": pl.get_index_type()},
        orient="row",
    ).with_columns(normalize_path_separator_pl(pl.col("path")))
    return q, expect


@pytest.mark.write_disk
@pytest.mark.parametrize("force_empty_capabilities", ["0", "1"])
@pytest.mark.parametrize("with_deletes", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        lambda q: q,
        lambda q: q.select("pos"),
        lambda q: q.select("v"),
        lambda q: q.with_row_index(offset=5),
        # Without deletes, the reader filters and skips row groups.
        lambda q: q.filter(pl.col("v") >= 33),
        lambda q: q.filter(pl.col("v") >= 33).select("pos"),
        lambda q: q.with_row_index().filter(pl.col("v") >= 33),
        lambda q: q.filter(pl.col("pos") == 3),
        lambda q: q.filter(pl.col("pos") == 3).select("v"),
        lambda q: q.slice(2, 4),
        lambda q: q.with_row_index().tail(3),
        # Without deletes, the two scans merge.
        lambda q: pl.concat([q, q]),
    ],
    ids=[
        "all",
        "position_only",
        "position_dropped",
        "row_index",
        "filter",
        "filter_position_only",
        "row_index_filter",
        "filter_on_position",
        "position_only_in_filter",
        "slice",
        "row_index_tail",
        "concat",
    ],
)
def test_scan_file_row_position(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,
    plmonkeypatch: PlMonkeyPatch,
    force_empty_capabilities: str,
    with_deletes: bool,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    plmonkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", force_empty_capabilities
    )
    q, expect = _position_scan(tmp_path, write_position_deletes, with_deletes)
    assert_frame_equal(query(q).collect(), query(expect.lazy()).collect())


@pytest.mark.write_disk
@pytest.mark.parametrize("force_empty_capabilities", ["0", "1"])
def test_scan_file_row_position_single_file_tail(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, force_empty_capabilities: str
) -> None:
    plmonkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", force_empty_capabilities
    )
    path = tmp_path / "d.parquet"
    pl.DataFrame({"v": [10, 11, 12]}).write_parquet(path)
    q = pl.scan_parquet(path, _file_row_position="pos").with_row_index().tail(2)

    expect = pl.DataFrame(
        {"index": [1, 2], "v": [11, 12], "pos": [1, 2]},
        schema={
            "index": pl.get_index_type(),
            "v": pl.Int64,
            "pos": pl.get_index_type(),
        },
    )
    assert_frame_equal(q.collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize("force_empty_capabilities", ["0", "1"])
def test_scan_file_row_position_name_in_file_under_mapping(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, force_empty_capabilities: str
) -> None:
    import pyarrow as pa

    from polars.io.scan_options.cast_options import ScanCastOptions

    plmonkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", force_empty_capabilities
    )
    # Renamed columns: the file still stores `pos` and the internal position name.
    path = _iceberg_parquet(
        tmp_path / "d.parquet",
        row_group_size=2,
        pos=(1, pa.array([7, 7, 7, 7, 7], pa.int64())),
        __POLARS_PHYSICAL_POSITION=(2, pa.array([8, 8, 8, 8, 8], pa.int64())),
    )
    table_schema = _iceberg_schema(a=(1, pa.int64()), b=(2, pa.int64()))
    q = pl.scan_parquet(
        path,
        schema={"a": pl.Int64, "b": pl.Int64},
        cast_options=ScanCastOptions._default_iceberg(),
        _column_mapping=("iceberg-column-mapping", table_schema, None),  # type: ignore[arg-type]
        _file_row_position="pos",
    )

    expect = pl.LazyFrame(
        {"a": [7] * 5, "b": [8] * 5, "pos": [0, 1, 2, 3, 4]},
        schema={"a": pl.Int64, "b": pl.Int64, "pos": pl.get_index_type()},
    )
    assert_frame_equal(q.collect(), expect.collect())
    filtered = q.filter(pl.col("pos") >= 3).select("a")
    assert_frame_equal(
        filtered.collect(), expect.filter(pl.col("pos") >= 3).select("a").collect()
    )


@pytest.mark.write_disk
def test_scan_file_row_position_name_conflict(tmp_path: Path) -> None:
    path = tmp_path / "d.parquet"
    pl.DataFrame({"v": [1]}).write_parquet(path)

    with pytest.raises(pl.exceptions.DuplicateError):
        pl.scan_parquet(path, _file_row_position="v").collect()
    # A user schema adds the row index after the check against the schema.
    with pytest.raises(pl.exceptions.DuplicateError):
        pl.scan_parquet(
            path, schema={"v": pl.Int64}, row_index_name="p", _file_row_position="p"
        ).collect()


@pytest.mark.write_disk
def test_scan_file_ids(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    paths = []
    for i in range(3):
        paths.append(tmp_path / f"d{i}.parquet")
        pl.DataFrame({"v": [10 * i, 10 * i + 1, 10 * i + 2]}).write_parquet(paths[-1])
    deletes = tmp_path / "p.parquet"
    pl.DataFrame({"file_path": [""], "pos": [1]}).write_parquet(deletes)
    # Statistics that skip the first file on `v >= 10`.
    idx = pl.get_index_type()
    stats = pl.DataFrame(
        {"len": [3] * 3, "v_nc": [0] * 3, "v_min": [0, 10, 20], "v_max": [2, 12, 22]},
        schema={"len": idx, "v_nc": idx, "v_min": pl.Int64, "v_max": pl.Int64},
    )
    q = pl.scan_parquet(
        paths,
        _expand_paths=False,
        _table_statistics=stats,
        _deletion_files=("iceberg", ({2: [str(deletes)]}, {})),
        _file_row_position="p",
        _file_ids=("f", [7, 8, 9]),
        _row_lineage={
            "row_id": "rid",
            "last_updated_sequence_number": None,
            "sources": [(100, None), (200, None), (300, None)],
        },
    )

    expect = pl.DataFrame(
        {
            "v": [10, 11, 12, 20, 22],
            "p": [0, 1, 2, 0, 2],
            "f": [8, 8, 8, 9, 9],
            "rid": [200, 201, 202, 300, 302],
        },
        schema={"v": pl.Int64, "p": idx, "f": pl.UInt32, "rid": pl.Int64},
    )
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    engines: list[EngineType] = ["streaming", "in-memory"]
    for engine in engines:
        out = q.filter(pl.col("v") >= 10).collect(engine=engine)
        assert "allows skipping 1 / 3 files" in capfd.readouterr().err
        # The surviving files keep their own ids and lineage.
        assert_frame_equal(out, expect)
    ids = pl.DataFrame({"f": [7, 7, 7, 8, 8, 8, 9, 9]}, schema={"f": pl.UInt32})
    assert_frame_equal(q.select("f").collect(), ids)
    assert_frame_equal(q.filter(pl.col("f") == 9).collect(), expect.tail(2))
    with pytest.raises(pl.exceptions.ShapeError):
        pl.scan_parquet(paths, _expand_paths=False, _file_ids=("f", [0, 1])).collect()
    # Ids follow the given paths, which expansion could change.
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.scan_parquet(paths, _file_ids=("f", [0, 1, 2])).collect()


@pytest.mark.write_disk
def test_scan_file_row_position_ignores_statistics_of_file_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "d.parquet"
    pl.DataFrame({"v": [1, 2], "pos": [7, 7]}).write_parquet(path)
    # Statistics of the file's own `pos` column, which the scan does not read.
    stats = pl.DataFrame(
        {"len": [2], "pos_min": [7], "pos_max": [7], "pos_nc": [0]},
        schema={
            "len": pl.get_index_type(),
            "pos_min": pl.get_index_type(),
            "pos_max": pl.get_index_type(),
            "pos_nc": pl.get_index_type(),
        },
    )
    q = pl.scan_parquet(
        path,
        schema={"v": pl.Int64},
        extra_columns="ignore",
        _table_statistics=stats,
        _file_row_position="pos",
    )

    out = q.filter(pl.col("pos") == 0).collect()
    expect = pl.DataFrame(
        {"v": [1], "pos": [0]}, schema={"v": pl.Int64, "pos": pl.get_index_type()}
    )
    assert_frame_equal(out, expect)


@pytest.mark.write_disk
def test_scan_file_row_position_equality_deletes(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}.parquet",
            row_group_size=2,
            id=(1, pa.array(ids, pa.int64())),
        )
        for i, ids in enumerate([[1, 2, 3, 4], [5, 6, 7]])
    ]
    schema = _iceberg_schema(id=(1, pa.int64()))
    delete = _iceberg_parquet(
        tmp_path / "e.parquet", id=(1, pa.array([2, 7], pa.int64()))
    )
    q = _scan_with_equality_deletes(
        sources,
        schema,
        [(schema, None, [(delete, 2)])],
        {0: (1, [0]), 1: (1, [0])},
        file_row_position="pos",
    )

    expect = pl.DataFrame(
        {"id": [1, 3, 4, 5, 6], "pos": [0, 2, 3, 0, 1]},
        schema={"id": pl.Int64, "pos": pl.get_index_type()},
    )
    out, log = _collect_verbose(q, plmonkeypatch, capfd)
    assert_frame_equal(out, expect)
    assert _probe_lines(log) == {0: "single pass", 1: "single pass"}
    assert_frame_equal(_two_passes(q).collect(), expect)
    # The post stage attaches the position before the probe.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "1")
    assert_frame_equal(q.collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize("empty_capabilities", [False, True])
@pytest.mark.parametrize("position_delete", [False, True])
def test_row_lineage_uses_physical_positions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    empty_capabilities: bool,
    position_delete: bool,
) -> None:
    import pyarrow as pa

    monkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", str(int(empty_capabilities))
    )
    id_field, version_field = 2147483540, 2147483539
    first = _iceberg_parquet(
        tmp_path / "first",
        key=(1, [0, 1, 2, 3, 4]),
        row_group_size=2,
        old_id=(id_field, pa.array([None, 42, None, None, None], pa.int64())),
        old_version=(version_field, pa.array([None, 1, None, 2, None], pa.int64())),
    )
    second = _iceberg_parquet(tmp_path / "second", key=(1, [5, 6]))
    schema = _iceberg_schema(
        key=(1, pa.int64()), rid=(id_field, pa.int64()), seq=(version_field, pa.int64())
    )
    mask = _iceberg_parquet(
        tmp_path / "position_deletes",
        file_path=(2147483546, [first]),
        pos=(2147483545, [0]),
    )
    eq = _iceberg_parquet(tmp_path / "delete", key=(1, [2]))
    lf = pl.scan_parquet(
        [first, second],
        _expand_paths=False,
        schema={"key": pl.Int64, "rid": pl.Int64, "seq": pl.Int64},
        missing_columns="insert",
        extra_columns="ignore",
        _column_mapping=("iceberg-column-mapping", schema, None),  # type: ignore[arg-type]
        _deletion_files=(  # type: ignore[arg-type]
            "iceberg",
            (
                {0: (first, [(mask, False)])} if position_delete else {},
                {},
                (
                    [(_iceberg_schema(key=(1, pa.int64())), None, [(eq, 4)])],
                    {0: (3, [0])},
                ),
            ),
        ),
        _row_lineage={
            "row_id": "rid",
            "last_updated_sequence_number": "seq",
            "sources": [(100, 3), (200, 5)],
        },
    )
    expect = pl.DataFrame(
        {
            "key": [1, 3, 4, 5, 6],
            "rid": [42, 103, 104, 200, 201],
            "seq": [1, 2, 3, 5, 5],
        }
    )
    if not position_delete:
        expect = pl.concat(
            [pl.DataFrame({"key": [0], "rid": [100], "seq": [3]}), expect]
        )
    assert_frame_equal(lf.collect(), expect)
    assert_frame_equal(lf.with_row_index().collect(), expect.with_row_index())
    assert_frame_equal(lf.slice(-3, 2).collect(), expect.slice(-3, 2))
    for col, value in [("key", 3), ("rid", 104), ("seq", 3)]:
        pred = pl.col(col) >= value
        assert_frame_equal(
            lf.filter(pred).select("rid").collect(), expect.filter(pred).select("rid")
        )
    assert lf.select(pl.col("rid").max()).collect().item() == 201

    def scan_first(
        sources: list[tuple[int | None, int | None]], **kwargs: Any
    ) -> pl.LazyFrame:
        return pl.scan_parquet(
            first,
            _expand_paths=False,
            schema={"rid": pl.Int64},
            missing_columns="insert",
            extra_columns="ignore",
            _column_mapping=("iceberg-column-mapping", schema, None),  # type: ignore[arg-type]
            _row_lineage={
                "row_id": "rid",
                "last_updated_sequence_number": None,
                "sources": sources,
            },
            **kwargs,
        )

    with pytest.raises(pl.exceptions.ShapeError, match="metadata for 2 files"):
        scan_first([(100, None), (200, None)]).collect()
    old = scan_first([(None, None)])
    assert old.collect()["rid"].to_list() == [None] * 5
    # Stored bounds do not cover the filled values.
    stats = pl.DataFrame(
        {"len": [5], "rid_nc": [4], "rid_min": [42], "rid_max": [42]},
        schema={
            "len": pl.UInt32,
            "rid_nc": pl.UInt32,
            "rid_min": pl.Int64,
            "rid_max": pl.Int64,
        },
    )
    one = scan_first([(100, None)], _table_statistics=stats)
    assert one.filter(pl.col("rid") == 104).collect()["rid"].to_list() == [104]
    assert one.select(pl.col("rid").max()).collect().item() == 104
    assert_frame_equal(
        one.with_row_index().tail(2).collect(),
        pl.DataFrame(
            {"index": [3, 4], "rid": [103, 104]},
            schema_overrides={"index": pl.get_index_type()},
        ),
    )
    assert (
        pl.concat([one, old]).collect()["rid"].to_list()
        == [100, 42, 102, 103, 104] + [None] * 5
    )


def _lineage(
    sources: list[tuple[int | None, int | None]],
    row_id: str | None = "rid",
    last_updated_sequence_number: str | None = "seq",
) -> RowLineage:
    return {
        "row_id": row_id,
        "last_updated_sequence_number": last_updated_sequence_number,
        "sources": sources,
    }


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "kwargs",
    [
        {"row_index_name": "rid"},
        {"include_file_paths": "rid"},
        {"_file_row_position": "rid"},
        {"_file_ids": ("rid", [0])},
        {"_hive_partitions": pl.DataFrame({"rid": [77]})},
        {"_row_lineage": _lineage([(100, 3)], last_updated_sequence_number="rid")},
    ],
    ids=["row_index", "file_path", "file_row_position", "file_ids", "hive", "lineage"],
)
def test_row_lineage_name_conflict(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    path = tmp_path / "d.parquet"
    pl.DataFrame({"v": [1, 2]}).write_parquet(path)
    kwargs = {"_row_lineage": _lineage([(100, 3)]), **kwargs}

    with pytest.raises(pl.exceptions.DuplicateError):
        pl.scan_parquet(path, _expand_paths=False, **kwargs).collect()


@pytest.mark.write_disk
def test_row_lineage_hive_column_conflict(tmp_path: Path) -> None:
    sources = []
    for i in range(2):
        path = tmp_path / f"rid={5 + i}" / "d.parquet"
        path.parent.mkdir()
        pl.DataFrame({"v": [i]}).write_parquet(path)
        sources.append(path)

    for schema in [None, {"v": pl.Int64}]:
        q = pl.scan_parquet(
            sources,
            schema=schema,
            hive_partitioning=True,
            _expand_paths=False,
            _row_lineage=_lineage(
                [(100, 1), (200, 1)], last_updated_sequence_number=None
            ),
        )
        with pytest.raises(pl.exceptions.DuplicateError):
            q.collect()


@pytest.mark.write_disk
@pytest.mark.parametrize("dtype", [pl.Int32, pl.String])
def test_row_lineage_stored_field_dtype(tmp_path: Path, dtype: pl.DataType) -> None:
    path = tmp_path / "d.parquet"
    pl.DataFrame({"v": [1], "rid": pl.Series([1]).cast(dtype)}).write_parquet(path)

    q = pl.scan_parquet(path, _expand_paths=False, _row_lineage=_lineage([(100, 3)]))
    with pytest.raises(pl.exceptions.SchemaError, match="must be i64"):
        q.collect()


@pytest.mark.write_disk
def test_row_lineage_checks(tmp_path: Path) -> None:
    path = tmp_path / "d.parquet"
    pl.DataFrame({"v": [1, 2, 3, 4, 5]}).write_parquet(path)

    # Values per source need the given paths.
    with pytest.raises(pl.exceptions.InvalidOperationError, match="path expansion"):
        pl.scan_parquet(path, _row_lineage=_lineage([(100, 3)])).collect()
    with pytest.raises(pl.exceptions.InvalidOperationError, match="output column"):
        pl.scan_parquet(
            path, _expand_paths=False, _row_lineage=_lineage([(100, 3)], None, None)
        ).collect()

    # The last row ID of the whole file must fit Int64.
    q = pl.scan_parquet(
        path, _expand_paths=False, _row_lineage=_lineage([(2**63 - 3, 3)])
    )
    with pytest.raises(pl.exceptions.ComputeError, match="exceeds Int64"):
        q.collect()
    with pytest.raises(pl.exceptions.ComputeError, match="exceeds Int64"):
        q.select("rid").head(1).collect()
    assert q.select("v", "seq").collect().rows() == [(i, 3) for i in range(1, 6)]


@pytest.mark.filterwarnings("ignore:'json' serialization format")
def test_row_lineage_unset_names_in_deserialized_plan() -> None:
    import json

    f = io.BytesIO()
    pl.DataFrame({"v": [1]}).write_parquet(f)
    q = pl.scan_parquet(
        f.getvalue(), _expand_paths=False, _row_lineage=_lineage([(100, 3)], None)
    )
    plan = json.loads(q.serialize(format="json"))

    def unset_names(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("row_lineage"), dict):
                node["row_lineage"]["row_id"] = None
                node["row_lineage"]["last_updated_sequence_number"] = None
            for value in node.values():
                unset_names(value)
        elif isinstance(node, list):
            for value in node:
                unset_names(value)

    unset_names(plan)
    q = pl.LazyFrame.deserialize(io.StringIO(json.dumps(plan)), format="json")
    with pytest.raises(pl.exceptions.InvalidOperationError, match="output column"):
        q.collect()


@pytest.mark.write_disk
@pytest.mark.parametrize("empty_capabilities", [False, True])
@pytest.mark.parametrize("missing_columns", ["insert", "raise"])
def test_row_lineage_column_missing_from_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    empty_capabilities: bool,
    missing_columns: Literal["insert", "raise"],
) -> None:
    import pyarrow as pa

    monkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", str(int(empty_capabilities))
    )
    path = _iceberg_parquet(tmp_path / "d", key=(1, [5, 6, 7]))
    q = pl.scan_parquet(
        path,
        _expand_paths=False,
        schema={"key": pl.Int64},
        missing_columns=missing_columns,
        _column_mapping=(  # type: ignore[arg-type]
            "iceberg-column-mapping",
            _iceberg_schema(key=(1, pa.int64())),
            None,
        ),
        _row_lineage=_lineage([(100, 3)]),
    )

    expect = pl.DataFrame({"key": [5, 6, 7], "rid": [100, 101, 102], "seq": [3] * 3})
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(q.select("rid").collect(), expect.select("rid"))
    pred = pl.col("rid") >= 101
    assert_frame_equal(q.filter(pred).collect(), expect.filter(pred))
    pred = pl.col("key") == 6
    assert_frame_equal(q.filter(pred).collect(), expect.filter(pred))


@pytest.mark.write_disk
@pytest.mark.parametrize("empty_capabilities", [False, True])
def test_row_lineage_missing_columns_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_capabilities: bool
) -> None:
    monkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", str(int(empty_capabilities))
    )
    stored = tmp_path / "stored.parquet"
    pl.DataFrame({"v": [1, 2], "rid": [None, 7]}).write_parquet(stored)
    plain = tmp_path / "plain.parquet"
    pl.DataFrame({"v": [3, 4]}).write_parquet(plain)

    Sources = list[tuple[int | None, int | None]]
    cases: list[tuple[Sources, list[int | None], list[int | None]]] = [
        # A file without a first row ID ignores what it stores.
        ([(None, None), (None, None)], [None] * 4, [None] * 4),
        ([(100, 1), (200, 2)], [100, 7, 200, 201], [1, 1, 2, 2]),
        ([(100, 1), (None, None)], [100, 7, None, None], [1, 1, None, None]),
    ]
    for sources, expect_rid, expect_seq in cases:
        # The default `missing_columns="raise"`: computed columns are never missing.
        q = pl.scan_parquet(
            [stored, plain], _expand_paths=False, _row_lineage=_lineage(sources)
        )
        expect = pl.DataFrame(
            {"v": [1, 2, 3, 4], "rid": expect_rid, "seq": expect_seq},
            schema={"v": pl.Int64, "rid": pl.Int64, "seq": pl.Int64},
        )
        assert_frame_equal(q.collect(), expect)
        # No deletes, row index or filter: post still fills the stored nulls.
        assert_frame_equal(
            q.select("seq", "v", "rid").collect(), expect.select("seq", "v", "rid")
        )
        for pred in [pl.col("v") >= 2, pl.col("v") == 3, pl.col("rid").is_null()]:
            assert_frame_equal(q.filter(pred).collect(), expect.filter(pred))
            assert_frame_equal(
                q.filter(pred).select("v").collect(), expect.filter(pred).select("v")
            )

    # Other fields stay strict.
    q = pl.scan_parquet(
        [stored, plain],
        _expand_paths=False,
        schema={"v": pl.Int64, "rid": pl.Int64, "w": pl.Int64},
        _row_lineage=_lineage([(100, 1), (200, 2)]),
    )
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="column w"):
        q.collect()
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="column w"):
        q.filter(pl.col("v") == 3).collect()


@pytest.mark.write_disk
def test_row_lineage_equality_key_is_stored_field(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import pyarrow as pa

    # The equality key has the field ID of the stored row ID. The first file has no
    # first row ID: its `rid` is null, and the probe still reads the key.
    sources = [
        _iceberg_parquet(
            tmp_path / f"d{i}",
            row_group_size=2,
            key=(1, pa.array(keys, pa.int64())),
            v=(2, pa.array([10 * k for k in keys], pa.int64())),
        )
        for i, keys in enumerate([[0, 1, 2, 3, 4], [5, 2, 6]])
    ]
    schema = _iceberg_schema(rid=(1, pa.int64()), v=(2, pa.int64()))
    delete = _iceberg_parquet(tmp_path / "e", rid=(1, pa.array([2], pa.int64())))
    q = _scan_with_equality_deletes(
        sources,
        schema,
        [(_iceberg_schema(rid=(1, pa.int64())), None, [(delete, 4)])],
        {0: (3, [0]), 1: (3, [0])},
        row_lineage=_lineage(
            [(None, None), (200, None)], last_updated_sequence_number=None
        ),
    )

    expect = pl.DataFrame(
        {"rid": [None] * 4 + [5, 6], "v": [0, 10, 30, 40, 50, 60]},
        schema={"rid": pl.Int64, "v": pl.Int64},
    )
    out, log = _collect_verbose(q, plmonkeypatch, capfd)
    assert_frame_equal(out, expect)
    assert _probe_lines(log) == {0: "single pass", 1: "single pass"}
    for empty_capabilities in ["0", "1"]:
        plmonkeypatch.setenv(
            "POLARS_FORCE_EMPTY_READER_CAPABILITIES", empty_capabilities
        )
        assert_frame_equal(q.collect(), expect)
        assert_frame_equal(q.select("rid").collect(), expect.select("rid"))
        assert_frame_equal(q.select("v").collect(), expect.select("v"))
        assert_frame_equal(q.head(99).collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize("empty_capabilities", [False, True])
@pytest.mark.parametrize("equality_delete", [False, True])
def test_row_lineage_unread_field_of_other_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    empty_capabilities: bool,
    equality_delete: bool,
) -> None:
    import pyarrow as pa

    monkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", str(int(empty_capabilities))
    )
    id_field = 2147483540
    sources = [
        _iceberg_parquet(
            tmp_path / "int",
            key=(1, [1, 2]),
            old_rid=(id_field, pa.array([None, 900], pa.int64())),
        ),
        _iceberg_parquet(
            tmp_path / "text", key=(1, [3, 4]), old_rid=(id_field, ["a", "b"])
        ),
    ]
    delete = _iceberg_parquet(tmp_path / "delete", key=(1, [4]))

    def scan(lineage: list[tuple[int | None, int | None]]) -> pl.LazyFrame:
        return _scan_with_equality_deletes(
            sources,
            _iceberg_schema(key=(1, pa.int64()), rid=(id_field, pa.int64())),
            [(_iceberg_schema(key=(1, pa.int64())), None, [(delete, 4)])],
            {1: (3, [0])} if equality_delete else {},
            row_lineage=_lineage(lineage, last_updated_sequence_number=None),
        )

    # The second file has no first row ID and does not read its String field.
    q = scan([(200, None), (None, None)])
    expect = pl.DataFrame({"key": [1, 2, 3, 4], "rid": [200, 900, None, None]})
    if equality_delete:
        expect = expect.head(3)
    assert_frame_equal(q.collect(), expect)
    assert_frame_equal(q.select("key").collect(), expect.select("key"))
    assert_frame_equal(q.select("rid").collect(), expect.select("rid"))
    assert_frame_equal(q.head(99).collect(), expect)
    pred = pl.col("rid").is_null()
    assert_frame_equal(q.filter(pred).collect(), expect.filter(pred))

    # With a first row ID it reads the field.
    with pytest.raises(pl.exceptions.SchemaError, match="mismatch"):
        scan([(200, None), (300, None)]).collect()


@pytest.mark.write_disk
@pytest.mark.parametrize("empty_capabilities", [False, True])
def test_row_lineage_mapping_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_capabilities: bool
) -> None:
    import pyarrow as pa

    monkeypatch.setenv(
        "POLARS_FORCE_EMPTY_READER_CAPABILITIES", str(int(empty_capabilities))
    )
    id_field = 2147483540
    path = _iceberg_parquet(
        tmp_path / "d",
        key=(1, [5, 6]),
        old_rid=(id_field, pa.array([None, 900], pa.int64())),
    )

    def scan(
        extra_columns: Literal["ignore", "raise"] = "raise", **fields: tuple[int, Any]
    ) -> pl.LazyFrame:
        return pl.scan_parquet(
            path,
            _expand_paths=False,
            schema={"key": pl.Int64},
            missing_columns="insert",
            extra_columns=extra_columns,
            _column_mapping=(  # type: ignore[arg-type]
                "iceberg-column-mapping",
                _iceberg_schema(key=(1, pa.int64()), **fields),
                None,
            ),
            _row_lineage=_lineage([(200, 3)], last_updated_sequence_number=None),
        )

    # Without a binding, the stored field is an extra file column.
    with pytest.raises(pl.exceptions.SchemaError, match="extra column"):
        scan().collect()
    assert scan("ignore").collect()["rid"].to_list() == [200, 201]

    # A binding under another name reads the stored values.
    q = scan(rid=(id_field, pa.int64()))
    assert q.collect_schema() == {"key": pl.Int64, "rid": pl.Int64}
    assert q.collect()["rid"].to_list() == [200, 900]
    assert q.select("rid").collect()["rid"].to_list() == [200, 900]

    q = scan(rid=(id_field, pa.int32()))
    with pytest.raises(pl.exceptions.SchemaError, match="must be i64"):
        q.collect_schema()
    with pytest.raises(pl.exceptions.SchemaError, match="must be i64"):
        q.collect()


@pytest.mark.write_disk
@pytest.mark.filterwarnings("ignore:'json' serialization format")
@pytest.mark.parametrize("int32_first", [False, True])
def test_row_lineage_mapping_binds_name_twice(
    tmp_path: Path, int32_first: bool
) -> None:
    import json

    import pyarrow as pa

    id_field = 2147483540
    path = _iceberg_parquet(
        tmp_path / "d",
        key=(1, [5, 6]),
        rid=(id_field, pa.array([None, 900], pa.int64())),
    )
    q = pl.scan_parquet(
        path,
        _expand_paths=False,
        schema={"key": pl.Int64},
        missing_columns="insert",
        extra_columns="ignore",
        _column_mapping=(  # type: ignore[arg-type]
            "iceberg-column-mapping",
            _iceberg_schema(key=(1, pa.int64()), rid=(id_field, pa.int64())),
            None,
        ),
        _row_lineage=_lineage([(200, 3)], last_updated_sequence_number=None),
    )
    plan = json.loads(q.serialize(format="json"))

    # The Python constructor refuses a second field of the same name.
    def bind_twice(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("column_mapping"), dict):
                fields = node["column_mapping"]["Iceberg"]["schema"]
                second = {
                    "name": "rid",
                    "physical_id": 3,
                    "type_": {"Primitive": {"dtype": "Int32"}},
                    "mapped_names": [],
                }
                if int32_first:
                    fields = {"3": second, **fields}
                else:
                    fields["3"] = second
                node["column_mapping"]["Iceberg"]["schema"] = fields
            for value in node.values():
                bind_twice(value)
        elif isinstance(node, list):
            for value in node:
                bind_twice(value)

    bind_twice(plan)
    q = pl.LazyFrame.deserialize(io.StringIO(json.dumps(plan)), format="json")
    with pytest.raises(pl.exceptions.DuplicateError, match="more than one field"):
        q.collect_schema()
    with pytest.raises(pl.exceptions.DuplicateError, match="more than one field"):
        q.collect()
