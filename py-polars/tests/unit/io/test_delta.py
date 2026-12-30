from __future__ import annotations

import json
import os
import pickle
import re
import sys
import warnings
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa
import pytest
from deltalake import DeltaTable, WriterProperties, write_deltalake
from deltalake.exceptions import DeltaError, DeltaProtocolError, TableNotFoundError
from deltalake.table import TableMerger
from hypothesis import given, settings
from hypothesis import strategies as st

import polars as pl
from polars._plr import PyLazyFrame
from polars._utils.wrap import wrap_ldf
from polars.exceptions import ArgumentRemovedError, ComputeError, PanicException
from polars.io.cloud._utils import NoPickleOption
from polars.io.cloud.credential_provider._builder import (
    _init_credential_provider_builder,
)
from polars.io.delta._dataset import (
    DeltaDataset,
    _check_add_actions_order,
    _source_sizes,
    _table_root,
)
from polars.io.delta._utils import (
    _extract_table_statistics_from_delta_add_actions,
    _struct_by_name,
    _widen_truncated_timestamp_max,
)
from polars.meta import get_index_type
from polars.testing import assert_frame_equal, assert_frame_not_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import PolarsDataType, TimeUnit
    from tests.conftest import PlMonkeyPatch


@pytest.fixture
def delta_table_path(io_files_path: Path) -> Path:
    return io_files_path / "delta-table"


def _resize_delta_add_actions(root: Path) -> None:
    """Update logged file sizes after tests rewrite Parquet data files.

    Delta files are normally immutable; these fixtures must keep sizes in sync.
    """
    import json

    for entry in sorted((root / "_delta_log").glob("*.json")):
        lines = []
        for line in entry.read_text().splitlines():
            action = json.loads(line)
            if "add" in action:
                action["add"]["size"] = (root / action["add"]["path"]).stat().st_size
                line = json.dumps(action)
            lines.append(line)
        entry.write_text("\n".join(lines) + "\n")


def new_pl_delta_dataset(source: str | DeltaTable) -> DeltaDataset:
    return DeltaDataset(
        table_=NoPickleOption(source if isinstance(source, DeltaTable) else None),
        table_uri_=source if not isinstance(source, DeltaTable) else None,
        version=None,
        storage_options=None,
        credential_provider_builder=None,
        delta_table_options=None,
        use_pyarrow=False,
        pyarrow_options=None,
    )


def test_scan_delta(delta_table_path: Path) -> None:
    ldf = pl.scan_delta(delta_table_path, version=0)

    expected = pl.DataFrame({"name": ["Joey", "Ivan"], "age": [14, 32]})
    assert_frame_equal(expected, ldf.collect(), check_dtypes=False)


def test_scan_delta_version(delta_table_path: Path) -> None:
    df1 = pl.scan_delta(delta_table_path, version=0).collect()
    df2 = pl.scan_delta(delta_table_path, version=1).collect()

    assert_frame_not_equal(df1, df2)


@pytest.mark.write_disk
def test_scan_delta_timestamp_version(tmp_path: Path) -> None:
    df_sample = pl.DataFrame({"name": ["Joey"], "age": [14]})
    df_sample.write_delta(tmp_path, mode="append")

    df_sample2 = pl.DataFrame({"name": ["Ivan"], "age": [34]})
    df_sample2.write_delta(tmp_path, mode="append")

    log_dir = tmp_path / "_delta_log"
    log_mtime_pair = [
        ("00000000000000000000.json", datetime(2010, 1, 1).timestamp()),
        ("00000000000000000001.json", datetime(2024, 1, 1).timestamp()),
    ]
    for file_name, dt_epoch in log_mtime_pair:
        file_path = log_dir / file_name
        os.utime(str(file_path), (dt_epoch, dt_epoch))

    df1 = pl.scan_delta(
        str(tmp_path), version=datetime(2010, 1, 1, tzinfo=UTC)
    ).collect()
    df2 = pl.scan_delta(
        str(tmp_path), version=datetime(2024, 1, 1, tzinfo=UTC)
    ).collect()

    assert_frame_equal(df1, df_sample)
    assert_frame_equal(df2, pl.concat([df_sample, df_sample2]), check_row_order=False)


def test_scan_delta_columns(delta_table_path: Path) -> None:
    ldf = pl.scan_delta(delta_table_path, version=0).select("name")

    expected = pl.DataFrame({"name": ["Joey", "Ivan"]})
    assert_frame_equal(expected, ldf.collect(), check_dtypes=False)


def test_scan_delta_polars_storage_options_keys(
    delta_table_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    lf = pl.scan_delta(
        delta_table_path,
        version=0,
        storage_options={
            "file_cache_ttl": 7,
            "max_retries": 3,
            "retry_timeout_ms": 9873,
            "retry_init_backoff_ms": 9874,
            "retry_max_backoff_ms": 9875,
            "retry_base_multiplier": 3.14159,
        },
        credential_provider=None,
    ).select("name")

    lf.collect()

    capture = capfd.readouterr().err

    assert "file_cache_ttl: 7" in capture

    assert (
        """\
max_retries: Some(3), \
retry_timeout: Some(9.873s), \
retry_init_backoff: Some(9.874s), \
retry_max_backoff: Some(9.875s), \
retry_base_multiplier: Some(TotalOrdWrap(3.14159)) }"""
        in capture
    )


def test_scan_delta_relative(delta_table_path: Path) -> None:
    rel_delta_table_path = str(delta_table_path / ".." / "delta-table")

    ldf = pl.scan_delta(rel_delta_table_path, version=0)

    expected = pl.DataFrame({"name": ["Joey", "Ivan"], "age": [14, 32]})
    assert_frame_equal(expected, ldf.collect(), check_dtypes=False)

    ldf = pl.scan_delta(rel_delta_table_path, version=1)
    assert_frame_not_equal(expected, ldf.collect())


def test_read_delta(delta_table_path: Path) -> None:
    df = pl.read_delta(delta_table_path, version=0)

    expected = pl.DataFrame({"name": ["Joey", "Ivan"], "age": [14, 32]})
    assert_frame_equal(expected, df, check_dtypes=False)


def test_read_delta_version(delta_table_path: Path) -> None:
    df1 = pl.read_delta(delta_table_path, version=0)
    df2 = pl.read_delta(delta_table_path, version=1)

    assert_frame_not_equal(df1, df2)


@pytest.mark.write_disk
def test_read_delta_timestamp_version(tmp_path: Path) -> None:
    df_sample = pl.DataFrame({"name": ["Joey"], "age": [14]})
    df_sample.write_delta(tmp_path, mode="append")

    df_sample2 = pl.DataFrame({"name": ["Ivan"], "age": [34]})
    df_sample2.write_delta(tmp_path, mode="append")

    log_dir = tmp_path / "_delta_log"
    log_mtime_pair = [
        ("00000000000000000000.json", datetime(2010, 1, 1).timestamp()),
        ("00000000000000000001.json", datetime(2024, 1, 1).timestamp()),
    ]
    for file_name, dt_epoch in log_mtime_pair:
        file_path = log_dir / file_name
        os.utime(str(file_path), (dt_epoch, dt_epoch))

    df1 = pl.read_delta(str(tmp_path), version=datetime(2010, 1, 1, tzinfo=UTC))
    df2 = pl.read_delta(str(tmp_path), version=datetime(2024, 1, 1, tzinfo=UTC))

    assert_frame_equal(df1, df_sample)
    assert_frame_equal(df2, pl.concat([df_sample, df_sample2]), check_row_order=False)


def test_read_delta_columns(delta_table_path: Path) -> None:
    df = pl.read_delta(delta_table_path, version=0, columns=["name"])

    expected = pl.DataFrame({"name": ["Joey", "Ivan"]})
    assert_frame_equal(expected, df, check_dtypes=False)


def test_read_delta_relative(delta_table_path: Path) -> None:
    rel_delta_table_path = str(delta_table_path / ".." / "delta-table")

    df = pl.read_delta(rel_delta_table_path, version=0)

    expected = pl.DataFrame({"name": ["Joey", "Ivan"], "age": [14, 32]})
    assert_frame_equal(expected, df, check_dtypes=False)


@pytest.mark.write_disk
def test_write_delta(df: pl.DataFrame, tmp_path: Path) -> None:
    v0 = df.select(pl.col(pl.String))
    v1 = df.select(pl.col(pl.Int64))
    df_supported = df.drop(["cat", "enum", "time"])

    # Case: Success (version 0)
    v0.write_delta(tmp_path)

    # Case: Error if table exists
    with pytest.raises(DeltaError, match="A table already exists"):
        v0.write_delta(tmp_path)

    # Case: Overwrite with new version (version 1)
    v1.write_delta(
        tmp_path, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
    )

    # Case: Error if schema contains unsupported columns
    with pytest.raises(TypeError):
        df.write_delta(
            tmp_path, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
        )

    partitioned_tbl_uri = (tmp_path / ".." / "partitioned_table").resolve()

    # Case: Write new partitioned table (version 0)
    df_supported.write_delta(
        partitioned_tbl_uri, delta_write_options={"partition_by": "strings"}
    )

    # Case: Read back
    tbl = DeltaTable(tmp_path)
    partitioned_tbl = DeltaTable(partitioned_tbl_uri)

    pl_df_0 = pl.read_delta(tbl.table_uri, version=0)
    pl_df_1 = pl.read_delta(tbl.table_uri, version=1)
    pl_df_partitioned = pl.read_delta(partitioned_tbl_uri)

    assert v0.shape == pl_df_0.shape
    assert v0.columns == pl_df_0.columns
    assert v1.shape == pl_df_1.shape
    assert v1.columns == pl_df_1.columns

    assert df_supported.shape == pl_df_partitioned.shape
    assert sorted(df_supported.columns) == sorted(pl_df_partitioned.columns)

    assert tbl.version() == 1
    assert partitioned_tbl.version() == 0

    uri = partitioned_tbl.table_uri.removeprefix("file://")
    if os.name == "nt" and uri.startswith("/"):
        uri = uri[1:]

    assert Path(uri) == partitioned_tbl_uri
    assert partitioned_tbl.metadata().partition_columns == ["strings"]

    assert_frame_equal(v0, pl_df_0, check_row_order=False)
    assert_frame_equal(v1, pl_df_1, check_row_order=False)

    cols = [c for c in df_supported.columns if not c.startswith("list_")]
    assert_frame_equal(
        df_supported.select(cols),
        pl_df_partitioned.select(cols),
        check_row_order=False,
    )

    # Case: Append to existing tables
    v1.write_delta(tmp_path, mode="append")
    tbl = DeltaTable(tmp_path)
    pl_df_1 = pl.read_delta(tbl.table_uri, version=2)

    assert tbl.version() == 2
    assert pl_df_1.shape == (6, 2)  # Rows are doubled
    assert v1.columns == pl_df_1.columns

    df_supported.write_delta(partitioned_tbl_uri, mode="append")
    partitioned_tbl = DeltaTable(partitioned_tbl_uri)
    pl_df_partitioned = pl.read_delta(partitioned_tbl.table_uri, version=1)

    assert partitioned_tbl.version() == 1
    assert pl_df_partitioned.shape == (6, 14)  # Rows are doubled
    assert sorted(df_supported.columns) == sorted(pl_df_partitioned.columns)

    df_supported.write_delta(partitioned_tbl_uri, mode="overwrite")


@pytest.mark.write_disk
def test_sink_delta(df: pl.DataFrame, tmp_path: Path) -> None:
    v0 = df.lazy().select(pl.col(pl.String))
    v1 = df.lazy().select(pl.col(pl.Int64))
    df_supported = df.drop(["cat", "enum", "time"])

    # Case: Success (version 0)
    v0.sink_delta(tmp_path)

    # Case: Error if table exists
    with pytest.raises(DeltaError, match="A table already exists"):
        v0.sink_delta(tmp_path)

    # Case: Overwrite with new version (version 1)
    v1.sink_delta(
        tmp_path, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
    )

    # Case: Error if schema contains unsupported columns
    with pytest.raises(TypeError):
        df.lazy().sink_delta(
            tmp_path, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
        )

    partitioned_tbl_uri = (tmp_path / ".." / "partitioned_table_sink").resolve()

    # Case: Write new partitioned table (version 0)
    df_supported.lazy().sink_delta(
        partitioned_tbl_uri, delta_write_options={"partition_by": "strings"}
    )

    # Case: Read back
    tbl = DeltaTable(tmp_path)
    partitioned_tbl = DeltaTable(partitioned_tbl_uri)

    pl_df_0 = pl.read_delta(tbl.table_uri, version=0)
    pl_df_1 = pl.read_delta(tbl.table_uri, version=1)
    pl_df_partitioned = pl.read_delta(partitioned_tbl_uri)

    assert v0.collect().shape == pl_df_0.shape
    assert v0.collect_schema().names() == pl_df_0.columns
    assert v1.collect().shape == pl_df_1.shape
    assert v1.collect_schema().names() == pl_df_1.columns

    assert df_supported.shape == pl_df_partitioned.shape
    assert sorted(df_supported.columns) == sorted(pl_df_partitioned.columns)

    assert tbl.version() == 1
    assert partitioned_tbl.version() == 0

    uri = partitioned_tbl.table_uri.removeprefix("file://")
    if os.name == "nt" and uri.startswith("/"):
        uri = uri[1:]

    assert Path(uri) == partitioned_tbl_uri
    assert partitioned_tbl.metadata().partition_columns == ["strings"]

    assert_frame_equal(v0.collect(), pl_df_0, check_row_order=False)
    assert_frame_equal(v1.collect(), pl_df_1, check_row_order=False)

    cols = [c for c in df_supported.columns if not c.startswith("list_")]
    assert_frame_equal(
        df_supported.select(cols),
        pl_df_partitioned.select(cols),
        check_row_order=False,
    )

    # Case: Append to existing tables
    v1.sink_delta(tmp_path, mode="append")
    tbl = DeltaTable(tmp_path)
    pl_df_1 = pl.read_delta(tbl.table_uri, version=2)

    assert tbl.version() == 2
    assert pl_df_1.shape == (6, 2)  # Rows are doubled
    assert v1.collect_schema().names() == pl_df_1.columns

    df_supported.lazy().sink_delta(partitioned_tbl_uri, mode="append")
    partitioned_tbl = DeltaTable(partitioned_tbl_uri)
    pl_df_partitioned = pl.read_delta(partitioned_tbl.table_uri, version=1)

    assert partitioned_tbl.version() == 1
    assert pl_df_partitioned.shape == (6, 14)  # Rows are doubled
    assert sorted(df_supported.columns) == sorted(pl_df_partitioned.columns)

    df_supported.lazy().sink_delta(partitioned_tbl_uri, mode="overwrite")


def test_write_delta_overwrite_schema_removed(df: pl.DataFrame) -> None:
    msg = 'Use the `delta_write_options` parameter instead and pass `{"schema_mode": "overwrite"}`.'
    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        df.write_delta("", mode="overwrite", overwrite_schema=True)  # type: ignore[call-overload]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "series",
    [
        pl.Series("string", ["test"], dtype=pl.String),
        pl.Series("uint", [1], dtype=pl.UInt64),
        pl.Series("int", [1], dtype=pl.Int64),
        pl.Series(
            "uint_list",
            [[[[[1, 2, 3], [1, 2, 3]], [[1, 2, 3], [1, 2, 3]]]]],
            dtype=pl.List(pl.List(pl.List(pl.List(pl.UInt16)))),
        ),
        pl.Series(
            "date_ns", [datetime(2010, 1, 1, 0, 0)], dtype=pl.Datetime(time_unit="ns")
        ).dt.replace_time_zone("Australia/Lord_Howe"),
        pl.Series(
            "date_us",
            [datetime(2010, 1, 1, 0, 0)],
            dtype=pl.Datetime(time_unit="us"),
        ),
        pl.Series(
            "list_date",
            [
                [
                    datetime(2010, 1, 1, 0, 0),
                    datetime(2010, 1, 2, 0, 0),
                ]
            ],
            dtype=pl.List(pl.Datetime(time_unit="ns")),
        ),
        pl.Series(
            "list_date_us",
            [
                [
                    datetime(2010, 1, 1, 0, 0),
                    datetime(2010, 1, 2, 0, 0),
                ]
            ],
            dtype=pl.List(pl.Datetime(time_unit="ms")),
        ),
        pl.Series(
            "nested_list_date",
            [
                [
                    [
                        datetime(2010, 1, 1, 0, 0),
                        datetime(2010, 1, 2, 0, 0),
                    ]
                ]
            ],
            dtype=pl.List(pl.List(pl.Datetime(time_unit="ns"))),
        ),
        pl.Series(
            "struct_with_list",
            [
                {
                    "date_range": [
                        datetime(2010, 1, 1, 0, 0),
                        datetime(2010, 1, 2, 0, 0),
                    ],
                    "date_us": [
                        datetime(2010, 1, 1, 0, 0),
                        datetime(2010, 1, 2, 0, 0),
                    ],
                    "date_range_nested": [
                        [
                            datetime(2010, 1, 1, 0, 0),
                            datetime(2010, 1, 2, 0, 0),
                        ]
                    ],
                    "string": "test",
                    "int": 1,
                }
            ],
            dtype=pl.Struct(
                [
                    pl.Field(
                        "date_range",
                        pl.List(pl.Datetime(time_unit="ms", time_zone="UTC")),
                    ),
                    pl.Field(
                        "date_us", pl.List(pl.Datetime(time_unit="ms", time_zone=None))
                    ),
                    pl.Field(
                        "date_range_nested",
                        pl.List(pl.List(pl.Datetime(time_unit="ms", time_zone=None))),
                    ),
                    pl.Field("string", pl.String),
                    pl.Field("int", pl.UInt32),
                ]
            ),
        ),
        pl.Series(
            "list_with_struct_with_list",
            [
                [
                    {
                        "date_range": [
                            datetime(2010, 1, 1, 0, 0),
                            datetime(2010, 1, 2, 0, 0),
                        ],
                        "date_ns": [
                            datetime(2010, 1, 1, 0, 0),
                            datetime(2010, 1, 2, 0, 0),
                        ],
                        "date_range_nested": [
                            [
                                datetime(2010, 1, 1, 0, 0),
                                datetime(2010, 1, 2, 0, 0),
                            ]
                        ],
                        "string": "test",
                        "int": 1,
                    }
                ]
            ],
            dtype=pl.List(
                pl.Struct(
                    [
                        pl.Field(
                            "date_range",
                            pl.List(pl.Datetime(time_unit="ns", time_zone=None)),
                        ),
                        pl.Field(
                            "date_ns",
                            pl.List(pl.Datetime(time_unit="ns", time_zone=None)),
                        ),
                        pl.Field(
                            "date_range_nested",
                            pl.List(
                                pl.List(pl.Datetime(time_unit="ns", time_zone=None))
                            ),
                        ),
                        pl.Field("string", pl.String),
                        pl.Field("int", pl.UInt32),
                    ]
                )
            ),
        ),
    ],
)
def test_write_delta_w_compatible_schema(series: pl.Series, tmp_path: Path) -> None:
    df = series.to_frame()

    # Create table
    df.write_delta(tmp_path, mode="append")

    # Write to table again, should pass with reconstructed schema
    df.write_delta(tmp_path, mode="append")

    tbl = DeltaTable(tmp_path)
    assert tbl.version() == 1


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "expr",
    [
        pl.datetime(2010, 1, 1, time_unit="us", time_zone="UTC"),
        pl.datetime(2010, 1, 1, time_unit="ns", time_zone="America/New_York"),
        pl.datetime(2010, 1, 1, time_unit="ms", time_zone="Europe/Amsterdam"),
    ],
)
def test_write_delta_with_tz_in_df(expr: pl.Expr, tmp_path: Path) -> None:
    df = pl.select(expr)

    expected_dtype = pl.Datetime("us", "UTC")
    expected = pl.select(expr.cast(expected_dtype))

    df.write_delta(tmp_path, mode="append")
    # write second time because delta-rs also casts timestamp with tz to timestamp no tz
    df.write_delta(tmp_path, mode="append")

    # Check schema of DeltaTable object
    tbl = DeltaTable(tmp_path)
    assert pa.schema(tbl.schema().to_arrow()) == expected.to_arrow().schema

    # Check result
    result = pl.read_delta(tmp_path, version=0)
    assert_frame_equal(result, expected)


def test_write_delta_with_merge_and_no_table(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    with pytest.raises(TableNotFoundError):
        df.write_delta(
            tmp_path, mode="merge", delta_merge_options={"predicate": "a = a"}
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("mode", ["merge", "overwrite"])
def test_sink_delta_does_not_commit_after_panic_31818(
    tmp_path: Path, mode: Literal["merge", "overwrite"]
) -> None:
    def f(s: pl.Series) -> pl.Series:
        if s[-1] == 9_999:
            # Raising this from Python panics in Rust.
            msg = "engine panic"
            raise PanicException(msg)
        return s

    lf = pl.LazyFrame({"a": range(10_000)}).select(
        pl.col("a").map_batches(f, return_dtype=pl.Int64, is_elementwise=True)
    )
    df = pl.DataFrame({"a": [-1, -2]})
    df.write_delta(tmp_path)

    def write() -> None:
        if mode == "merge":
            lf.sink_delta(
                tmp_path,
                mode="merge",
                delta_merge_options={
                    "predicate": "s.a = t.a",
                    "source_alias": "s",
                    "target_alias": "t",
                },
            ).when_not_matched_insert_all().execute()
        else:
            # With `delta_write_options`, deltalake writes instead of the native sink.
            lf.sink_delta(
                tmp_path,
                mode="overwrite",
                delta_write_options={"commit_properties": None},
            )

    with pytest.raises(Exception, match="engine panic"):
        write()

    assert DeltaTable(tmp_path).version() == 0
    assert_frame_equal(pl.read_delta(tmp_path), df)


@pytest.mark.write_disk
def test_write_delta_with_merge(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    df.write_delta(tmp_path)

    merger = df.write_delta(
        tmp_path,
        mode="merge",
        delta_merge_options={
            "predicate": "s.a = t.a",
            "source_alias": "s",
            "target_alias": "t",
        },
    )

    assert isinstance(merger, TableMerger)
    assert merger._builder.source_alias == "s"
    assert merger._builder.target_alias == "t"

    merger.when_matched_delete(predicate="t.a > 2").execute()

    result = pl.read_delta(tmp_path)

    expected = df.filter(pl.col("a") <= 2)
    assert_frame_equal(result, expected, check_row_order=False)


@pytest.mark.write_disk
def test_unsupported_dtypes(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [None]}, schema={"a": pl.Null})
    with pytest.raises(TypeError, match="unsupported data type"):
        df.write_delta(tmp_path / "null")

    df = pl.DataFrame({"a": [123]}, schema={"a": pl.Time})
    with pytest.raises(TypeError, match="unsupported data type"):
        df.write_delta(tmp_path / "time")


@pytest.mark.skip(
    reason="upstream bug in delta-rs causing categorical to be written as categorical in parquet"
)
@pytest.mark.write_disk
def test_categorical_becomes_string(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": ["A", "B", "A"]}, schema={"a": pl.Categorical})
    df.write_delta(tmp_path)
    df2 = pl.read_delta(tmp_path)
    assert_frame_equal(df2, pl.DataFrame({"a": ["A", "B", "A"]}, schema={"a": pl.Utf8}))


def test_scan_delta_DT_input(delta_table_path: Path) -> None:
    DT = DeltaTable(delta_table_path, version=0)
    ldf = pl.scan_delta(DT)

    expected = pl.DataFrame({"name": ["Joey", "Ivan"], "age": [14, 32]})
    assert_frame_equal(expected, ldf.collect(), check_dtypes=False)


@pytest.mark.write_disk
def test_read_delta_empty(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = str(tmp_path)

    DeltaTable.create(path, pl.DataFrame(schema={"x": pl.Int64}).to_arrow().schema)
    assert_frame_equal(pl.read_delta(path), pl.DataFrame(schema={"x": pl.Int64}))


@pytest.mark.write_disk
def test_read_delta_arrow_map_type(tmp_path: Path) -> None:
    payload = [
        {"id": 1, "account_id": {17: "100.01.001 Cash"}},
        {"id": 2, "account_id": {18: "180.01.001 Cash", 19: "foo"}},
    ]

    schema = pa.schema(
        [
            pa.field("id", pa.int32()),
            pa.field("account_id", pa.map_(pa.int32(), pa.string())),
        ]
    )
    table = pa.Table.from_pylist(payload, schema)

    expect = pl.DataFrame(table)

    table_path = str(tmp_path)
    write_deltalake(
        table_path,
        table,
        mode="overwrite",
    )

    assert_frame_equal(pl.scan_delta(table_path).collect(), expect)
    assert_frame_equal(pl.read_delta(table_path), expect)


@pytest.mark.may_fail_cloud  # reason: inspects logs
@pytest.mark.write_disk
def test_scan_delta_nanosecond_timestamp(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    df = pl.DataFrame(
        {"timestamp": [datetime(2025, 1, 1), datetime(2025, 1, 2)]},
        schema={"timestamp": pl.Datetime("us", time_zone="UTC")},
    )

    df_nano_ts = pl.DataFrame(
        {"timestamp": [datetime(2025, 1, 1), datetime(2025, 1, 2)]},
        schema={"timestamp": pl.Datetime("ns", time_zone=None)},
    )

    root = tmp_path / "delta"

    import deltalake

    df.write_delta(
        root,
        delta_write_options={
            "writer_properties": deltalake.WriterProperties(
                default_column_properties=deltalake.ColumnProperties(
                    statistics_enabled="NONE"
                )
            )
        },
    )

    # Manually overwrite the file with one that has nanosecond timestamps.
    parquet_files = [x for x in root.iterdir() if x.suffix == ".parquet"]
    assert len(parquet_files) == 1
    parquet_file_path = parquet_files[0]

    df_nano_ts.write_parquet(parquet_file_path)
    _resize_delta_add_actions(root)

    # Baseline: The timestamp in the file is in nanoseconds.
    q = pl.scan_parquet(parquet_file_path)
    assert q.collect_schema() == {"timestamp": pl.Datetime("ns", time_zone=None)}
    assert_frame_equal(q.collect(), df_nano_ts)

    q = pl.scan_delta(root)

    assert q.collect_schema() == {"timestamp": pl.Datetime("us", time_zone="UTC")}
    assert_frame_equal(q.collect(), df)

    # Ensure row-group skipping is functioning.
    q = pl.scan_delta(root).filter(
        pl.col("timestamp")
        < pl.lit(datetime(2025, 1, 1), dtype=pl.Datetime("us", time_zone="UTC"))
    )
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    assert_frame_equal(q.collect(), df.clear())
    assert "reading 0 / 1 row groups" in capfd.readouterr().err


@pytest.mark.write_disk
def test_scan_delta_nanosecond_timestamp_nested(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "c1": [
                {"timestamp": datetime(2025, 1, 1)},
                {"timestamp": datetime(2025, 1, 2)},
            ]
        },
        schema={"c1": pl.Struct({"timestamp": pl.Datetime("us", time_zone="UTC")})},
    )

    df_nano_ts = pl.DataFrame(
        {
            "c1": [
                {"timestamp": datetime(2025, 1, 1)},
                {"timestamp": datetime(2025, 1, 2)},
            ]
        },
        schema={"c1": pl.Struct({"timestamp": pl.Datetime("ns", time_zone=None)})},
    )

    root = tmp_path / "delta"

    df.write_delta(root)

    # Manually overwrite the file with one that has nanosecond timestamps.
    parquet_files = [x for x in root.rglob("*.parquet") if "_delta_log" not in x.parts]
    assert len(parquet_files) == 1
    parquet_file_path = parquet_files[0]

    df_nano_ts.write_parquet(parquet_file_path)
    _resize_delta_add_actions(root)

    # Baseline: The timestamp in the file is in nanoseconds.
    q = pl.scan_parquet(parquet_file_path)
    assert q.collect_schema() == {
        "c1": pl.Struct({"timestamp": pl.Datetime("ns", time_zone=None)})
    }
    assert_frame_equal(q.collect(), df_nano_ts)

    q = pl.scan_delta(root)

    assert q.collect_schema() == {
        "c1": pl.Struct({"timestamp": pl.Datetime("us", time_zone="UTC")})
    }
    assert_frame_equal(q.collect(), df)


@pytest.mark.write_disk
def test_scan_delta_schema_evolution_nested_struct_field_19915(tmp_path: Path) -> None:
    (
        pl.DataFrame(
            {"a": ["test"], "properties": [{"property_key": {"item": 1}}]}
        ).write_delta(tmp_path)
    )

    (
        pl.DataFrame(
            {
                "a": ["test1"],
                "properties": [{"property_key": {"item": 50, "item2": 10}}],
            }
        ).write_delta(
            tmp_path,
            mode="append",
            delta_write_options={"schema_mode": "merge"},
        )
    )

    q = pl.scan_delta(tmp_path)

    expect = pl.DataFrame(
        {
            "a": ["test", "test1"],
            "properties": [
                {"property_key": {"item": 1, "item2": None}},
                {"property_key": {"item": 50, "item2": 10}},
            ],
        },
        schema={
            "a": pl.String,
            "properties": pl.Struct(
                {"property_key": pl.Struct({"item": pl.Int64, "item2": pl.Int64})}
            ),
        },
    )

    assert_frame_equal(q.sort("a").collect(), expect)


@pytest.mark.write_disk
def test_scan_delta_storage_options_from_delta_table(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import polars.io.delta._dataset

    storage_options_checked = False

    def assert_scan_parquet_storage_options(*a: Any, **kw: Any) -> Any:
        nonlocal storage_options_checked

        assert kw["storage_options"] == {
            "aws_endpoint_url": "http://localhost:777",
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
            "aws_session_token": "...",
            "endpoint_url": "...",
        }

        storage_options_checked = True

        return pl.scan_parquet(*a, **kw)

    plmonkeypatch.setattr(
        polars.io.delta._dataset, "scan_parquet", assert_scan_parquet_storage_options
    )

    df = pl.DataFrame({"a": ["test"], "properties": [{"property_key": {"item": 1}}]})

    df.write_delta(tmp_path)

    tbl = DeltaTable(
        tmp_path,
        storage_options={
            "aws_endpoint_url": "http://localhost:333",
            "aws_access_key_id": "...",
            "aws_secret_access_key": "...",
            "aws_session_token": "...",
        },
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)

        q = pl.scan_delta(
            tbl,
            storage_options={
                "aws_endpoint_url": "http://localhost:777",
                "endpoint_url": "...",
            },
        )

        assert_frame_equal(q.collect(), df)

    assert storage_options_checked


def test_scan_delta_loads_aws_profile_endpoint_url(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    tmp_path.mkdir(exist_ok=True)

    cfg_file_path = tmp_path / "config"

    cfg_file_path.write_text("""\
[profile endpoint_333]
aws_access_key_id=A
aws_secret_access_key=A
endpoint_url = http://127.0.0.1:54321
""")

    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(cfg_file_path))
    plmonkeypatch.setenv("AWS_PROFILE", "endpoint_333")

    assert (
        builder := _init_credential_provider_builder(
            "auto", "s3://.../...", storage_options=None, caller_name="test"
        )
    ) is not None

    assert isinstance(
        provider := builder.build_credential_provider(),
        pl.CredentialProviderAWS,
    )

    assert provider._can_use_as_provider()

    assert provider._storage_update_options() == {
        "endpoint_url": "http://127.0.0.1:54321"
    }

    with pytest.raises((DeltaError, OSError), match=r"http://127.0.0.1:54321"):
        pl.scan_delta("s3://.../...").collect()

    with pytest.raises((DeltaError, OSError), match=r"http://127.0.0.1:54321"):
        pl.DataFrame({"x": 1}).write_delta("s3://.../...", mode="append")


def _df_many_types() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "p": [10, 10, 20, 20, 30, 30],
            "a": [1, 2, 3, 4, 5, None],
            "bool": [False, False, True, True, True, None],
            "int": [1, 2, 3, 4, 5, None],
            "float": [1.0, 2.0, 3.0, 4.0, 5.0, None],
            "string": ["a", "b", "c", "cc", "ccc", None],
            "struct": [
                {"x": 1, "y": 10},
                {"x": 2, "y": 20},
                {"x": 3, "y": 30},
                {"x": 4, "y": 40},
                {"x": 5, "y": 50},
                None,
            ],
        }
    ).with_columns(
        decimal=pl.col.a.cast(pl.Decimal(10, 2)),
        date=pl.date_range(pl.date(2020, 1, 1), pl.date(2020, 1, 6), closed="both"),
        datetime=pl.datetime_range(
            pl.datetime(2020, 1, 1), pl.datetime(2020, 1, 6), closed="both"
        ),
    )


@pytest.mark.parametrize(
    "expr",
    [
        # Bool (requires deltalake >= 1.5.1)
        ~pl.col.bool,
        pl.col.bool <= False,
        pl.col.bool < True,
        pl.col.bool.is_null(),
        # Integer
        pl.col.int == 2,
        pl.col.int <= 2,
        pl.col.int < 3,
        pl.col.int.is_null(),
        (pl.col.int < 2) & (pl.col.int.is_not_null()),
        # Float
        pl.col.float == 2.0,
        pl.col.float <= 2.0,
        pl.col.float < 3.0,
        pl.col.float.is_null(),
        # mixed
        (pl.col.int == 2) & (pl.col.float.is_not_null()),
        # String
        pl.col.string == "b",
        pl.col.string <= "b",
        pl.col.string.is_null(),
        # Decimal
        pl.col.decimal == pl.lit(2.0).cast(pl.Decimal(10, 2)),
        pl.col.decimal <= pl.lit(2.0).cast(pl.Decimal(10, 2)),
        pl.col.decimal < pl.lit(3.0).cast(pl.Decimal(10, 2)),
        pl.col.decimal.is_null(),
        # Struct whole-column null-count pushdown
        pl.col.struct.is_null(),
        # Struct per-field pushdown
        pl.col.struct.struct.field("x") == 2,
        pl.col.struct.struct.field("x") < 3,
        pl.col.struct.struct.field("x").is_null(),
        # whole-struct `==` is excluded: comparing structs needs ordering, which is
        # unimplemented and panics (a kernel gap, not a pushdown one). e.g.:
        # pl.col.struct == {"x": 2, "y": 20},
        # Date & datetime
        pl.col.date == pl.date(2020, 1, 1),
        pl.col.datetime == pl.datetime(2020, 1, 1),
        # on predicate
        pl.col.p == 10,
    ],
)
@pytest.mark.write_disk
def test_scan_delta_filter_delta_log_statistics_23780(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    expr: pl.Expr,
) -> None:
    df = _df_many_types()
    root = tmp_path / "delta"
    df.write_delta(root, delta_write_options={"partition_by": "p"})

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    assert_frame_equal(
        pl.scan_delta(root).filter(expr).collect(),
        df.filter(expr),
        check_column_order=False,
        check_row_order=False,
    )
    assert "skipping 2 / 3 files" in capfd.readouterr().err


@pytest.mark.write_disk
def test_scan_delta_extract_table_statistics_df(tmp_path: Path) -> None:
    import datetime

    df = _df_many_types()
    root = tmp_path / "delta"
    df.write_delta(root, delta_write_options={"partition_by": "p"})

    statistics_df = _extract_table_statistics_from_delta_add_actions(
        pl.DataFrame(DeltaTable(tmp_path / "delta").get_add_actions()),
        filter_columns=df.columns,
        schema=df.schema,
        verbose=False,
    )

    assert statistics_df is not None

    assert_frame_equal(
        statistics_df,
        pl.DataFrame(
            [
                pl.Series('len', [2, 2, 2], dtype=pl.Int64),
                pl.Series('p_nc', [None, None, None], dtype=get_index_type()),
                pl.Series('p_min', [None, None, None], dtype=pl.Int64),
                pl.Series('p_max', [None, None, None], dtype=pl.Int64),
                pl.Series('a_nc', [0, 1, 0], dtype=get_index_type()),
                pl.Series('a_min', [1, 5, 3], dtype=pl.Int64),
                pl.Series('a_max', [2, 5, 4], dtype=pl.Int64),
                pl.Series('bool_nc', [0, 1, 0], dtype=get_index_type()),
                pl.Series('bool_min', [False, True, True], dtype=pl.Boolean),
                pl.Series('bool_max', [False, True, True], dtype=pl.Boolean),
                pl.Series('int_nc', [0, 1, 0], dtype=get_index_type()),
                pl.Series('int_min', [1, 5, 3], dtype=pl.Int64),
                pl.Series('int_max', [2, 5, 4], dtype=pl.Int64),
                pl.Series('float_nc', [0, 1, 0], dtype=get_index_type()),
                pl.Series('float_min', [1.0, 5.0, 3.0], dtype=pl.Float64),
                pl.Series('float_max', [2.0, 5.0, 4.0], dtype=pl.Float64),
                pl.Series('string_nc', [0, 1, 0], dtype=get_index_type()),
                pl.Series('string_min', ['a', 'ccc', 'c'], dtype=pl.String),
                pl.Series('string_max', ['b', 'ccc', 'cc'], dtype=pl.String),
                pl.Series('struct_nc', [{'x': 0, 'y': 0}, {'x': 1, 'y': 1}, {'x': 0, 'y': 0}], dtype=pl.Struct({'x': get_index_type(), 'y': get_index_type()})),
                pl.Series('struct_min', [{'x': 1, 'y': 10}, {'x': 5, 'y': 50}, {'x': 3, 'y': 30}], dtype=pl.Struct({'x': pl.Int64, 'y': pl.Int64})),
                pl.Series('struct_max', [{'x': 2, 'y': 20}, {'x': 5, 'y': 50}, {'x': 4, 'y': 40}], dtype=pl.Struct({'x': pl.Int64, 'y': pl.Int64})),
                pl.Series('decimal_nc', [0, 1, 0], dtype=get_index_type()),
                pl.Series('decimal_min', [Decimal('1.00'), Decimal('5.00'), Decimal('3.00')], dtype=pl.Decimal(precision=10, scale=2)),
                pl.Series('decimal_max', [Decimal('2.00'), Decimal('5.00'), Decimal('4.00')], dtype=pl.Decimal(precision=10, scale=2)),
                pl.Series('date_nc', [0, 0, 0], dtype=get_index_type()),
                pl.Series('date_min', [datetime.date(2020, 1, 1), datetime.date(2020, 1, 5), datetime.date(2020, 1, 3)], dtype=pl.Date),
                pl.Series('date_max', [datetime.date(2020, 1, 2), datetime.date(2020, 1, 6), datetime.date(2020, 1, 4)], dtype=pl.Date),
                pl.Series('datetime_nc', [0, 0, 0], dtype=get_index_type()),
                pl.Series('datetime_min', [datetime.datetime(2020, 1, 1, 0, 0), datetime.datetime(2020, 1, 5, 0, 0), datetime.datetime(2020, 1, 3, 0, 0)], dtype=pl.Datetime(time_unit='us', time_zone=None)),
                pl.Series('datetime_max', [datetime.datetime(2020, 1, 2, 0, 0, 0, 1000), datetime.datetime(2020, 1, 6, 0, 0, 0, 1000), datetime.datetime(2020, 1, 4, 0, 0, 0, 1000)], dtype=pl.Datetime(time_unit='us', time_zone=None)),
            ]
        ),
        check_row_order=False
    )  # fmt: skip


@pytest.mark.parametrize(
    ("expr", "n_cols", "expect_n_files_skipped"),
    [
        (pl.col.a == 2, "0", 0),
        (pl.col.a == 2, "1", 1),
        (pl.col.b == 2, "1", 0),
        (pl.col.a == 2, "2", 1),
    ],
)
@pytest.mark.write_disk
def test_scan_delta_filter_delta_log_statistics_partial_23780(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    expr: pl.Expr,
    n_cols: str,
    expect_n_files_skipped: int,
) -> None:
    df = pl.DataFrame({"p": [10, 10, 20, 20], "a": [1, 2, 3, 4], "b": [1, 2, 3, 4]})

    root = tmp_path / "delta"
    df.write_delta(
        root,
        delta_write_options={
            "partition_by": "p",
            "configuration": {
                "delta.dataSkippingNumIndexedCols": n_cols  # Disable stats collection
            },
        },
    )

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    assert_frame_equal(
        pl.scan_delta(root).filter(expr).collect(),
        df.filter(expr),
        check_column_order=False,
        check_row_order=False,
    )
    assert f"skipping {expect_n_files_skipped} / 2 files" in capfd.readouterr().err


@pytest.mark.write_disk
def test_scan_delta_filter_delta_log_statistics_delete_partition_23780(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    df = pl.DataFrame(
        {
            "p": [10, 10, 20, 30],
            "a": [1, 2, 3, 4],
        }
    )
    root = tmp_path / "delta"

    df.write_delta(root, delta_write_options={"partition_by": "p"})

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    expr = pl.col.a == 2
    assert_frame_equal(
        pl.scan_delta(root).filter(expr).collect(),
        df.filter(expr),
        check_column_order=False,
        check_row_order=False,
    )
    assert "skipping 2 / 3 files" in capfd.readouterr().err

    from deltalake import DeltaTable

    dt = DeltaTable(root)
    dt.delete("p = 30")

    assert_frame_equal(
        pl.scan_delta(root).filter(expr).collect(),
        df.filter(expr),
        check_column_order=False,
        check_row_order=False,
    )
    assert "skipping 1 / 2 files" in capfd.readouterr().err


@pytest.mark.parametrize("use_pyarrow", [True, False])
@pytest.mark.write_disk
def test_scan_delta_use_pyarrow(tmp_path: Path, use_pyarrow: bool) -> None:
    df = pl.DataFrame({"year": [2025, 2026, 2026], "month": [0, 0, 0]})
    df.write_delta(tmp_path, delta_write_options={"partition_by": "year"})

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow)
        .filter(pl.col("year") == 2026)
        .collect(),
        pl.DataFrame({"year": [2026, 2026], "month": [0, 0]}),
    )

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow)
        .filter(pl.col("year") == 2026)
        .head(1)
        .collect(),
        pl.DataFrame({"year": [2026], "month": [0]}),
    )

    # Delta does not have stable file scan ordering.
    assert (
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow).head(1).collect().height == 1
    )


@pytest.mark.parametrize("use_pyarrow", [True, False])
@pytest.mark.write_disk
def test_scan_delta_use_pyarrow_single_file(tmp_path: Path, use_pyarrow: bool) -> None:
    df = pl.DataFrame({"year": [2025, 2026, 2026], "month": [0, 0, 0]})
    df.write_delta(tmp_path)

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow)
        .filter(pl.col("year") == 2026)
        .collect(),
        pl.DataFrame({"year": [2026, 2026], "month": [0, 0]}),
    )

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow)
        .filter(pl.col("year") == 2026)
        .head(1)
        .collect(),
        pl.DataFrame({"year": [2026], "month": [0]}),
    )

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow).head(1).collect(),
        pl.DataFrame({"year": [2025], "month": [0]}),
    )

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow)
        .head(1)
        .filter(pl.col("year") == 2026)
        .collect(),
        pl.DataFrame(schema={"year": pl.Int64, "month": pl.Int64}),
    )


@pytest.mark.write_disk
def test_delta_dataset_does_not_pickle_table_object(tmp_path: Path) -> None:
    df = pl.DataFrame({"row_index": [0, 1, 2, 3, 4]})
    df.write_delta(tmp_path)

    dataset = new_pl_delta_dataset(DeltaTable(tmp_path))

    assert dataset.table_.get() is not None
    dataset = pickle.loads(pickle.dumps(dataset))
    assert dataset.table_.get() is None

    assert_frame_equal(dataset.to_dataset_scan()[0].collect(), df)


def _write_column_mapped_delta_table(root: Path, protocol: dict[str, Any]) -> None:
    """Hand-write a Delta table with column mapping mode "name"."""
    import json
    import uuid

    import pyarrow.parquet as pq

    physical_names = {"id": f"col-{uuid.uuid4()}", "v": f"col-{uuid.uuid4()}"}
    data_path = root / "part-00000.parquet"
    (root / "_delta_log").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {physical_names["id"]: [1, 2, 3], physical_names["v"]: ["a", "b", "c"]}
        ),
        data_path,
    )

    fields = [
        {
            "name": name,
            "type": dtype,
            "nullable": True,
            "metadata": {
                "delta.columnMapping.id": column_id,
                "delta.columnMapping.physicalName": physical_names[name],
            },
        }
        for column_id, (name, dtype) in enumerate([("id", "long"), ("v", "string")], 1)
    ]
    actions = [
        {"protocol": protocol},
        {
            "metaData": {
                "id": str(uuid.uuid4()),
                "format": {"provider": "parquet", "options": {}},
                "schemaString": json.dumps({"type": "struct", "fields": fields}),
                "partitionColumns": [],
                "configuration": {
                    "delta.columnMapping.mode": "name",
                    "delta.columnMapping.maxColumnId": "2",
                },
                "createdTime": 0,
            }
        },
        {
            "add": {
                "path": data_path.name,
                "partitionValues": {},
                "size": data_path.stat().st_size,
                "modificationTime": 0,
                "dataChange": True,
            }
        },
    ]
    (root / "_delta_log" / "00000000000000000000.json").write_text(
        "".join(json.dumps(action) + "\n" for action in actions)
    )


@pytest.mark.parametrize(
    ("protocol", "match"),
    [
        (
            {"minReaderVersion": 2, "minWriterVersion": 5},
            r"reader version 2 \(column mapping\)",
        ),
        (
            {
                "minReaderVersion": 3,
                "minWriterVersion": 7,
                "readerFeatures": ["columnMapping"],
                "writerFeatures": ["columnMapping"],
            },
            "columnMapping",
        ),
    ],
    ids=["reader_v2", "reader_v3_feature"],
)
@pytest.mark.parametrize("use_pyarrow", [False, True])
@pytest.mark.parametrize("as_delta_table", [False, True])
@pytest.mark.write_disk
def test_scan_delta_column_mapping_raises_30179(
    tmp_path: Path,
    protocol: dict[str, Any],
    match: str,
    use_pyarrow: bool,
    as_delta_table: bool,
) -> None:
    _write_column_mapped_delta_table(tmp_path, protocol)
    source = DeltaTable(tmp_path) if as_delta_table else str(tmp_path)

    with pytest.raises(DeltaProtocolError, match=match):
        pl.read_delta(source, use_pyarrow=use_pyarrow)

    with pytest.raises(DeltaProtocolError, match=match):
        pl.scan_delta(source, use_pyarrow=use_pyarrow).filter(
            pl.col("id") == 2
        ).collect()

    # Pickling must not run the check; the reloaded table is checked.
    dataset = pickle.loads(pickle.dumps(new_pl_delta_dataset(source)))
    with pytest.raises(DeltaProtocolError, match=match):
        dataset.schema()


@pytest.mark.parametrize("use_pyarrow", [False, True])
@pytest.mark.write_disk
def test_scan_delta_v2_checkpoint_31546(tmp_path: Path, use_pyarrow: bool) -> None:
    from deltalake import TableFeatures
    from deltalake.table import SUPPORTED_READER_FEATURES

    if "v2Checkpoint" not in SUPPORTED_READER_FEATURES or not hasattr(
        TableFeatures, "V2Checkpoint"
    ):
        pytest.skip("installed deltalake cannot create v2 checkpoints")

    df = pl.DataFrame(
        {
            "id": list(range(1000)),
            "name": [f"n{i % 7}" for i in range(1000)],
        }
    )
    df.write_delta(tmp_path)
    DeltaTable(tmp_path).alter.add_feature(
        TableFeatures.V2Checkpoint, allow_protocol_versions_increase=True
    )
    df.write_delta(tmp_path, mode="append")
    DeltaTable(tmp_path).create_checkpoint()

    protocol = DeltaTable(tmp_path).protocol()
    assert protocol.reader_features is not None
    assert "v2Checkpoint" in protocol.reader_features

    expected = pl.concat([df, df])
    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow).collect(),
        expected,
        check_row_order=False,
    )
    assert_frame_equal(
        pl.read_delta(tmp_path, use_pyarrow=use_pyarrow),
        expected,
        check_row_order=False,
    )


@pytest.mark.parametrize("use_pyarrow", [True, False])
@pytest.mark.write_disk
def test_delta_partition_filter(tmp_path: Path, use_pyarrow: bool) -> None:
    df = pl.DataFrame({"row_index": [0, 1, 2, 3, 4], "year": 2026})
    df.write_delta(tmp_path, delta_write_options={"partition_by": "year"})

    for path in DeltaTable(tmp_path).file_uris():
        Path(path).unlink()

    with pytest.raises((FileNotFoundError, OSError)):
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow).collect()

    assert_frame_equal(
        pl.scan_delta(tmp_path, use_pyarrow=use_pyarrow)
        .filter(pl.col("year") < 0)
        .collect(),
        pl.DataFrame(schema=df.schema),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("use_pyarrow", [True, False])
def test_scan_delta_collect_without_version_scans_latest(
    tmp_path: Path,
    use_pyarrow: bool,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    pl.DataFrame({"a": [0]}).write_delta(tmp_path)
    table = DeltaTable(tmp_path)

    q = pl.scan_delta(table, use_pyarrow=use_pyarrow)

    assert_frame_equal(q.collect(), pl.DataFrame({"a": [0]}))

    pl.DataFrame({"a": [1]}).write_delta(table, mode="append")

    assert_frame_equal(q.collect().sort("*"), pl.DataFrame({"a": [0, 1]}))

    version = table.version()

    q_with_id = pl.scan_delta(table, use_pyarrow=use_pyarrow, version=version)

    assert_frame_equal(q_with_id.collect().sort("*"), pl.DataFrame({"a": [0, 1]}))

    pl.DataFrame({"a": [2]}).write_delta(table, mode="append")

    assert_frame_equal(q.collect().sort("*"), pl.DataFrame({"a": [0, 1, 2]}))

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    assert_frame_equal(q_with_id.collect().sort("*"), pl.DataFrame({"a": [0, 1]}))

    capture = capfd.readouterr().err

    assert (
        "DeltaDataset: to_dataset_scan(): early return (version_key = '1')" in capture
    )


@pytest.mark.write_disk
def test_scan_delta_filter_delta_log_statistics_missing_26444(tmp_path: Path) -> None:
    pl.DataFrame({"x": [1, 2], "y": [True, False]}).write_delta(tmp_path)

    assert_frame_equal(
        pl.scan_delta(tmp_path).filter("y").collect(),
        pl.DataFrame({"x": 1, "y": True}),
    )

    schema = {
        "bool": pl.Boolean,
        "string": pl.String,
        "binary": pl.Binary,
        "int8": pl.Int8,
        "null": pl.Null,
    }

    for actions_df in [
        pl.DataFrame({"num_records": [1, 2, 3]}),
        pl.DataFrame({"num_records": [1, 2, 3], "min": [{}, {}, {}]}),
        pl.DataFrame({"num_records": [1, 2, 3], "max": [{}, {}, {}]}),
        pl.DataFrame({"num_records": [1, 2, 3], "null_count": [{}, {}, {}]}),
    ]:
        df = _extract_table_statistics_from_delta_add_actions(
            actions_df,
            filter_columns=[*schema],
            schema=schema,
            verbose=False,
        )

        assert df is not None

        assert_frame_equal(
            df,
            pl.DataFrame(
                [
                    pl.Series("len", [1, 2, 3], dtype=pl.Int64),
                    pl.Series("bool_nc", [None, None, None], dtype=pl.UInt32),
                    pl.Series("bool_min", [None, None, None], dtype=pl.Boolean),
                    pl.Series("bool_max", [None, None, None], dtype=pl.Boolean),
                    pl.Series("string_nc", [None, None, None], dtype=pl.UInt32),
                    pl.Series("string_min", [None, None, None], dtype=pl.String),
                    pl.Series("string_max", [None, None, None], dtype=pl.String),
                    pl.Series("binary_nc", [None, None, None], dtype=pl.UInt32),
                    pl.Series("binary_min", [None, None, None], dtype=pl.Binary),
                    pl.Series("binary_max", [None, None, None], dtype=pl.Binary),
                    pl.Series("int8_nc", [None, None, None], dtype=pl.UInt32),
                    pl.Series("int8_min", [None, None, None], dtype=pl.Int8),
                    pl.Series("int8_max", [None, None, None], dtype=pl.Int8),
                    pl.Series("null_nc", [None, None, None], dtype=pl.UInt32),
                    pl.Series("null_min", [None, None, None], dtype=pl.Null),
                    pl.Series("null_max", [None, None, None], dtype=pl.Null),
                ]
            ),
        )

        assert (
            _extract_table_statistics_from_delta_add_actions(
                pl.DataFrame(),
                filter_columns=[*schema],
                schema=schema,
                verbose=False,
            )
            is None
        )


@pytest.mark.write_disk
def test_scan_delta_filter_combined_predicates_statistics_27072(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    df = pl.DataFrame({"p": [10, 10, 20, 20, 30, 30]})

    dfs = [df.with_columns(pl.lit(i).alias("a")) for i in range(3)]

    root = tmp_path / "delta"
    for df in dfs:
        df.write_delta(root, delta_write_options={"partition_by": "p"}, mode="append")

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    filter = (pl.col("p") == 10) & (pl.col("a") == 1)

    assert_frame_equal(
        pl.scan_delta(root).filter(filter).collect(),
        pl.concat(dfs).filter(filter),
        check_column_order=False,
        check_row_order=False,
    )
    assert "skipping 8 / 9 files" in capfd.readouterr().err


@pytest.mark.write_disk
def test_scan_delta_literal_filter_empty_df_27242(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)})
    df.write_delta(tmp_path)

    out = pl.scan_delta(tmp_path).filter(pl.lit(True)).collect()
    assert_frame_equal(df, out)


@pytest.mark.write_disk
def test_scan_delta_use_pyarrow_float_literals(tmp_path: Path) -> None:
    df = pl.DataFrame({"f": [1.0, 2.5, 1e20]})
    df.write_delta(tmp_path)

    # Floats are rendered as Python float literals, also when integral (`1.0`, `1e20`).
    for predicate in [
        pl.col("f").is_in([1.0, 1e20]),
        pl.col("f") == 1e20,
        pl.col("f") == 1.0,
    ]:
        assert_frame_equal(
            pl.scan_delta(tmp_path, use_pyarrow=True).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


def test_scan_delta_predicate_pushdown_struct_column_27857(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "error_flags": pl.Series(
                [
                    {"length_issue": True, "incomplete": True},
                    {"length_issue": False, "incomplete": False},
                ]
            )
        }
    )
    df.write_delta(tmp_path)

    predicate = pl.any_horizontal(pl.col("error_flags").struct.unnest())
    out = pl.scan_delta(tmp_path).filter(predicate).collect()

    expected = pl.DataFrame(
        {"error_flags": pl.Series([{"length_issue": True, "incomplete": True}])}
    )
    assert_frame_equal(out, expected)


@pytest.mark.write_disk
def test_scan_delta_filter_truncated_timestamp_max_statistics_30147(
    tmp_path: Path,
) -> None:
    # The Delta protocol truncates timestamp min/max statistics to milliseconds, so
    # the max in the log can be below the real max of the file.
    first = datetime(2026, 1, 1, 0, 0, 0, 999)
    second = datetime(2026, 1, 1, 1, 0, 0)

    pl.DataFrame({"ts": [first], "s": [{"ts": first}]}).write_delta(tmp_path)
    pl.DataFrame({"ts": [second], "s": [{"ts": second}]}).write_delta(
        tmp_path, mode="append"
    )

    q = pl.scan_delta(tmp_path)
    ts = pl.col("ts")
    s_ts = pl.col("s").struct.field("ts")

    assert q.filter(ts == first).collect().height == 1
    assert q.filter(ts >= first).collect().height == 2
    assert q.filter(ts > first).collect().height == 1
    assert q.filter(ts.is_in([first])).collect().height == 1
    assert q.filter(s_ts == first).collect().height == 1
    assert q.filter(s_ts >= first).collect().height == 2


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_widen_truncated_timestamp_max(time_unit: TimeUnit) -> None:
    one_ms = {"ms": 1, "us": 1_000, "ns": 1_000_000}[time_unit]
    dtype = pl.Datetime(time_unit, "UTC")
    i64_max = 2**63 - 1

    s = pl.Series("a", [0, i64_max - one_ms, i64_max, None]).cast(dtype)
    out = _widen_truncated_timestamp_max(s)

    # Keeps the time unit and maps overflow to null (unknown) instead of wrapping.
    assert out.dtype == dtype
    assert out.to_physical().to_list() == [one_ms, i64_max, None, None]

    struct_dtype = pl.Struct({"x": pl.Struct({"ts": dtype}), "y": pl.Int64})
    s = pl.Series(
        "s",
        [{"x": {"ts": 0}, "y": 0}, None, {"x": None, "y": None}],
        dtype=pl.Struct({"x": pl.Struct({"ts": pl.Int64}), "y": pl.Int64}),
    ).cast(struct_dtype)
    out = _widen_truncated_timestamp_max(s)

    assert out.dtype == struct_dtype
    assert out.struct.field("x").struct.field("ts").to_physical().to_list() == [
        one_ms,
        None,
        None,
    ]
    assert out.is_null().to_list() == [False, True, False]


@pytest.mark.write_disk
def test_scan_delta_predicate_pushdown_struct_is_not_null(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # A struct row with a null *field* is still a non-null *struct*, so `is_not_null()`
    # must keep it. The per-field null count must not be read as the struct's row-level
    # null count, or it would wrongly skip the first file (`a` all-null, structs valid).
    st = pl.Struct({"a": pl.Int64, "b": pl.Int64})
    df = pl.DataFrame(
        {
            "s": pl.Series(
                [{"a": None, "b": 1}, {"a": None, "b": 2}, {"a": 5, "b": 5}], dtype=st
            )
        }
    )
    df[:2].write_delta(tmp_path)
    df[2:].write_delta(tmp_path, mode="append")

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = pl.scan_delta(tmp_path).filter(pl.col("s").is_not_null()).collect()
    err = capfd.readouterr().err

    # Every struct is non-null, so all rows are kept; the first file (`a` all-null)
    # must not be pruned.
    assert_frame_equal(out, df, check_row_order=False)
    assert "skipping 1 / 2 files" not in err


@pytest.mark.write_disk
def test_scan_delta_resolves_heavy_footers(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Heavy-footer resolution needs the file sizes recorded in the Delta log.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    properties = WriterProperties(max_row_group_size=500)

    for n in [20, 4000, 20]:
        pl.DataFrame({"x": range(n)}).write_delta(
            tmp_path,
            mode="append",
            delta_write_options={"writer_properties": properties},
        )

    dataset = new_pl_delta_dataset(DeltaTable(tmp_path))
    capfd.readouterr()
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset, resolve_heavy_sources=4))

    retained = lf._ldf._retained_parquet_footers()
    # Retain source 0 and the heavy file's eight row groups.
    assert len(retained) == 1
    assert retained[0][0][1] == 1
    assert sorted(rg for _, rg in retained[0]) == [1, 8]

    assert lf.collect().height == 4040
    assert "parquet resolve: pinned 1 / 1 heavy sources" in capfd.readouterr().err


@pytest.mark.parametrize(
    "partition_values", [["0", "1"], ["a b", "100%"], ["\u00e4/\u00f6", "z"]]
)
@pytest.mark.write_disk
def test_scan_delta_source_sizes_match_the_file_list(
    tmp_path: Path, partition_values: list[str]
) -> None:
    # Match sizes against full paths, including encoded partition directories.
    for value in partition_values:
        pl.DataFrame({"p": [value] * 10, "x": range(10)}).write_delta(
            tmp_path, mode="append", delta_write_options={"partition_by": "p"}
        )

    table = DeltaTable(tmp_path)
    uris = table.file_uris()

    assert _source_sizes(
        uris, _table_root(table.table_uri), table._table.get_add_file_sizes()
    ) == [Path(uri).stat().st_size for uri in uris]


def test_delta_table_root_normalisation() -> None:
    # Match local file URIs and Polars' lakefs-to-s3 rewrite.
    assert _table_root("file:///private/var/t") == "/private/var/t/"
    drive = "C:/Users/t/" if sys.platform == "win32" else "/C:/Users/t/"
    assert _table_root("file:///C:/Users/t") == drive
    assert _table_root("s3://bucket/t/") == "s3://bucket/t/"
    assert _table_root("lakefs://repo/main/t") == "s3://repo/main/t/"


def test_delta_source_sizes_lookup() -> None:
    root = "/t/"
    # Files in different partitions can share a name; key on the relative path.
    sizes = {"p=0/part.parquet": 100, "p=1/part.parquet": 200}
    paths = ["/t/p=0/part.parquet", "/t/p=1/part.parquet"]

    assert _source_sizes(paths, root, sizes) == [100, 200]
    # The result follows the scan order, not the dict order.
    assert _source_sizes(paths[::-1], root, dict(reversed(sizes.items()))) == [200, 100]

    # A nested directory that repeats the table name is a distinct key.
    nested = {"part.parquet": 100, "t/part.parquet": 200}
    assert _source_sizes(["/t/part.parquet", "/t/t/part.parquet"], root, nested) == [
        100,
        200,
    ]

    # Unknown paths disable size hints.
    assert _source_sizes(["/other/part.parquet"], root, sizes) is None
    assert _source_sizes(["/t/p=2/part.parquet"], root, sizes) is None


@pytest.mark.write_disk
def test_scan_delta_resolves_heavy_footers_with_encoded_partition_values(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Encoded partition values must not disable sizes or heavy-footer resolution.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    properties = WriterProperties(max_row_group_size=500)

    for value, n in [("a b", 20), ("100%", 4000), ("\u00e4/\u00f6", 20)]:
        pl.DataFrame({"p": [value] * n, "x": range(n)}).write_delta(
            tmp_path,
            mode="append",
            delta_write_options={
                "partition_by": "p",
                "writer_properties": properties,
            },
        )

    dataset = new_pl_delta_dataset(DeltaTable(tmp_path))
    capfd.readouterr()
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset, resolve_heavy_sources=4))

    retained = lf._ldf._retained_parquet_footers()
    # Retain source 0 and the heavy file's eight row groups.
    assert len(retained) == 1
    assert retained[0][0][1] == 1
    assert sorted(rg for _, rg in retained[0]) == [1, 8]

    assert lf.collect().height == 4040
    assert "parquet resolve: pinned 1 / 1 heavy sources" in capfd.readouterr().err


@pytest.mark.slow
@pytest.mark.write_disk
def test_scan_delta_resolves_heavy_footers_on_object_store(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Match encoded paths to sizes, then read source 0 and the heavy-file footer.
    import threading

    from tests.unit.io.cloud.conftest import CountingS3

    s3 = CountingS3()
    threading.Thread(target=s3.server.serve_forever, daemon=True).start()
    s3.client.create_bucket(Bucket="bucket")

    try:
        storage_options = {
            "AWS_ACCESS_KEY_ID": s3.storage_options["aws_access_key_id"],
            "AWS_SECRET_ACCESS_KEY": s3.storage_options["aws_secret_access_key"],
            "AWS_REGION": s3.storage_options["aws_region"],
            "AWS_ENDPOINT_URL": s3.endpoint,
            "AWS_ALLOW_HTTP": "true",
            # Allow commits to mock S3 without an external lock.
            "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
        }
        properties = WriterProperties(max_row_group_size=500)

        for value, n in [("a b", 20), ("100%", 4000), ("ä/ö", 20)]:
            pl.DataFrame({"p": [value] * n, "x": range(n)}).write_delta(
                "s3://bucket/t",
                mode="append",
                storage_options=storage_options,
                delta_write_options={
                    "partition_by": "p",
                    "writer_properties": properties,
                },
            )

        table = DeltaTable("s3://bucket/t", storage_options=storage_options)
        uris = table.file_uris()

        # Encoded partition values must not break the size pairing.
        sizes = _source_sizes(
            uris, _table_root(table.table_uri), table._table.get_add_file_sizes()
        )
        assert sizes is not None
        assert len(sizes) == len(uris)

        dataset = DeltaDataset(
            table_=NoPickleOption(table),
            table_uri_=None,
            version=None,
            storage_options=storage_options,  # type: ignore[arg-type]
            credential_provider_builder=None,
            delta_table_options=None,
            use_pyarrow=False,
            pyarrow_options=None,
        )

        plmonkeypatch.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()

        lf = wrap_ldf(
            PyLazyFrame.new_from_dataset_object(dataset, resolve_heavy_sources=4)
        )

        mark = len(s3.log)
        retained = lf._ldf._retained_parquet_footers()
        planning = s3.since(mark)

        heavy = sizes.index(max(sizes))
        assert retained == [[(0, 1), (heavy, 8)]]
        assert "parquet resolve: pinned 1 / 1 heavy sources" in capfd.readouterr().err

        # Only the retained sources had their footers fetched.
        assert s3.range_get_keys(planning) == {
            uris[i].removeprefix("s3://") for i, _ in retained[0]
        }
    finally:
        s3.server.shutdown()


def join_structure(lf: pl.LazyFrame) -> list[str]:
    return [
        line.strip()
        for line in lf.explain().splitlines()
        if "JOIN" in line or "ON:" in line or "SCAN" in line
    ]


def small_build_side(*keys: int, key: str) -> pl.LazyFrame:
    # Only a filtered build side publishes a runtime filter.
    lf = pl.LazyFrame({key: list(keys), "e": list(range(len(keys)))})
    return lf.filter(pl.col("e") >= 0)


@pytest.mark.write_disk
def test_scan_delta_join_order_matches_parquet(tmp_path: Path) -> None:
    n = 1000
    frames = {
        "a": pl.DataFrame({"k": [i % 5 for i in range(n)], "x": range(n)}),
        "b": pl.DataFrame({"k": [i % 5 for i in range(n)], "y": range(n)}),
        "d": pl.DataFrame({"k": range(5), "flag": [True] + 4 * [False]}),
    }
    for name, df in frames.items():
        df.write_delta(tmp_path / name)
    files = {name: DeltaTable(tmp_path / name).file_uris() for name in frames}

    def query(scan: Callable[[str], pl.LazyFrame]) -> pl.LazyFrame:
        return (
            scan("a")
            .join(scan("b"), on="k")
            .join(scan("d").filter(pl.col("flag")), on="k")
        )

    delta = query(lambda name: pl.scan_delta(tmp_path / name))
    parquet = query(lambda name: pl.scan_parquet(files[name]))

    structure = join_structure(delta)
    assert structure == join_structure(parquet)

    # The filtered dimension is joined before the other fact.
    plan = "\n".join(structure)
    assert plan.index(files["d"][0]) < plan.index(files["b"][0])


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.write_disk
def test_scan_delta_runtime_join_filter(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    renamed: bool,
) -> None:
    # The scans here are far smaller than the probe sides worth filtering by default.
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    # One file per append.
    for i in range(3):
        pl.DataFrame({"x": range(100 * i, 100 * i + 100), "f": range(100)}).write_delta(
            tmp_path, mode="append"
        )

    # The table statistics hold `f`. They only hold `x` if the join key has its name.
    probe = pl.scan_delta(tmp_path).filter(pl.col("f") >= 0)
    if not renamed:
        # The statistics of `x` skip a file.
        probe = probe.filter(pl.col("x") < 200)
    key = "k" if renamed else "x"
    q = probe.rename({"x": key}).join(small_build_side(150, 160, key=key), on=key)
    assert 'col("x").dynamic_predicate()' in q.explain(engine="streaming")

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    # The reader prunes row groups only with its capabilities.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "0")
    capfd.readouterr()
    out = q.collect(engine="streaming")
    err = capfd.readouterr().err

    skipped = 0 if renamed else 1
    assert f"allows skipping {skipped} / 3 files" in err
    assert err.count("reading 0 / 1 row groups") == 2 - skipped
    assert err.count("reading 1 / 1 row groups") == 1
    assert_frame_equal(
        out,
        pl.DataFrame({key: [150, 160], "f": [50, 60], "e": [0, 1]}),
        check_row_order=False,
    )


@pytest.mark.write_disk
def test_scan_delta_runtime_join_filter_with_partition_predicate(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # The scans here are far smaller than the probe sides worth filtering by default.
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    for p in range(3):
        pl.DataFrame({"x": range(100 * p, 100 * p + 100), "p": p}).write_delta(
            tmp_path, mode="append", delta_write_options={"partition_by": "p"}
        )

    q = (
        pl.scan_delta(tmp_path)
        .filter(pl.col("p") >= 1)
        .join(small_build_side(150, 160, key="x"), on="x")
        .select("x", "e")
    )

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    # The reader prunes row groups only with its capabilities.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "0")
    capfd.readouterr()
    out = q.collect(engine="streaming")
    err = capfd.readouterr().err

    # The partition predicate skips a file, and the reader still gets the runtime
    # filter.
    assert "allows skipping 1 / 3 files" in err
    assert err.count("reading 0 / 1 row groups") == 1
    assert err.count("reading 1 / 1 row groups") == 1
    assert_frame_equal(
        out, pl.DataFrame({"x": [150, 160], "e": [0, 1]}), check_row_order=False
    )


@pytest.mark.write_disk
def test_scan_delta_partition_values_from_log(tmp_path: Path) -> None:
    root = tmp_path / "version=1"
    df = pl.DataFrame(
        {
            "x": [0, 1, 2],
            "p": [0, 1, None],
            "s": ["a=b/c", "sp ace", None],
            "d": [date(2020, 1, 1), date(2020, 1, 2), None],
            "t": [
                datetime(2020, 1, 1, tzinfo=UTC),
                datetime(2020, 1, 2, tzinfo=UTC),
                None,
            ],
        }
    )
    df.write_delta(root, delta_write_options={"partition_by": ["p", "s", "d", "t"]})

    lf = pl.scan_delta(root)
    assert_frame_equal(lf.collect(), df, check_row_order=False)
    assert_frame_equal(lf.filter(pl.col("s") == "a=b/c").collect(), df[:1])
    assert_frame_equal(lf.filter(pl.col("t").is_null()).collect(), df[2:])


@pytest.mark.write_disk
def test_scan_delta_aggregates_do_not_load_statistics(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Delta statistics are loose: aggregates neither use nor load them.
    pl.DataFrame({"a": [1, 2]}).write_delta(tmp_path / "t")
    pl.DataFrame({"a": [3]}).write_delta(tmp_path / "t", mode="append")
    DeltaTable.create(tmp_path / "empty", pa.schema([("a", pa.int64())]))
    calls = []
    get_add_actions = DeltaTable.get_add_actions

    def count(self: DeltaTable, *args: Any, **kwargs: Any) -> Any:
        calls.append(self)
        return get_add_actions(self, *args, **kwargs)

    plmonkeypatch.setattr(DeltaTable, "get_add_actions", count)
    for name, expected in [("t", (3, 3)), ("empty", (None, 0))]:
        q = pl.scan_delta(tmp_path / name).select(pl.col("a").max(), pl.len())
        assert q.collect().row(0) == expected
        # A duplicated subplan
        assert pl.concat([q, q]).collect().rows() == [expected, expected]
    assert calls == []


@pytest.mark.parametrize(
    "configuration",
    [
        {"delta.dataSkippingNumIndexedCols": "2"},
        {"delta.dataSkippingStatsColumns": "s.y"},
    ],
)
@pytest.mark.write_disk
def test_scan_delta_struct_null_counts_cover_only_some_fields(
    tmp_path: Path,
    configuration: dict[str, str],
) -> None:
    # The statistics of a struct column may cover only some of its fields: the missing
    # ones are unknown (null), matched by name, and the filter still works.
    import pyarrow as pa
    from deltalake import write_deltalake

    dtype = pa.struct([("x", pa.int64()), ("y", pa.int64())])
    first = pa.table(
        {
            "a": [1, 2],
            "s": pa.array([{"x": None, "y": 1}, {"x": None, "y": 2}], type=dtype),
        }
    )
    second = pa.table(
        {
            "a": [3, 4],
            "s": pa.array([{"x": 5, "y": None}, {"x": 6, "y": None}], type=dtype),
        }
    )
    path = tmp_path / "t"
    write_deltalake(path, first, configuration=configuration)
    write_deltalake(path, second, mode="append")

    x, y = pl.col("s").struct.field("x"), pl.col("s").struct.field("y")
    for pred, rows in [
        (x.is_null(), [1, 2]),
        (y.is_null(), [3, 4]),
        (x.is_not_null(), [3, 4]),
        (x > 4, [3, 4]),
        (y > 1, [2]),
    ]:
        out = pl.scan_delta(path).filter(pred).collect()
        assert sorted(out["a"].to_list()) == rows


@pytest.mark.parametrize("odd", ["*", "^.*$", "^o$", "a.b", "a b"])
@pytest.mark.write_disk
def test_scan_delta_struct_field_names_are_not_selectors(
    tmp_path: Path, odd: str
) -> None:
    # Field names are data: `*` or `^...$` must not act as a wildcard or a regex when
    # the statistics structs are rebuilt.
    inner = pa.struct([(odd, pa.int64()), ("o", pa.int64())])
    outer = pa.struct([("n", inner), (odd, pa.int64())])
    path = tmp_path / "t"
    for i, rows in enumerate([[1, 2], [3, 4], [5, 6]]):
        table = pa.table(
            {
                "a": rows,
                "s": pa.array([{odd: r, "o": r + 10} for r in rows], type=inner),
                "t": pa.array(
                    [{"n": {odd: r, "o": r + 10}, odd: r} for r in rows], type=outer
                ),
            }
        )
        write_deltalake(path, table, mode="append" if i else "error")

    s, t = pl.col("s"), pl.col("t")
    eager = pl.read_delta(path)
    preds = [
        s.struct.field("o") == 13,
        t.struct.field("n").struct.field("o") == 13,
    ]
    if odd in ("a.b", "a b"):
        # Filtering on a selector-like name itself is not expressible by name.
        preds += [
            s.struct.field(odd) == 3,
            t.struct.field("n").struct.field(odd) == 3,
            t.struct.field(odd) == 3,
        ]
    for pred in preds:
        expected = eager.filter(pred)
        assert expected.height == 1
        assert_frame_equal(pl.scan_delta(path).filter(pred).collect(), expected)


@pytest.mark.write_disk
def test_scan_delta_struct_field_named_like_a_default_column_name(
    tmp_path: Path,
) -> None:
    # An empty field name next to `column_0` (the name an unnamed column gets).
    fields = [pa.field("", pa.int64()), pa.field("column_0", pa.int64())]
    path = tmp_path / "t"
    for i, second in enumerate([[3, 4], [9, 10]]):
        struct = pa.StructArray.from_arrays(
            [pa.array([None, 5], type=pa.int64()), pa.array(second)], fields=fields
        )
        write_deltalake(
            path, pa.table({"id": [2 * i, 2 * i + 1], "s": struct}), mode="append"
        )

    pred = pl.col("s").struct.field("column_0") == 3
    expected = pl.read_delta(path).filter(pred)
    assert expected.height == 1
    assert_frame_equal(pl.scan_delta(path).filter(pred).collect(), expected)


_FIELD_NAMES = st.one_of(
    st.sampled_from(
        ["", "*", "^.*$", "^o$", "column_0", "column_1", "a.b", "a b", "\u00e9\u65e5"]
    ),
    st.text(max_size=3),
)


@st.composite
def _struct_dtypes(draw: st.DrawFn, depth: int = 2) -> pl.Struct:
    names = draw(st.lists(_FIELD_NAMES, min_size=1, max_size=4, unique=True))
    return pl.Struct(
        [
            pl.Field(
                n,
                draw(_struct_dtypes(depth - 1))
                if depth > 0 and draw(st.booleans())
                else pl.Int64,
            )
            for n in names
        ]
    )


@st.composite
def _target_dtypes(draw: st.DrawFn, source: pl.Struct) -> pl.Struct:
    """Some of the source's fields reordered, plus fields the source lacks."""
    keep = draw(st.permutations(source.fields))
    keep = keep[: draw(st.integers(0, len(keep)))]
    fields = [
        pl.Field(
            f.name,
            draw(_target_dtypes(f.dtype))
            if isinstance(f.dtype, pl.Struct)
            else f.dtype,
        )
        for f in keep
    ]
    taken = {f.name for f in source.fields}
    extra = draw(
        st.lists(_FIELD_NAMES.filter(lambda n: n not in taken), max_size=2, unique=True)
    )
    fields += [pl.Field(n, pl.Int64) for n in extra]
    return pl.Struct(draw(st.permutations(fields)) or [pl.Field("__new__", pl.Int64)])


def _struct_values(draw: Callable[..., Any], dtype: PolarsDataType) -> Any:
    if isinstance(dtype, pl.Struct):
        if draw(st.integers(0, 4)) == 0:
            return None
        return {f.name: _struct_values(draw, f.dtype) for f in dtype.fields}
    return draw(st.none() | st.integers(-5, 5))


def _expected_by_name(value: Any, dtype: pl.Struct) -> Any:
    if value is None:
        return None
    return {
        f.name: (
            _expected_by_name(value[f.name], f.dtype)
            if f.name in value and isinstance(f.dtype, pl.Struct)
            else value.get(f.name)
        )
        for f in dtype.fields
    }


@settings(max_examples=100, deadline=None)
@given(data=st.data())
def test_struct_by_name_matches_fields_by_exact_name(data: st.DataObject) -> None:
    source = data.draw(_struct_dtypes())
    target = data.draw(_target_dtypes(source))
    n = data.draw(st.integers(1, 4))
    rows = [_struct_values(data.draw, source) for _ in range(n)]
    s = pl.Series("s", rows, dtype=source)

    out = _struct_by_name(s, target)

    assert out.dtype == target
    assert out.name == "s"
    assert out.to_list() == [_expected_by_name(r, target) for r in rows]


@pytest.mark.write_disk
def test_scan_delta_refreshed_to_column_mapping_raises(tmp_path: Path) -> None:
    write_deltalake(tmp_path, pa.table({"old_id": [111]}))
    log = tmp_path / "_delta_log"
    lines = (log / f"{0:020d}.json").read_text().splitlines()
    metadata = next(r["metaData"] for r in map(json.loads, lines) if "metaData" in r)
    schema = json.loads(metadata["schemaString"])
    schema["fields"][0]["metadata"] = {
        "delta.columnMapping.id": 1,
        "delta.columnMapping.physicalName": "old_id",
    }
    metadata["schemaString"] = json.dumps(schema)
    metadata["configuration"] = {
        "delta.columnMapping.mode": "name",
        "delta.columnMapping.maxColumnId": "1",
    }
    commit = [
        {"protocol": {"minReaderVersion": 2, "minWriterVersion": 5}},
        {"metaData": metadata},
    ]
    (log / f"{1:020d}.json").write_text("".join(json.dumps(r) + "\n" for r in commit))

    # Another thread refreshes the shared table while the scan is planned.
    table = DeltaTable(tmp_path, version=0)
    original_schema = table.schema

    def refreshing_schema() -> Any:
        result = original_schema()
        if sys._getframe(1).f_code.co_name == "_deltalake_scan_input":
            table.schema = original_schema  # type: ignore[method-assign]
            table.load_as_version(1)
        return result

    table.schema = refreshing_schema  # type: ignore[method-assign]
    with pytest.raises(DeltaProtocolError):
        pl.scan_delta(table).collect()


@pytest.mark.write_disk
def test_scan_delta_table_refreshed_between_reads(tmp_path: Path) -> None:
    for partitioned in [False, True]:
        root = tmp_path / str(partitioned)
        options = {"partition_by": ["p"]} if partitioned else {}
        # Version 0 holds one file with a=1; version 1 replaces it by one with a=3.
        pl.DataFrame({"a": [1], "p": [1]}).write_delta(
            root, mode="append", delta_write_options=options
        )
        pl.DataFrame({"a": [3], "p": [3]}).write_delta(
            root, mode="overwrite", delta_write_options=options
        )
        table = DeltaTable(root, version=0)
        get_add_actions = table.get_add_actions

        def refreshed_add_actions(*args: Any, **kwargs: Any) -> Any:
            # Another thread refreshes the shared table after file_uris() was read.
            table.load_as_version(1)  # noqa: B023
            return get_add_actions(*args, **kwargs)  # noqa: B023

        table.get_add_actions = refreshed_add_actions  # type: ignore[method-assign]
        # Pairing version 1's statistics with version 0's file would prune it.
        with pytest.raises(ComputeError, match="changed while"):
            pl.scan_delta(table).filter(pl.col("a") == 1).collect()


@pytest.mark.write_disk
def test_scan_delta_table_refreshed_away_and_back_between_reads(
    tmp_path: Path,
) -> None:
    for partitioned in [False, True]:
        root = tmp_path / str(partitioned)
        options = {"partition_by": ["p"]} if partitioned else {}
        pl.DataFrame({"a": [1], "p": [1]}).write_delta(
            root, mode="append", delta_write_options=options
        )
        pl.DataFrame({"a": [3], "p": [3]}).write_delta(
            root, mode="overwrite", delta_write_options=options
        )
        table = DeltaTable(root, version=0)
        get_add_actions = table.get_add_actions

        def refreshed_add_actions(*args: Any, **kwargs: Any) -> Any:
            # The version is the same before and after, so only the file names of the
            # add actions tell that they belong to another snapshot.
            table.load_as_version(1)  # noqa: B023
            result = get_add_actions(*args, **kwargs)  # noqa: B023
            table.load_as_version(0)  # noqa: B023
            return result

        table.get_add_actions = refreshed_add_actions  # type: ignore[method-assign]
        with pytest.raises(ComputeError, match="not in file_uris\\(\\) order"):
            pl.scan_delta(table).filter(pl.col("a") == 1).collect()


def test_check_add_actions_order_compares_file_names() -> None:
    def check(paths: list[str], add_paths: list[str | None]) -> None:
        _check_add_actions_order(paths, pl.DataFrame({"path": add_paths}))

    # Folders and roots are not compared; the name may be encoded in either form.
    check(["/r/p=1/a b.parquet"], ["p=1/a%20b.parquet"])
    check(["s3://r/p=1/a%20b.parquet"], ["p=1/a b.parquet"])
    check(["/r/100%.parquet"], ["100%25.parquet"])
    check(["/r/a.parquet"], ["s3://other/r/a.parquet"])
    # Partition folders are compared in raw or decoded form; the root never is.
    check(["/Root #/p=a b/x.parquet"], ["p=a%20b/x.parquet"])
    check(["s3://r%20/p=a%20b/x.parquet"], ["p=a%20b/x.parquet"])
    check(["/r/Zé=New York/x.parquet"], ["Z%C3%A9=New%20York/x.parquet"])
    check(["/r/Zé=New York/x.parquet"], ["Zé=New York/x.parquet"])
    check(["/r/p=1/x.parquet", "/r/p=2/x.parquet"], ["p=1/x.parquet", "p=2/x.parquet"])
    check(["\\\\srv\\share\\t\\p=1\\a.parquet"], ["p=1/a.parquet"])
    check(["/r/p=1/a.parquet"], ["s3://other/r/p=1/a.parquet"])
    with pytest.raises(ComputeError, match="file_uris"):
        check(["/r/p=1/a.parquet"], ["s3://other/r/p=2/a.parquet"])
    with pytest.raises(ComputeError, match="file_uris"):
        check(
            ["/r/p=1/x.parquet", "/r/p=2/x.parquet"], ["p=2/x.parquet", "p=1/x.parquet"]
        )
    with pytest.raises(ComputeError, match="file_uris"):
        check(["\\\\srv\\share\\t\\p=1\\a.parquet"], ["p=2/a.parquet"])
    # Windows UNC file_uris() use backslashes.
    check(["\\\\srv\\share\\t\\a.parquet"], ["a.parquet"])
    # An encoded slash in the add path is a folder in file_uris().
    check(["/r/p=1/part-0.parquet"], ["p=1%2Fpart-0.parquet"])
    # A literal backslash in a POSIX name: both sides reduce to `b.parquet`.
    check(["/r/a\\b.parquet"], ["a%5Cb.parquet"])
    check(["/r/a\\b.parquet"], ["a\\b.parquet"])
    with pytest.raises(ComputeError, match="file_uris"):
        check(["/r/a.parquet", "/r/b.parquet"], ["b.parquet", "a.parquet"])
    with pytest.raises(ComputeError, match="file_uris"):
        check(["/r/a.parquet"], [None])
    with pytest.raises(ComputeError, match="file_uris"):
        check(["/r/a.parquet"], ["a.parquet", "b.parquet"])


def _delta_table_with_add_paths(
    root: Path, add_paths: list[str], *, partitioned: bool = False
) -> DeltaTable:
    """Write a table and rewrite its log to hold one add action per given path."""
    write_deltalake(
        root,
        pa.table({"a": [1], "p": [1]}),
        partition_by=["p"] if partitioned else None,
    )
    log = next((root / "_delta_log").glob("*.json"))
    lines: list[str] = []
    for line in log.read_text().splitlines():
        action = json.loads(line)
        if "add" in action:
            template = action["add"]
            lines.extend(
                json.dumps({"add": {**template, "path": add_path}})
                for add_path in add_paths
            )
        else:
            lines.append(line)
    log.write_text("\n".join(lines) + "\n")
    return DeltaTable(root)


@pytest.mark.write_disk
def test_scan_delta_add_paths_with_empty_segments(tmp_path: Path) -> None:
    from polars.io.delta._dataset import _deltalake_scan_input

    # deltalake builds file_uris() from object_store paths, which drop a leading and
    # trailing `/` and empty segments: tables with such add paths are readable.
    for partitioned in [False, True]:
        for template in ["/{n}", "//{n}", "{n}/", "sub//{n}", "/sub/{n}"]:
            root = tmp_path / f"{partitioned}{abs(hash(template))}"
            write_deltalake(
                root,
                pa.table({"a": [1, 2], "p": [1, 2]}),
                partition_by=["p"] if partitioned else None,
            )
            log = next((root / "_delta_log").glob("*.json"))
            lines = []
            for line in log.read_text().splitlines():
                action = json.loads(line)
                if "add" in action:
                    name = action["add"]["path"]
                    if template.startswith(("sub", "/sub")):
                        # Keep the file reachable under its new path.
                        new = template.format(n=name)
                        (root / new.strip("/")).parent.mkdir(
                            parents=True, exist_ok=True
                        )
                        (root / name).rename(root / new.strip("/"))
                    action["add"]["path"] = template.format(n=name)
                lines.append(json.dumps(action))
            log.write_text("\n".join(lines) + "\n")
            table = DeltaTable(root)
            scan_input = _deltalake_scan_input(
                table, table_uri=table.table_uri, load_statistics=True, verbose=False
            )
            assert scan_input.add_actions is not None
            assert scan_input.add_actions.height == len(table.file_uris())


@pytest.mark.write_disk
def test_check_add_actions_order_on_real_deltalake_pairs(tmp_path: Path) -> None:
    from urllib.parse import quote, unquote

    from polars.io.delta._dataset import _URL_PATH_SAFE

    def main_accepts(uri: str, add: str) -> bool:
        return uri.endswith(unquote(add))

    add_paths = [
        "a b.parquet",
        "a%20b.parquet",
        "a+b.parquet",
        "a%2Bb.parquet",
        "a%25b.parquet",
        "a#b.parquet",
        "a%23b.parquet",
        "a?b.parquet",
        "x\u00e9.parquet",
        "x%C3%A9.parquet",
        "p=x%2Fy/f.parquet",
        "p=x%5Cy/f.parquet",
        "p=__HIVE_DEFAULT_PARTITION__/f.parquet",
        "p=1/q=x y/f.parquet",
        "p=1/q=x%20y/f.parquet",
        "p=2/q=x y/f.parquet",
        "Z\u00e9=New York/f.parquet",
        "/p=1/f.parquet",
        "//p=2/f.parquet",
        "p=3//f.parquet",
        "p=4/f.parquet/",
    ]
    table = _delta_table_with_add_paths(tmp_path, add_paths)
    uris = table.file_uris()
    adds = pl.DataFrame(table.get_add_actions())["path"].to_list()
    assert len(uris) == len(adds) == len(add_paths)

    # Every pair main accepts is accepted (one call: any rejection raises).
    accepted = [(u, a) for u, a in zip(uris, adds, strict=True) if main_accepts(u, a)]
    assert len(accepted) >= 10
    _check_add_actions_order(
        [u for u, _ in accepted], pl.DataFrame({"path": [a for _, a in accepted]})
    )

    # Rows that main rejects but that pair correctly still pass (names with an
    # encoding that file_uris() renders differently): none may be a real mispairing.
    # A swap across partition folders that main rejects is rejected.
    def folder(path: str) -> list[str]:
        # `/` and `\` are both separators for the check (UNC URIs), so a swap
        # between `p=x%2Fy` and `p=x%5Cy` is not detectable.
        return [s for s in unquote(path).replace("\\", "/").split("/") if s][:-1]

    swaps = 0
    not_rejected = []
    for uri_a, add_a in accepted:
        for _, add_b in accepted:
            if folder(add_a) != folder(add_b) and not main_accepts(uri_a, add_b):
                swaps += 1
                try:
                    _check_add_actions_order([uri_a], pl.DataFrame({"path": [add_b]}))
                except ComputeError:
                    continue
                not_rejected.append((uri_a, add_b))
    assert swaps > 10
    assert not_rejected == [], not_rejected

    # Modelled S3 rendering (not deltalake's): Url::join leaves `%` and `+` raw and
    # encodes spaces and non-ASCII characters, so a name decodes once less than local.
    for folder_, name in [
        ("p=a b/", "x y+z.parquet"),
        ("Z\u00e9=N Y/", "100%.parquet"),
    ]:
        uri = "s3://bkt/t/" + quote(folder_ + name, safe=_URL_PATH_SAFE)
        for add in [folder_ + name, quote(folder_ + name, safe="/=")]:
            _check_add_actions_order([uri], pl.DataFrame({"path": [add]}))


@pytest.mark.write_disk
def test_scan_delta_add_actions_swapped_between_partitions(tmp_path: Path) -> None:
    from deltalake import Field, Schema, convert_to_deltalake
    from deltalake.schema import PrimitiveType

    # A converted table repeats the file name in every partition folder.
    for p in [1, 2]:
        (tmp_path / f"p={p}").mkdir()
        pl.DataFrame({"a": [p]}).write_parquet(tmp_path / f"p={p}" / "part-0.parquet")
    convert_to_deltalake(
        tmp_path,
        partition_by=Schema([Field("p", PrimitiveType("long"))]),
        partition_strategy="hive",
    )
    table = DeltaTable(tmp_path)
    assert len({Path(u).name for u in table.file_uris()}) == 1
    assert pl.scan_delta(table).filter(pl.col("a") == 1).collect().height == 1

    get_add_actions = table.get_add_actions

    def reordered_add_actions(*args: Any, **kwargs: Any) -> Any:
        return pl.DataFrame(get_add_actions(*args, **kwargs)).reverse().to_arrow()

    table.get_add_actions = reordered_add_actions  # type: ignore[method-assign]
    with pytest.raises(ComputeError, match="not in file_uris\\(\\) order"):
        pl.scan_delta(table).filter(pl.col("a") == 1).collect()


@pytest.mark.write_disk
def test_scan_delta_pyarrow_version_guard(tmp_path: Path) -> None:
    for a in [1, 2]:
        pl.DataFrame({"a": [a]}).write_delta(tmp_path, mode="append")
    table = DeltaTable(tmp_path, version=1)
    dataset = new_pl_delta_dataset(table)
    dataset.use_pyarrow = True
    _, version_key = dataset.to_dataset_scan()  # type: ignore[misc]
    assert version_key == "1"

    to_pyarrow_dataset = table.to_pyarrow_dataset

    def refreshing(*args: Any, **kwargs: Any) -> Any:
        table.load_as_version(0)
        return to_pyarrow_dataset(*args, **kwargs)

    table.to_pyarrow_dataset = refreshing  # type: ignore[method-assign]
    with pytest.raises(ComputeError, match="changed while"):
        dataset.to_dataset_scan()


@pytest.mark.write_disk
def test_scan_delta_version_key_is_the_scan_input_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for a in [1, 2]:
        pl.DataFrame({"a": [a]}).write_delta(tmp_path, mode="append")
    table = DeltaTable(tmp_path, version=0)
    dataset = new_pl_delta_dataset(table)
    dataset.version = None

    import polars.io.delta._dataset as dataset_module

    real = dataset_module._deltalake_scan_input

    def refreshing_scan_input(table: DeltaTable, **kwargs: Any) -> Any:
        # Refreshed after the upfront version read, before the scan input reads it.
        table.load_as_version(1)
        return real(table, **kwargs)

    monkeypatch.setattr(dataset_module, "_deltalake_scan_input", refreshing_scan_input)
    lf, version_key = dataset.to_dataset_scan()  # type: ignore[misc]
    assert version_key == "1"
    assert lf.collect().height == 2


@pytest.mark.write_disk
def test_scan_delta_schema_refreshed_between_reads(tmp_path: Path) -> None:
    pl.DataFrame({"a": [1], "b": [10]}).write_delta(tmp_path)
    pl.DataFrame({"a": [2], "c": ["x"]}).write_delta(
        tmp_path, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
    )
    table = DeltaTable(tmp_path, version=0)
    original_schema = table.schema

    def refreshing_schema() -> Any:
        result = original_schema()
        if sys._getframe(1).f_code.co_name == "_deltalake_scan_input":
            table.schema = original_schema  # type: ignore[method-assign]
            table.load_as_version(1)
        return result

    table.schema = refreshing_schema  # type: ignore[method-assign]
    # The files of version 1 must not be read with the schema of version 0.
    with pytest.raises(ComputeError, match="changed while"):
        pl.scan_delta(table).collect()


@pytest.mark.write_disk
def test_scan_delta_schema_refreshed_away_and_back_around_read(
    tmp_path: Path,
) -> None:
    pl.DataFrame({"a": [1], "b": [10]}).write_delta(tmp_path)
    pl.DataFrame({"a": [2], "c": ["x"]}).write_delta(
        tmp_path, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
    )
    table = DeltaTable(tmp_path, version=0)
    original_schema = table.schema
    calls = 0

    def schema_of_version_1() -> Any:
        nonlocal calls
        if sys._getframe(1).f_code.co_name != "_deltalake_scan_input":
            return original_schema()
        calls += 1
        if calls > 1:
            return original_schema()
        # Only the first read sees version 1; the version is 0 before and after.
        table.load_as_version(1)
        result = original_schema()
        table.load_as_version(0)
        return result

    table.schema = schema_of_version_1  # type: ignore[method-assign]
    with pytest.raises(ComputeError, match="changed while"):
        pl.scan_delta(table).collect()


@pytest.mark.write_disk
def test_scan_delta_duplicate_file_uris_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for a in [1, 2]:
        pl.DataFrame({"a": [a]}).write_delta(tmp_path, mode="append")
    table = DeltaTable(tmp_path)
    uris = table.file_uris()
    table.file_uris = lambda *_, **__: [uris[0], uris[0]]  # type: ignore[method-assign]
    with pytest.raises(ComputeError, match="same path"):
        pl.scan_delta(table).collect()


@pytest.mark.write_disk
def test_scan_delta_struct_fields_named_like_selectors(tmp_path: Path) -> None:
    # Field names are data: `^rare$` and `*` must not be read as a regex or wildcard
    # while the max statistics are widened.
    import pyarrow as pa
    from deltalake import write_deltalake

    dtype = pa.struct(
        [
            ("^rare$", pa.struct([("x", pa.int64()), ("y", pa.int64())])),
            ("*", pa.int64()),
            ("ordinary", pa.int64()),
        ]
    )
    values = pa.array([{"^rare$": {"x": 1, "y": 5}, "*": 3, "ordinary": 7}], type=dtype)
    write_deltalake(
        tmp_path / "t",
        pa.table({"s": values}),
        configuration={"delta.dataSkippingNumIndexedCols": "1"},
    )
    q = pl.scan_delta(tmp_path / "t").filter(pl.col("s").struct.field("ordinary") == 7)
    assert q.collect().height == 1


def test_widen_truncated_timestamp_max_keeps_field_names() -> None:
    names = ["^rare$", "*", "", "column_0", "ts"]
    dtype = pl.Struct(
        {
            n: pl.Datetime("us") if n == "ts" else pl.Struct({"^a$": pl.Int64})
            for n in names
        }
    )
    s = pl.Series("^s*$", [None], dtype=dtype)
    out = _widen_truncated_timestamp_max(s)
    assert out.name == "^s*$"
    assert out.dtype == dtype
    assert out.alias("_").is_null().to_list() == [True]
