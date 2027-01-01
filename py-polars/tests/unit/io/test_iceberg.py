# mypy: disable-error-code="attr-defined"
from __future__ import annotations

import contextlib
import copy
import gzip
import io
import itertools
import json
import math
import os
import pickle
import re
import struct
import subprocess
import sys
import uuid
import warnings
import zoneinfo
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal as D
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pydantic
import pyiceberg
import pyiceberg.exceptions
import pyiceberg.table
import pytest
from pyiceberg.expressions import literal
from pyiceberg.partitioning import (
    BucketTransform,
    DayTransform,
    HourTransform,
    IdentityTransform,
    MonthTransform,
    PartitionField,
    PartitionSpec,
    TruncateTransform,
    VoidTransform,
    YearTransform,
)
from pyiceberg.schema import Schema as IcebergSchema
from pyiceberg.table import StaticTable
from pyiceberg.table.sorting import NullOrder, SortDirection, SortField, SortOrder
from pyiceberg.types import (
    BinaryType,
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    FixedType,
    FloatType,
    IntegerType,
    ListType,
    LongType,
    MapType,
    NestedField,
    StringType,
    StructType,
    TimestampNanoType,
    TimestampType,
    TimestamptzType,
    TimeType,
    UUIDType,
)

import polars as pl
from polars._plr import PyLazyFrame
from polars._utils.various import parse_version
from polars._utils.wrap import wrap_ldf
from polars.io._expand_paths import _expand_paths
from polars.io.cloud._utils import NoPickleOption
from polars.io.cloud.credential_provider._builder import CredentialProviderBuilder
from polars.io.iceberg._dataset import (
    IcebergCatalogConfig,
    IcebergScanResolver,
    IcebergScanTableSerializer,
    IcebergTableWrap,
    _NativeIcebergScanData,
)
from polars.io.iceberg._sink import (
    _SINK_UUID_PROPERTY,
    IcebergSinkState,
    PlIcebergPathProviderConfig,
    _HandBack,
)
from polars.io.iceberg._utils import (
    _convert_predicate,
    _new_pyiceberg_scan,
    _normalize_windows_iceberg_file_uri,
    _to_ast,
    try_convert_pyarrow_predicate,
)
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.io.conftest import normalize_path_separator_pl
from tests.unit.io.test_scan_row_deletion import write_position_deletes  # noqa: F401


@pytest.fixture(autouse=True)
def _pyiceberg_planner(plmonkeypatch: PlMonkeyPatch) -> None:
    # Tests the PyIceberg planner, independent of whether `polars_iceberg` is installed
    # (`test_iceberg_plugin_suite.py` re-runs these tests with the plugin).
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pyiceberg.table.snapshots import Snapshot
    from pyiceberg.transforms import TimeTransform, Transform
    from pyiceberg.types import IcebergType

    from polars._typing import EngineType
    from tests.conftest import PlMonkeyPatch
    from tests.unit.io.test_scan_row_deletion import (
        WritePositionDeletes,
    )

    # Mypy does not understand the constructors and we can't construct the inputs
    # explicitly since they are abstract base classes.
    AlwaysFalse: Any
    AlwaysTrue: Any
    And: Any
    EqualTo: Any
    GreaterThan: Any
    GreaterThanOrEqual: Any
    In: Any
    IsNaN: Any
    IsNull: Any
    LessThan: Any
    LessThanOrEqual: Any
    Not: Any
    NotEqualTo: Any
    NotNaN: Any
    Or: Any
    Reference: Any
else:
    from pyiceberg.expressions import (
        AlwaysFalse,
        AlwaysTrue,
        And,
        EqualTo,
        GreaterThan,
        GreaterThanOrEqual,
        In,
        IsNaN,
        IsNull,
        LessThan,
        LessThanOrEqual,
        Not,
        NotEqualTo,
        NotNaN,
        Or,
        Reference,
    )


with warnings.catch_warnings():
    # Upstream issue at https://github.com/apache/iceberg-python/issues/2648.
    warnings.simplefilter("ignore", pydantic.warnings.PydanticDeprecatedSince212)
    # Upstream issue at https://github.com/apache/iceberg-python/issues/2849.
    warnings.simplefilter("ignore", DeprecationWarning)
    from pyiceberg.catalog.sql import SqlCatalog
    from pyiceberg.io.pyarrow import schema_to_pyarrow


@pytest.fixture(autouse=True)
def sqlcatalog_uses_null_pool_connections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # note: SqlCatalog is sqlite-backed, and pyiceberg builds its engine with
    # a SingletonThreadPool that can raise a ResourceWarning on test shutdown;
    # we ensure it uses a NullPool instead, resolving the connection "leak"
    import pyiceberg.catalog.sql as pyiceberg_sql
    from sqlalchemy.pool import NullPool

    tmp_path = tmp_path_factory.mktemp("iceberg_catalogs")
    original_create_engine = pyiceberg_sql.create_engine
    counter = itertools.count()

    def create_engine(url: str, **kwargs: Any) -> Any:
        if url == "sqlite:///:memory:":
            # need to use a file-backed catalog, otherwise NullPool connections
            # will be working with different in-memory databases on each call
            url = f"sqlite:///{tmp_path}/catalog_{next(counter)}.db"

        kwargs["poolclass"] = NullPool
        return original_create_engine(url, **kwargs)

    monkeypatch.setattr(pyiceberg_sql, "create_engine", create_engine)


def new_iceberg_scan_resolver(
    source: str | pyiceberg.table.Table,
) -> IcebergScanResolver:
    return IcebergScanResolver(
        table=IcebergTableWrap(
            table_=NoPickleOption(
                source if isinstance(source, pyiceberg.table.Table) else None
            ),
            table_descriptor_=source
            if not isinstance(source, pyiceberg.table.Table)
            else None,
            serializer=IcebergScanTableSerializer(),
            iceberg_storage_properties=None,
        ),
        snapshot_id=None,
        from_snapshot_id_exclusive=None,
        to_snapshot_id_inclusive=None,
        reader_override=None,
        use_metadata_statistics=True,
        fast_deletion_count=False,
        use_pyiceberg_filter=True,
    )


def scan_resolved_heavy(tbl: pyiceberg.table.Table) -> pl.LazyFrame:
    return wrap_ldf(
        PyLazyFrame.new_from_dataset_object(
            new_iceberg_scan_resolver(tbl), resolve_heavy_sources=4
        )
    )


def resolve_scan(
    tbl: pyiceberg.table.Table, **kwargs: Any
) -> tuple[pl.LazyFrame, dict[str, Any]]:
    """
    Resolve the scan as the engine does, returning it and its `unified_scan_args`.

    Unlike `_to_dataset_scan_impl()`, this uses the plugin planner when re-run by
    `test_iceberg_plugin_suite.py`.
    """
    resolved = new_iceberg_scan_resolver(tbl).to_dataset_scan(**kwargs)
    assert resolved is not None
    lf, _ = resolved

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="'json' serialization format")
        plan = json.loads(lf.serialize(format="json"))

    return lf, plan["Scan"]["unified_scan_args"]


def resolved_table_statistics(
    tbl: pyiceberg.table.Table, **kwargs: Any
) -> pl.DataFrame | None:
    """Min/max statistics passed to the resolved scan."""
    _, scan_args = resolve_scan(tbl, **kwargs)
    statistics = scan_args["table_statistics"]
    if statistics is None:
        return None
    frame, bounds = statistics
    # Iceberg bounds of non-string types are values of their file.
    assert bounds == "Tight"
    return pl.read_ipc_stream(bytes(frame))


def _upgrade_to_v3(metadata: dict[str, Any]) -> None:
    """Upgrade v2 table metadata to v3, which PyIceberg cannot write."""
    metadata.update({"format-version": 3, "next-row-id": 0})


def run_without_pyiceberg(code: str) -> None:
    """Run `code` in a new process that has no PyIceberg and PyArrow."""
    setup = """
import sys

sys.modules["pyiceberg"] = sys.modules["pyarrow"] = None
import polars as pl
"""
    subprocess.run([sys.executable, "-c", setup + code], check=True, timeout=120)


def new_iceberg_table(
    tmp_path: Path,
    *,
    schema: IcebergSchema,
    partition_spec: PartitionSpec | None = None,
    sort_order: SortOrder | None = None,
    name: str = "table",
    properties: dict[str, str] | None = None,
    catalog_properties: dict[str, str] | None = None,
) -> tuple[pyiceberg.table.Table, SqlCatalog]:
    # `catalog_properties` are passed to the tables' FileIO, as vended credentials.
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
        **(catalog_properties or {}),
    )
    namespace = uuid.uuid4().bytes.hex()
    catalog.create_namespace(namespace)

    create_table_kwargs: dict[str, Any] = {"properties": properties or {}}
    if partition_spec is not None:
        create_table_kwargs["partition_spec"] = partition_spec
    if sort_order is not None:
        create_table_kwargs["sort_order"] = sort_order

    return catalog.create_table(
        (namespace, name), schema, **create_table_kwargs
    ), catalog


def edited_iceberg_table(
    tbl: pyiceberg.table.Table,
    catalog: SqlCatalog,
    edit: Callable[[dict[str, Any]], None],
) -> pyiceberg.table.Table:
    """`tbl` with its metadata JSON changed by `edit`, as another engine may write it.

    PyIceberg after 0.12 refuses to create or commit some of these tables.
    """
    path = Path(tbl.metadata_location.removeprefix("file://"))
    metadata = json.loads(path.read_text())
    edit(metadata)
    edited = path.with_name(f"00001-{uuid.uuid4()}.metadata.json")
    edited.write_text(json.dumps(metadata))
    namespace, name = tbl.name()
    return catalog.register_table(
        (namespace, f"{name}_edited"), format_file_uri_iceberg(edited)
    )


def nested_field_by_path(
    field_path: list[str], field_ids: Iterator[int]
) -> NestedField:
    """Build a (possibly nested) `NestedField` wrapping a `LongType` leaf.

    E.g. `["mydict", "age"]` -> a `mydict` struct field containing `age`;
    `["a", "b", "c"]` -> `a` containing `b` containing `c`.
    """
    name = field_path[0]
    field_id = next(field_ids)
    if len(field_path) == 1:
        return NestedField(field_id, name, LongType())
    return NestedField(
        field_id,
        name,
        StructType(nested_field_by_path(field_path[1:], field_ids)),
        required=False,
    )


def nested_cell(field_path: list[str], value: Any) -> Any:
    """The row value for `field_path[0]`'s column matching `nested_field_by_path`."""
    if len(field_path) == 1:
        return value
    return {field_path[1]: nested_cell(field_path[1:], value)}


# PyIceberg on Windows uses `file://C:/` rather than `file:///C:/`.
def format_file_uri_iceberg(absolute_local_path: str | Path) -> str:
    absolute_local_path = str(absolute_local_path)

    if sys.platform == "win32":
        assert absolute_local_path[0].isalpha()
        assert absolute_local_path[1] == ":"
        p = absolute_local_path.replace("\\", "/")
        return f"file://{p}"

    assert absolute_local_path.startswith("/")
    return f"file://{absolute_local_path}"


@pytest.fixture
def iceberg_path(io_files_path: Path) -> str:
    # Iceberg requires absolute paths, so we'll symlink
    # the test table into /tmp/iceberg/t1/
    Path("/tmp/iceberg").mkdir(parents=True, exist_ok=True)
    current_path = Path(__file__).parent.resolve()

    with contextlib.suppress(FileExistsError):
        os.symlink(f"{current_path}/files/iceberg-table", "/tmp/iceberg/t1")  # noqa: PTH211

    iceberg_path = io_files_path / "iceberg-table" / "metadata" / "v2.metadata.json"
    return format_file_uri_iceberg(f"{iceberg_path.resolve()}")


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.filterwarnings(
    "ignore:No preferred file implementation for scheme*:UserWarning"
)
@pytest.mark.ci_only
class TestIcebergScanIO:
    """Test coverage for `iceberg` scan ops."""

    def test_scan_iceberg_plain(self, iceberg_path: str) -> None:
        q = pl.scan_iceberg(iceberg_path)
        assert len(q.collect()) == 3
        assert q.collect_schema() == {
            "id": pl.Int32,
            "str": pl.String,
            "ts": pl.Datetime(time_unit="us", time_zone=None),
        }

    def test_scan_iceberg_snapshot_id(self, iceberg_path: str) -> None:
        q = pl.scan_iceberg(iceberg_path, snapshot_id=7051579356916758811)
        assert len(q.collect()) == 3
        assert q.collect_schema() == {
            "id": pl.Int32,
            "str": pl.String,
            "ts": pl.Datetime(time_unit="us", time_zone=None),
        }

    def test_scan_iceberg_snapshot_id_not_found(self, iceberg_path: str) -> None:
        with pytest.raises(ValueError, match="snapshot ID not found"):
            pl.scan_iceberg(iceberg_path, snapshot_id=1234567890).collect()

    def test_scan_iceberg_filter_on_partition(self, iceberg_path: str) -> None:
        ts1 = datetime(2023, 3, 1, 18, 15)
        ts2 = datetime(2023, 3, 1, 19, 25)
        ts3 = datetime(2023, 3, 2, 22, 0)

        lf = pl.scan_iceberg(iceberg_path)

        res = lf.filter(pl.col("ts") >= ts2)
        assert len(res.collect()) == 2

        res = lf.filter(pl.col("ts") > ts2).select(pl.col("id"))
        assert res.collect().rows() == [(3,)]

        res = lf.filter(pl.col("ts") <= ts2).select("id", "ts")
        assert res.collect().rows(named=True) == [
            {"id": 1, "ts": ts1},
            {"id": 2, "ts": ts2},
        ]

        res = lf.filter(pl.col("ts") > ts3)
        assert len(res.collect()) == 0

        for constraint in (
            (pl.col("ts") == ts1) | (pl.col("ts") == ts3),
            pl.col("ts").is_in([ts1, ts3]),
        ):
            res = lf.filter(constraint).select("id")
            assert res.collect().rows() == [(1,), (3,)]

    def test_scan_iceberg_filter_on_column(self, iceberg_path: str) -> None:
        lf = pl.scan_iceberg(iceberg_path)
        res = lf.filter(pl.col("id") < 2)
        assert res.collect().rows() == [(1, "1", datetime(2023, 3, 1, 18, 15))]

        res = lf.filter(pl.col("id") == 2)
        assert res.collect().rows() == [(2, "2", datetime(2023, 3, 1, 19, 25))]

        res = lf.filter(pl.col("id").is_in([1, 3]))
        assert res.collect().rows() == [
            (1, "1", datetime(2023, 3, 1, 18, 15)),
            (3, "3", datetime(2023, 3, 2, 22, 0)),
        ]

        res = lf.filter(pl.col("id") != 2)
        assert res.collect().rows() == [
            (1, "1", datetime(2023, 3, 1, 18, 15)),
            (3, "3", datetime(2023, 3, 2, 22, 0)),
        ]

    def test_scan_iceberg_filter_starts_with(self, tmp_path: Path) -> None:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "s", StringType()))
        )
        pl.DataFrame({"s": ["apple", "banana", "berry"]}).write_iceberg(
            tbl, mode="append"
        )

        res = pl.scan_iceberg(tbl).filter(pl.col("s").str.starts_with("be"))
        assert res.collect()["s"].to_list() == ["berry"]

    def test_scan_iceberg_filter_is_nan(
        self,
        tmp_path: Path,
        plmonkeypatch: PlMonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        schema = IcebergSchema(NestedField(1, "value", DoubleType(), required=False))
        tbl, _ = new_iceberg_table(tmp_path, schema=schema)
        data = pl.DataFrame({"value": [None, 1.0, float("nan"), 2.0]})
        data.write_iceberg(tbl, mode="append")
        plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

        capfd.readouterr()
        res = pl.scan_iceberg(tbl).filter(pl.col("value").is_nan())
        [(value,)] = res.collect().rows()
        assert math.isnan(value)
        assert f"iceberg_table_filter = {IsNaN('value')!r}" in capfd.readouterr().err

        res = pl.scan_iceberg(tbl).filter(pl.col("value").is_not_nan())
        assert res.collect()["value"].to_list() == [1.0, 2.0]
        assert (
            f"iceberg_table_filter = {Not(IsNaN('value'))!r}" in capfd.readouterr().err
        )

    @pytest.mark.parametrize(
        "field_path",
        [
            ["mydict", "age"],
            ["a", "b", "c"],  # `struct_field_path` recurses - depth 2+.
        ],
    )
    def test_scan_iceberg_filter_struct_field(
        self, tmp_path: Path, field_path: list[str]
    ) -> None:
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "id", LongType()),
                nested_field_by_path(field_path, itertools.count(2)),
            ),
        )
        pl.DataFrame(
            {
                "id": [1, 2, 3],
                field_path[0]: [
                    nested_cell(field_path, 17),
                    nested_cell(field_path, 42),
                    None,
                ],
            }
        ).write_iceberg(tbl, mode="append")

        expr = pl.col(field_path[0])
        for name in field_path[1:]:
            expr = expr.struct.field(name)

        res = pl.scan_iceberg(tbl).filter(expr == 17).select("id")
        assert res.collect().rows() == [(1,)]

        res = pl.scan_iceberg(tbl).filter(expr.is_null()).select("id")
        assert res.collect().rows() == [(3,)]

    def test_scan_iceberg_filter_null_struct_with_required_child(
        self, tmp_path: Path
    ) -> None:
        # Null struct, required child: PyIceberg's BoundIsNull would wrongly
        # prune this, so we must decline to push it down.
        catalog = SqlCatalog(
            "default",
            uri="sqlite:///:memory:",
            warehouse=format_file_uri_iceberg(tmp_path),
        )
        catalog.create_namespace("ns")

        dtype = pa.struct([pa.field("x", pa.int64(), nullable=False)])
        data = pa.table({"s": pa.array([None], type=dtype)})
        tbl = catalog.create_table("ns.t", schema=data.schema)
        tbl.append(data)

        q = pl.scan_iceberg(tbl).filter(pl.col("s").struct.field("x").is_null())
        expected = [(None,)]

        assert q.collect().rows() == expected
        assert (
            q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).rows()
            == expected
        )

    def test_scan_iceberg_filter_struct_field_unsanitizable_name(
        self,
        tmp_path: Path,
        plmonkeypatch: PlMonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        # Unsafe name must not be pushed down.
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "id", LongType()),
                NestedField(
                    2,
                    "mydict",
                    StructType(NestedField(3, "a!", LongType())),
                    required=False,
                ),
            ),
        )
        plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

        capfd.readouterr()
        pl.scan_iceberg(tbl).filter(pl.col("mydict").struct.field("a!") == 17).select(
            "id"
        ).explain()
        log = capfd.readouterr().err
        assert "pyarrow_predicate = None" in log
        assert "iceberg_table_filter = None" in log

    @pytest.mark.parametrize("method", ["is_nan", "is_not_nan"])
    def test_scan_iceberg_nan_decimal_rejected(
        self, tmp_path: Path, method: str
    ) -> None:
        # `is_nan`/`is_not_nan` on a Decimal column must raise, same as every
        # other Polars path - not be silently dropped by predicate pushdown.
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(NestedField(1, "value", DecimalType(10, 1))),
        )
        pl.DataFrame(
            {"value": [D("1.0"), D("2.0")]}, schema={"value": pl.Decimal(10, 1)}
        ).write_iceberg(tbl, mode="append")

        predicate = getattr(pl.col("value"), method)()
        with pytest.raises(
            pl.exceptions.InvalidOperationError,
            match=rf"`{method}` operation not supported for dtype `decimal",
        ):
            pl.scan_iceberg(tbl).filter(predicate).collect()

    def test_scan_iceberg_filter_starts_with_non_literal_prefix(
        self, tmp_path: Path
    ) -> None:
        # A column (not a literal) prefix cannot be pushed down; Polars must
        # still filter correctly afterwards.
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "s", StringType()),
                NestedField(2, "prefix", StringType()),
            ),
        )
        pl.DataFrame(
            {"s": ["apple", "banana", "berry"], "prefix": ["x", "b", "be"]}
        ).write_iceberg(tbl, mode="append")

        res = pl.scan_iceberg(tbl).filter(pl.col("s").str.starts_with(pl.col("prefix")))
        assert res.collect()["s"].to_list() == ["banana", "berry"]

    def test_scan_iceberg_filter_starts_with_null_prefix(self, tmp_path: Path) -> None:
        # A `None` prefix has no fixed value to push down; the row-wise
        # comparison (always null/false) must still be applied by Polars.
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "s", StringType()))
        )
        pl.DataFrame({"s": ["apple", "banana"]}).write_iceberg(tbl, mode="append")

        res = pl.scan_iceberg(tbl).filter(
            pl.col("s").str.starts_with(pl.lit(None, dtype=pl.String))
        )
        assert res.collect()["s"].to_list() == []

    def test_scan_iceberg_noteq_null_and_nan(self, tmp_path: Path) -> None:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "value", DoubleType()))
        )
        pl.DataFrame({"value": [1.0, None, float("nan")]}).write_iceberg(
            tbl, mode="append"
        )

        [(value,)] = (
            pl.scan_iceberg(tbl.metadata_location)
            .filter(pl.col("value") != 1.0)
            .collect()
            .rows()
        )
        assert math.isnan(value)

    def test_scan_iceberg_filter_is_in_empty(self, tmp_path: Path) -> None:
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "my_column", LongType(), required=False)
            ),
        )

        tbl.append(
            pa.table(
                {"my_column": [1, 2, 3, 4, 5]},
                schema=pa.schema([("my_column", pa.int64())]),
            )
        )

        result = pl.scan_iceberg(tbl).filter(pl.col("my_column").is_in([])).collect()

        assert result.is_empty()
        assert result.schema == {"my_column": pl.Int64}


@pytest.mark.ci_only
class TestIcebergExpressions:
    """Test coverage for `iceberg` expressions comprehension."""

    def test_is_null_expression(self) -> None:
        expr = _to_ast("(pa.compute.field('id')).is_null()")
        assert _convert_predicate(expr) == IsNull("id")

    def test_is_not_null_expression(self) -> None:
        expr = _to_ast("~(pa.compute.field('id')).is_null()")
        assert _convert_predicate(expr) == Not(IsNull("id"))

    def test_isin_expression(self) -> None:
        expr = _to_ast("(pa.compute.field('id')).isin([1,2,3])")
        assert _convert_predicate(expr) == In(
            "id", {literal(1), literal(2), literal(3)}
        )

    def test_parse_combined_expression(self) -> None:
        expr = _to_ast(
            "(((pa.compute.field('str') == '2') & (pa.compute.field('id') > 10)) | (pa.compute.field('id')).isin([1,2,3]))"
        )
        assert _convert_predicate(expr) == Or(
            left=And(
                left=EqualTo(term=Reference(name="str"), literal=literal("2")),
                right=GreaterThan(term="id", literal=literal(10)),
            ),
            right=In("id", {literal(1), literal(2), literal(3)}),
        )

    def test_parse_gt(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') > '2023-08-08')")
        assert _convert_predicate(expr) == GreaterThan("ts", "2023-08-08")

    def test_parse_gteq(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') >= '2023-08-08')")
        assert _convert_predicate(expr) == GreaterThanOrEqual("ts", "2023-08-08")

    def test_parse_eq(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') == '2023-08-08')")
        assert _convert_predicate(expr) == EqualTo("ts", "2023-08-08")

    def test_parse_noteq(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') != '2023-08-08')")
        assert _convert_predicate(expr) == NotEqualTo("ts", "2023-08-08")

        assert try_convert_pyarrow_predicate(
            "(pa.compute.field('ts') != '2023-08-08')"
        ) == NotEqualTo("ts", "2023-08-08")

    def test_parse_ne_missing(self) -> None:
        expr = try_convert_pyarrow_predicate(
            "((pa.compute.field('ts') != '2023-08-08') | (pa.compute.field('ts')).is_null())"
        )
        assert expr == Or(NotEqualTo("ts", "2023-08-08"), IsNull("ts"))

    def test_parse_lt(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') < '2023-08-08')")
        assert _convert_predicate(expr) == LessThan("ts", "2023-08-08")

    def test_parse_lteq(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') <= '2023-08-08')")
        assert _convert_predicate(expr) == LessThanOrEqual("ts", "2023-08-08")

    def test_parse_negative_literal(self) -> None:
        expr = _to_ast("(pa.compute.field('id') > -5)")
        assert _convert_predicate(expr) == GreaterThan("id", -5)

        expr = _to_ast("(pa.compute.field('id')).isin([-1,2])")
        assert _convert_predicate(expr) == In("id", {literal(-1), literal(2)})

        expr = _to_ast("(pa.compute.field('ts') < to_py_datetime(-123,'us'))")
        assert _convert_predicate(expr) == LessThan("ts", "1969-12-31T23:59:59.999877")

    def test_compare_boolean(self) -> None:
        expr = _to_ast("(pa.compute.field('ts') == pa.compute.scalar(True))")
        assert _convert_predicate(expr) == EqualTo("ts", True)

        expr = _to_ast("(pa.compute.field('ts') == pa.compute.scalar(False))")
        assert _convert_predicate(expr) == EqualTo("ts", False)

    def test_bare_boolean_field(self) -> None:
        expr = try_convert_pyarrow_predicate("pa.compute.field('is_active')")
        assert expr == EqualTo("is_active", True)

    def test_bare_boolean_field_negated(self) -> None:
        expr = try_convert_pyarrow_predicate("~pa.compute.field('is_active')")
        assert expr == Not(EqualTo("is_active", True))

    def test_scalar_false_expression(self) -> None:
        expr = try_convert_pyarrow_predicate("pa.compute.scalar(False)")
        assert expr == AlwaysFalse()

    def test_scalar_true_expression(self) -> None:
        expr = try_convert_pyarrow_predicate("pa.compute.scalar(True)")
        assert expr == AlwaysTrue()

    def test_unconvertible_conjunct_is_dropped(self) -> None:
        # PyIceberg has no arithmetic, but dropping that conjunct only widens the
        # filter - the engine re-applies the full predicate after the scan.
        expr = try_convert_pyarrow_predicate(
            "((pa.compute.field('id') > 10) & ((pa.compute.field('id') * 2) > 4))"
        )
        assert expr == GreaterThan("id", 10)

        expr = try_convert_pyarrow_predicate(
            "(((pa.compute.field('id') * 2) > 4) & (pa.compute.field('id') > 10) "
            "& (pa.compute.field('id')).isin([1,2,3]))"
        )
        assert expr == And(
            GreaterThan("id", 10), In("id", {literal(1), literal(2), literal(3)})
        )

    def test_fully_unconvertible_predicate(self) -> None:
        expr = try_convert_pyarrow_predicate("((pa.compute.field('id') * 2) > 4)")
        assert expr is None

    def test_unparsable_predicate(self) -> None:
        # Not valid Python at all - nothing to convert.
        expr = try_convert_pyarrow_predicate("pa.compute.field('id') >")
        assert expr is None

    def test_convert_nested_struct_field_predicate(self) -> None:
        expr = try_convert_pyarrow_predicate(
            "(pa.compute.field('mydict', 'age') == 17)"
        )
        assert expr == EqualTo("mydict.age", 17)

        expr = try_convert_pyarrow_predicate(
            "(pa.compute.field('mydict', 'age')).is_null()"
        )
        assert expr == IsNull("mydict.age")

    def test_unconvertible_disjunct_is_not_dropped(self) -> None:
        # Unlike a conjunct, dropping one side of an `|` would narrow the filter.
        expr = try_convert_pyarrow_predicate(
            "((pa.compute.field('id') > 10) | ((pa.compute.field('id') * 2) > 4))"
        )
        assert expr is None


@pytest.mark.parametrize(
    ("predicate", "expected_factory"),
    [
        ("(pa.compute.field('value') == NaN)", lambda: IsNaN("value")),
        ("(pa.compute.field('value') != NaN)", lambda: NotNaN("value")),
        (
            "((pa.compute.field('value') != NaN) | "
            "(pa.compute.field('value')).is_null())",
            lambda: Or(NotNaN("value"), IsNull("value")),
        ),
        ("~(pa.compute.field('value') != NaN)", lambda: Not(NotNaN("value"))),
        ("(pa.compute.field('value') > NaN)", lambda: None),
        ("(pa.compute.field('value') <= NaN)", lambda: None),
        (
            "(pa.compute.field('value') == 'NaN')",
            lambda: EqualTo("value", "NaN"),
        ),
        ("(pa.compute.field('value')).is_nan()", lambda: IsNaN("value")),
        ("~(pa.compute.field('value')).is_nan()", lambda: Not(IsNaN("value"))),
    ],
)
def test_convert_nan_predicate(
    predicate: str, expected_factory: Callable[[], Any]
) -> None:
    assert try_convert_pyarrow_predicate(predicate) == expected_factory()


@dataclass(kw_only=True)
class _TableDataAllTypes:
    iceberg_schema: IcebergSchema
    arrow_schema: pa.Schema
    arrow_table: pa.Table
    polars_df: pl.DataFrame

    @staticmethod
    def new(*, exclude_uuid: bool = False) -> _TableDataAllTypes:
        include_decimal_and_fixed = parse_version(pyiceberg.__version__) >= (0, 10, 0)
        next_field_id = partial(next, itertools.count(1))

        iceberg_schema = IcebergSchema(
            NestedField(next_field_id(), "height_provider", IntegerType()),
            NestedField(next_field_id(), "BooleanType", BooleanType()),
            NestedField(next_field_id(), "IntegerType", IntegerType()),
            NestedField(next_field_id(), "LongType", LongType()),
            NestedField(next_field_id(), "FloatType", FloatType()),
            NestedField(next_field_id(), "DoubleType", DoubleType()),
            NestedField(next_field_id(), "DateType", DateType()),
            NestedField(next_field_id(), "TimeType", TimeType()),
            NestedField(next_field_id(), "TimestampType", TimestampType()),
            NestedField(next_field_id(), "TimestamptzType", TimestamptzType()),
            NestedField(next_field_id(), "StringType", StringType()),
            NestedField(next_field_id(), "BinaryType", BinaryType()),
            *(
                [
                    NestedField(next_field_id(), "DecimalType", DecimalType(18, 2)),
                    NestedField(next_field_id(), "FixedType", FixedType(1)),
                ]
                if include_decimal_and_fixed
                else []
            ),
            *(
                [NestedField(next_field_id(), "UUIDType", UUIDType())]
                if not exclude_uuid
                else []
            ),
        )

        arrow_table = pa.Table.from_pydict(
            {
                "height_provider": [1],
                "BooleanType": [True],
                "IntegerType": [1],
                "LongType": [1],
                "FloatType": [1.0],
                "DoubleType": [1.0],
                "DateType": [date(2025, 1, 1)],
                "TimeType": [time(11, 30)],
                "TimestampType": [datetime(2025, 1, 1)],
                "TimestamptzType": [datetime(2025, 1, 1)],
                "StringType": ["A"],
                "BinaryType": [b"A"],
                **(
                    {"DecimalType": [D("1.0")], "FixedType": [b"A"]}
                    if include_decimal_and_fixed
                    else {}
                ),
                **({"UUIDType": [b"0000111100001111"]} if not exclude_uuid else {}),
            },
            schema=schema_to_pyarrow(iceberg_schema, include_field_ids=False),
        )

        polars_df = pl.DataFrame(
            [
                pl.Series('height_provider', [1], dtype=pl.Int32),
                pl.Series('BooleanType', [True], dtype=pl.Boolean),
                pl.Series('IntegerType', [1], dtype=pl.Int32),
                pl.Series('LongType', [1], dtype=pl.Int64),
                pl.Series('FloatType', [1.0], dtype=pl.Float32),
                pl.Series('DoubleType', [1.0], dtype=pl.Float64),
                pl.Series('DateType', [date(2025, 1, 1)], dtype=pl.Date),
                pl.Series('TimeType', [time(11, 30)], dtype=pl.Time),
                pl.Series('TimestampType', [datetime(2025, 1, 1, 0, 0)], dtype=pl.Datetime(time_unit='us', time_zone=None)),
                pl.Series('TimestamptzType', [datetime(2025, 1, 1, 0, 0, tzinfo=zoneinfo.ZoneInfo(key='UTC'))], dtype=pl.Datetime(time_unit='us', time_zone='UTC')),
                pl.Series('StringType', ['A'], dtype=pl.String),
                pl.Series('BinaryType', [b'A'], dtype=pl.Binary),
                *(
                    [
                        pl.Series('DecimalType', [D('1.00')], dtype=pl.Decimal(precision=18, scale=2)),
                        pl.Series('FixedType', [b'A'], dtype=pl.Binary),
                    ]
                    if include_decimal_and_fixed
                    else []
                ),
                *(
                    [pl.Series('UUIDType', [b"0000111100001111"], dtype=pl.Binary)]
                    if not exclude_uuid
                    else []
                )
            ]
        )  # fmt: skip

        arrow_schema = schema_to_pyarrow(iceberg_schema)

        return _TableDataAllTypes(
            iceberg_schema=iceberg_schema,
            arrow_schema=arrow_schema,
            arrow_table=arrow_table,
            polars_df=polars_df,
        )


@pytest.mark.write_disk
def test_iceberg_sink_parquet_arrow_schema_roundtrip_all_iceberg_types(
    tmp_path: Path,
) -> None:
    table_data = _TableDataAllTypes.new()
    iceberg_schema = table_data.iceberg_schema

    tbl, _ = new_iceberg_table(tmp_path, schema=iceberg_schema)

    data_file_path = str(tmp_path / "data.parquet")

    table_data.polars_df.lazy().sink_parquet(
        data_file_path,
        arrow_schema=table_data.arrow_schema,
    )

    tbl.add_files(
        [format_file_uri_iceberg(data_file_path)], check_duplicate_files=False
    )

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), table_data.polars_df)
    assert_frame_equal(pl.DataFrame(tbl.scan().to_arrow()), table_data.polars_df)


@pytest.mark.write_disk
def test_sink_iceberg_all_types(tmp_path: Path) -> None:
    table_data = _TableDataAllTypes.new()

    tbl, _ = new_iceberg_table(tmp_path, schema=table_data.iceberg_schema)

    original_md_path = tbl.metadata_location

    new_md_path = table_data.polars_df.lazy().sink_iceberg(tbl, mode="append").item()
    assert tbl.metadata_location != original_md_path
    assert new_md_path == tbl.metadata_location

    table_data.polars_df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(),
        pl.concat(2 * [table_data.polars_df]),
    )

    table_data.polars_df.lazy().sink_iceberg(tbl, mode="overwrite")

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(),
        table_data.polars_df,
    )


def _scan_sorted(tbl: pyiceberg.table.Table) -> pl.DataFrame:
    tbl.refresh()
    return pl.scan_iceberg(tbl).collect().sort(pl.all(), nulls_last=True)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "overwrite_filter",
    [
        "a != 2",
        pyiceberg.expressions.NotEqualTo("a", 2),  # type: ignore[call-arg, arg-type]
        pl.col("a") != 2,
    ],
)
def test_sink_iceberg_overwrite_filter(tmp_path: Path, overwrite_filter: Any) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "s", StringType())
        ),
    )
    pl.DataFrame({"a": [1, 2, None], "s": ["x", "y", "z"]}).lazy().sink_iceberg(
        tbl, mode="append"
    )
    snapshot_count = len(tbl.metadata.snapshots)

    pl.DataFrame({"a": [5], "s": ["new"]}).lazy().sink_iceberg(
        tbl, mode="overwrite", overwrite_filter=overwrite_filter
    )

    # Null does not match `a != 2`, same as a Polars filter.
    assert_frame_equal(
        _scan_sorted(tbl),
        pl.DataFrame({"a": [2, 5, None], "s": ["y", "new", "z"]}),
    )
    # The delete and the append are one snapshot.
    new_snapshots = tbl.metadata.snapshots[snapshot_count:]
    assert [s.summary.operation.value for s in new_snapshots] == ["overwrite"]  # type: ignore[union-attr]
    assert tbl.metadata.snapshot_log[-1].snapshot_id == new_snapshots[-1].snapshot_id


def _one_file_table(tmp_path: Path) -> tuple[pyiceberg.table.Table, str]:
    """A table of one data file with rows k = 1, 2, 3, and its path."""
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
    )
    pl.LazyFrame({"k": [1, 2, 3], "v": ["a", "b", "c"]}).sink_iceberg(
        tbl, mode="append"
    )
    return tbl, next(iter(tbl.scan().plan_files())).file.file_path


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_filter_keeps_deleted_rows_30616(tmp_path: Path) -> None:
    tbl, path = _one_file_table(tmp_path)
    # bounds of the deleted row (k = 2) that the filter cannot match
    k = struct.pack("<q", 2)
    tbl = _add_position_deletes(tbl, {path: [1]}, row_bounds={1: (k, k)})

    pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter=pl.col("k") == 1
    )

    # k = 2, deleted earlier, stays deleted in the rewritten file
    assert _scan_sorted(tbl).rows() == [(3, "c"), (9, "z")]


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("rows_per_file", "overwrite_filter", "deleted"),
    [
        (rows_per_file, overwrite_filter, deleted)
        for rows_per_file in [6, 1]
        for overwrite_filter, deleted in [
            ("a != 1", [3, 6]),
            ("a = 1 or b = 2", [1, 2, 4]),
            ("not (a = 1 and b = 5)", [3, 4, 6]),
            ("s not like 'ab%'", [2]),
            ("x > 1", [1, 6]),
            ("x < 1", [2, 3]),
            ("x not in (1.0, 2.0)", [1, 2, 3, 6]),
            ("f = 0.1", [1, 2, 5]),
        ]
    ]
    # A single overwrite with a dropped, unchanged, and rewritten file.
    + [(2, "f = 0.1", [1, 2, 5])],
)
def test_sink_iceberg_overwrite_filter_string_rows(
    tmp_path: Path, overwrite_filter: str, deleted: list[int], rows_per_file: int
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "a", LongType()),
            NestedField(3, "b", LongType()),
            NestedField(4, "x", DoubleType()),
            NestedField(5, "s", StringType()),
            NestedField(6, "f", FloatType()),
        ),
    )
    nan = float("nan")
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "a": [1, 1, 7, None, None, 2],
            "b": [None, 5, 7, 2, None, None],
            "x": [nan, 0.2, 0.5, None, 1.0, nan],
            "s": ["abc", "x", None, "ab", None, None],
            "f": [0.1, 0.1, 0.3, None, 0.1, 2.5],
        },
        schema_overrides={"f": pl.Float32},
    )
    for part in df.iter_slices(rows_per_file):
        part.lazy().sink_iceberg(tbl, mode="append")

    pl.LazyFrame(schema=df.schema).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter=overwrite_filter
    )

    # the rows for which the filter is true, NaN ordered above every number and a
    # float literal compared as float32
    assert _scan_sorted(tbl)["id"].to_list() == [
        i for i in range(1, 7) if i not in deleted
    ]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("kwargs", "keys", "operations"),
    [
        ({}, ["a"], ["overwrite"]),
        ({"overwrite_filter": "p = 'a'"}, ["a"], ["overwrite"]),
        ({"partition_overwrite": "dynamic"}, ["a"], ["overwrite"]),
        ({}, [], ["delete"]),
        ({"partition_overwrite": "dynamic"}, [], []),
    ],
)
def test_sink_iceberg_overwrite_snapshots(
    tmp_path: Path, kwargs: dict[str, Any], keys: list[str], operations: list[str]
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    pl.LazyFrame({"k": [1, 2], "p": ["a", "b"]}).sink_iceberg(tbl, mode="append")
    snapshot_count = len(tbl.metadata.snapshots)

    pl.LazyFrame(
        {"k": [9] * len(keys), "p": keys}, schema={"k": pl.Int64, "p": pl.String}
    ).sink_iceberg(tbl, mode="overwrite", **kwargs)

    # one snapshot, labelled by what it does
    tbl.refresh()
    new_snapshots = tbl.metadata.snapshots[snapshot_count:]
    assert [s.summary.operation.value for s in new_snapshots] == operations  # type: ignore[union-attr]


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_rejected_removes_rewritten_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polars.io.iceberg._sink import IcebergSinkState

    tbl, path = _one_file_table(tmp_path)
    rewritten: list[str] = []
    write_survivors = IcebergSinkState._write_survivors

    def write_survivors_then_delete(*args: Any) -> Any:
        files, sort_order_id = write_survivors(*args)
        rewritten.extend(p for p, *_ in files)
        # another writer deletes a row of the file being rewritten meanwhile
        _add_position_deletes(tbl.catalog.load_table(tbl.name()), {path: [2]})
        return files, sort_order_id

    monkeypatch.setattr(
        IcebergSinkState, "_write_survivors", write_survivors_then_delete
    )
    with pytest.raises(pyiceberg.exceptions.ValidationException):
        pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(
            tbl, mode="overwrite", overwrite_filter=pl.col("k") == 1
        )

    assert rewritten
    assert not any(Path(p.removeprefix("file://")).exists() for p in rewritten)
    assert _scan_sorted(tbl).rows() == [(1, "a"), (2, "b")]


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_whole_files_from_metadata(tmp_path: Path) -> None:
    tbl, path = _one_file_table(tmp_path)
    # A delete file the native reader refuses.
    tbl = _add_position_deletes(tbl, {path: [-1]})

    pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter="k >= 1"
    )

    # the statistics show that every row matches: the file is dropped unread
    assert _scan_sorted(tbl).rows() == [(9, "z")]


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_empty_input_schema(tmp_path: Path) -> None:
    tbl, _ = _one_file_table(tmp_path)
    snapshot_count = len(tbl.metadata.snapshots)

    pl.LazyFrame(schema={"k": pl.Int64, "v": pl.String, "w": pl.Int64}).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter="k = 7", schema_mode="merge"
    )

    # the schema is merged, also with no rows to write or delete
    assert _scan_sorted(tbl).rows() == [(1, "a", None), (2, "b", None), (3, "c", None)]
    new_snapshots = tbl.metadata.snapshots[snapshot_count:]
    assert [s.summary.operation.value for s in new_snapshots] == ["overwrite"]  # type: ignore[union-attr]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("predicate", "kept"),
    [
        (pyiceberg.expressions.EqualTo, [1.0]),
        (pyiceberg.expressions.NotEqualTo, [float("inf")]),
    ],
)
def test_sink_iceberg_overwrite_filter_float_infinity(
    tmp_path: Path, predicate: Any, kept: list[float]
) -> None:
    from pyiceberg.expressions.literals import FloatLiteral

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "f", FloatType()))
    )
    df = pl.DataFrame({"f": [float("inf"), 1.0]}, schema={"f": pl.Float32})
    df.lazy().sink_iceberg(tbl, mode="append")

    pl.LazyFrame(schema=df.schema).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter=predicate("f", FloatLiteral(math.inf))
    )

    # a typed float literal of infinity, kept as one
    assert _scan_sorted(tbl)["f"].to_list() == kept


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_filter_required_column_added(tmp_path: Path) -> None:
    tbl, _ = _one_file_table(tmp_path)
    with tbl.update_schema(allow_incompatible_changes=True) as update:
        update.add_column("r", LongType(), required=True)

    pl.LazyFrame(schema={"k": pl.Int64, "v": pl.String, "r": pl.Int64}).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter="r is not null"
    )

    # the older file holds nulls for `r`, though `r` is required
    assert _scan_sorted(tbl).height == 3


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_filter_double_partition(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "x", DoubleType()), NestedField(2, "k", LongType())
        ),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "x")),
    )
    pl.LazyFrame({"x": [0.1, 0.2], "k": [1, 2]}).sink_iceberg(tbl, mode="append")

    pl.LazyFrame(schema={"x": pl.Float64, "k": pl.Int64}).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter="x = 0.1"
    )

    # PyIceberg reads double partition values as float32: no pruning by them
    assert _scan_sorted(tbl)["k"].to_list() == [2]


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_rewrite_sort_order(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
        sort_order=SortOrder(SortField(source_id=1, transform=IdentityTransform())),
    )
    pl.LazyFrame({"k": [3, 1, 2], "v": ["c", "a", "b"]}).sink_iceberg(
        tbl, mode="append"
    )

    pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(
        tbl, mode="overwrite", overwrite_filter=pl.col("k") == 1
    )

    # the rewritten file is sorted and recorded so
    tbl.refresh()
    order_id = tbl.sort_order().order_id
    assert {t.file.sort_order_id for t in tbl.scan().plan_files()} == {order_id}


@pytest.mark.write_disk
def test_iceberg_overwrite_and_delete_v3_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = _one_file_table(tmp_path)
    files = set(tmp_path.rglob("*.parquet"))
    # PyIceberg can't write a v3 table yet
    monkeypatch.setattr(
        pyiceberg.table.Table, "format_version", property(lambda self: 3)
    )

    with pytest.raises(NotImplementedError, match="Iceberg v3 table"):
        pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(tbl, mode="overwrite")
    with pytest.raises(NotImplementedError, match="Iceberg v3 table"):
        pl.delete_iceberg(tbl, pl.col("k") == 1)
    # refused before writing data
    assert set(tmp_path.rglob("*.parquet")) == files


def _overwrite_filter_table(
    tmp_path: Path,
) -> tuple[pyiceberg.table.Table, pl.DataFrame]:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "s", StringType()),
            NestedField(3, "d", DateType()),
            NestedField(4, "f", DoubleType()),
            NestedField(5, "t", TimestampType()),
            NestedField(6, "tz", TimestamptzType()),
            NestedField(7, "n", StructType(NestedField(8, "x", LongType()))),
        ),
    )
    t1, t2 = datetime(2026, 10, 1, 1, 2, 3, 456789), datetime(2026, 10, 2)
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, None, 1, 4],
            "s": ["x", "y", None, "xz", "y", "x"],
            "d": [date(2026, 10, 1), None, date(2026, 10, 2)] * 2,
            "f": [1.0, float("nan"), None, 2.0, 3.0, 4.0],
            "t": [t1, t2, None] * 2,
            "tz": pl.Series([t1, None, t2] * 2).dt.replace_time_zone("UTC"),
            "n": [{"x": 1}, None, {"x": None}] * 2,
        }
    )
    # Multiple files, so that both whole-file deletes and rewrites happen.
    for i in range(0, df.height, 2):
        df.slice(i, 2).lazy().sink_iceberg(tbl, mode="append")
    return tbl, df


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("a") == 1,
        pl.col("a") != 1,
        pl.col("a") > 1,
        pl.col("a").is_in([1, 3]),
        ~pl.col("a").is_in([1, 3]),
        pl.col("a").is_null(),
        pl.col("a").is_not_null(),
        pl.col("a").is_between(1, 3),
        (pl.col("a") == 1) | (pl.col("a") == 3),
        (pl.col("a") == 1) | pl.col("a").is_null(),
        (pl.col("a") == 1) & (pl.col("s") == "x"),
        (pl.col("a") > 1) & ~(pl.col("s") == "y"),
        pl.col("s").str.starts_with("x"),
        pl.col("d") == date(2026, 10, 1),
        pl.col("d") >= date(2026, 10, 2),
        (pl.col("d") == date(2026, 10, 1)) & pl.col("s").is_null(),
        # Nulls in one column must not decide the other side of `|`.
        (pl.col("a") == 1) | (pl.col("s") == "x"),
        (pl.col("a") != 1) | (pl.col("s") != "x"),
        ~((pl.col("a") == 1) & (pl.col("s") == "x")),
        ~((pl.col("a") > 2) | pl.col("d").is_null()),
        ~pl.col("s").str.starts_with("x") & (pl.col("d") != date(2026, 10, 2)),
        pl.col("t") == datetime(2026, 10, 1, 1, 2, 3, 456789),
        pl.col("t") > datetime(2026, 10, 1, 1, 2, 3, 456789),
        pl.col("tz")
        == datetime(2026, 10, 1, 1, 2, 3, 456789, tzinfo=zoneinfo.ZoneInfo("UTC")),
        pl.col("tz") < datetime(2026, 10, 2, tzinfo=zoneinfo.ZoneInfo("UTC")),
        pl.col("f") < 2.0,
        pl.col("f").is_nan(),
        ~pl.col("f").is_nan(),
        pl.col("f").is_null() | (pl.col("a") == 1),
    ],
)
def test_sink_iceberg_overwrite_filter_polars_semantics(
    tmp_path: Path, predicate: pl.Expr
) -> None:
    tbl, df = _overwrite_filter_table(tmp_path)

    df.clear().lazy().sink_iceberg(tbl, mode="overwrite", overwrite_filter=predicate)

    assert_frame_equal(
        _scan_sorted(tbl), df.remove(predicate).sort(pl.all(), nulls_last=True)
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("pass_table", [True, False])
@pytest.mark.parametrize(
    ("predicate", "match"),
    [
        (pl.col("f") > 1.0, "GreaterThan on floating-point field"),
        (pl.col("s").str.contains("x"), "unsupported expression"),
        (pl.col("a") + 1 == 2, "unsupported expression"),
        (pl.col("a") == pl.col("a"), "cannot convert predicate"),
        (pl.col("n").struct.field("x") == 1, "has an optional parent"),
        (pl.col("a"), "must be a single boolean expression"),
    ],
)
def test_sink_iceberg_overwrite_filter_polars_unsupported(
    tmp_path: Path, predicate: pl.Expr, match: str, pass_table: bool
) -> None:
    tbl, df = _overwrite_filter_table(tmp_path)
    files_before = set(tmp_path.rglob("*.parquet"))
    target: Any = tbl if pass_table else ".".join(tbl.name())

    with pytest.raises(pl.exceptions.InvalidOperationError, match=match):
        df.lazy().sink_iceberg(
            target, mode="overwrite", overwrite_filter=predicate, catalog=tbl.catalog
        )

    # Rejected before any data is written.
    assert set(tmp_path.rglob("*.parquet")) == files_before
    assert_frame_equal(_scan_sorted(tbl), df.sort(pl.all(), nulls_last=True))


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_filter_serialization(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.DataFrame({"a": [1, 2]}).lazy().sink_iceberg(tbl, mode="append")

    state = IcebergSinkState.new(tbl, mode="overwrite", overwrite_filter="a = 1")
    lf = state.attach_sink(pl.LazyFrame({"a": [3]}))
    pl.LazyFrame.deserialize(io.BytesIO(lf.serialize())).collect()

    assert_frame_equal(_scan_sorted(tbl), pl.DataFrame({"a": [2, 3]}))


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "p", StringType()),
            NestedField(2, "d", DateType()),
            NestedField(3, "v", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "p"),
            PartitionField(2, 1001, IdentityTransform(), "d"),
        ),
    )
    d1, d2 = date(2026, 10, 1), date(2026, 10, 2)
    pl.DataFrame(
        {
            "p": ["a", "a", "b", None, "b"],
            "d": [d1, d2, d1, d1, None],
            "v": [1, 2, 3, 4, 5],
        }
    ).lazy().sink_iceberg(tbl, mode="append")

    pl.DataFrame(
        {"p": ["a", None, "b", "c"], "d": [d1, d1, None, d2], "v": [10, 11, 12, 13]}
    ).lazy().sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")

    assert_frame_equal(
        _scan_sorted(tbl),
        pl.DataFrame(
            {
                "p": ["a", "a", "b", "b", "c", None],
                "d": [d1, d2, d1, None, d2, d1],
                "v": [10, 2, 3, 12, 13, 11],
            }
        ),
    )

    # No incoming data: nothing is deleted.
    pl.DataFrame(
        schema={"p": pl.String, "d": pl.Date, "v": pl.Int64}
    ).lazy().sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    assert _scan_sorted(tbl).height == 6


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_unpartitioned(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.LazyFrame({"a": [1, 2]}).sink_iceberg(tbl, mode="append")

    # The table is one partition: no rows replace nothing.
    lf = pl.LazyFrame({"a": [3]})
    lf.clear().sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    assert _scan_sorted(tbl)["a"].to_list() == [1, 2]
    lf.sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    assert _scan_sorted(tbl)["a"].to_list() == [3]


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_earlier_spec(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "g", StringType()),
            NestedField(3, "h", LongType()),
        ),
    )
    # one unpartitioned file with partitions (a, null), (b, 1), (b, null), (c, 2)
    pl.LazyFrame(
        {"id": [1, 2, 3, 4], "g": ["a", "b", "b", "c"], "h": [None, 1, None, 2]}
    ).sink_iceberg(tbl, mode="append")
    path = next(iter(tbl.scan().plan_files())).file.file_path
    tbl = _add_position_deletes(tbl, {path: [3]})
    with tbl.update_spec() as update:
        update.add_identity("g")
        update.add_identity("h")

    pl.LazyFrame(
        {"id": [10, 11], "g": ["a", "b"], "h": [None, 1]},
        schema={"id": pl.Int64, "g": pl.String, "h": pl.Int64},
    ).sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")

    # exactly the rows of (a, null) and (b, 1) go, and the deleted row stays deleted
    assert _scan_sorted(tbl)["id"].to_list() == [3, 10, 11]


@pytest.mark.write_disk
@pytest.mark.parametrize("evolved", [False, True])
@pytest.mark.parametrize(
    ("transform", "kept"),
    [
        (YearTransform(), [0, 5, 6]),
        (MonthTransform(), [0, 1, 5, 6]),
        (DayTransform(), [0, 1, 2, 5, 6]),
        (HourTransform(), [0, 1, 2, 3, 5, 6]),
    ],
)
def test_sink_iceberg_dynamic_partition_overwrite_time_transform(
    tmp_path: Path, transform: TimeTransform[Any], kept: list[int], evolved: bool
) -> None:
    spec = PartitionSpec(PartitionField(1, 1000, transform, "ts_part"))
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "ts", TimestampType()), NestedField(2, "v", LongType())
        ),
        partition_spec=None if evolved else spec,
    )
    last = datetime(1969, 12, 31, 23, 59, 59, 999999)
    pl.DataFrame(
        {
            "ts": [
                datetime(1968, 12, 31, 23, 59, 59, 999999),
                datetime(1969, 1, 1),
                datetime(1969, 12, 1),
                datetime(1969, 12, 31),
                last,
                datetime(1970, 1, 1),
                None,
            ],
            "v": range(7),
        }
    ).lazy().sink_iceberg(tbl, mode="append")
    if evolved:
        with tbl.update_spec() as update:
            update.add_field("ts", transform, "ts_part")

    pl.LazyFrame({"ts": [last.replace(minute=0)], "v": [9]}).sink_iceberg(
        tbl, mode="overwrite", partition_overwrite="dynamic"
    )
    assert sorted(pl.scan_iceberg(tbl).collect()["v"]) == [*kept, 9]


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_time_transform_earlier_spec(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "d", DateType()),
            NestedField(2, "ts", TimestamptzType()),
            NestedField(3, "v", LongType()),
        ),
        partition_spec=PartitionSpec(PartitionField(1, 1000, YearTransform(), "y")),
    )
    # Days of `ts` are in UTC.
    noon = datetime(2024, 3, 1, 12, tzinfo=UTC)
    midnight = datetime(2024, 3, 1, tzinfo=timezone(timedelta(hours=2)))
    df = pl.DataFrame(
        {
            "d": [date(9999, 11, 30), *[date(9999, 12, 31)] * 2],
            "ts": [noon, noon, midnight],
            "v": [1, 2, 3],
        },
        schema_overrides={"ts": pl.Datetime("us", "UTC")},
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    with tbl.update_spec() as update:
        update.remove_field("y")
        update.add_field("d", MonthTransform(), "m")
        update.add_field("ts", DayTransform(), "day")

    df[1:2].with_columns(v=pl.lit(9, pl.Int64)).lazy().sink_iceberg(
        tbl, mode="overwrite", partition_overwrite="dynamic"
    )
    assert sorted(pl.scan_iceberg(tbl).collect()["v"]) == [1, 3, 9]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("value", "match"),
    [(2**31 - 1, "out of range for partition"), (2932897, "years 1 to 9999")],
)
def test_sink_iceberg_dynamic_partition_overwrite_date_out_of_range(
    tmp_path: Path, value: int, match: str
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "d", DateType())),
        partition_spec=PartitionSpec(PartitionField(1, 1000, YearTransform(), "y")),
        properties={"write.metadata.metrics.default": "counts"},
    )
    lf = pl.LazyFrame({"d": [None]}, schema={"d": pl.Date})
    lf.sink_iceberg(tbl, mode="append")
    with pytest.raises((pl.exceptions.ComputeError, NotImplementedError), match=match):
        lf.with_columns(pl.lit(value, pl.Int32).cast(pl.Date).alias("d")).sink_iceberg(
            tbl, mode="overwrite", partition_overwrite="dynamic"
        )
    assert pl.scan_iceberg(tbl).collect()["d"].to_list() == [None]


def _dynamic_overwrite_check(
    tbl: pyiceberg.table.Table,
    df: pl.DataFrame,
    new: pl.DataFrame,
    key: Callable[[tuple[Any, ...]], Any],
) -> None:
    """Overwrite `tbl`, which holds `df`, with `new`: the rows of its keys go."""
    new.lazy().sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    written = {key(row) for row in new.rows()}
    kept = [row for row in df.rows() if key(row) not in written]
    expected = pl.DataFrame(kept + new.rows(), schema=df.schema, orient="row")
    assert_frame_equal(
        _scan_sorted(tbl), expected.sort(pl.all(), nulls_last=True), check_dtypes=False
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("evolved", [False, True])
@pytest.mark.parametrize(
    ("source", "values", "new"),
    [
        # Truncating the minimum wraps, as other writers do.
        (IntegerType(), [-(2**31), -(2**31) + 7, -(2**31) + 8, -5, 5], -(2**31) + 3),
        (LongType(), [-(2**63), -(2**63) + 8, 2**63 - 1, -1], -(2**63) + 1),
        (StringType(), ["ab", "abc", "a", "ac", "é漢x", "é漢", "é"], "é漢q"),
        (StringType(), ["ab", "abc", "a", "ac"], "a"),
        (BinaryType(), [b"ab", b"abc", b"a", b"\xff\x00"], b"abq"),
    ],
)
def test_sink_iceberg_dynamic_partition_overwrite_truncate(
    tmp_path: Path, source: IcebergType, values: list[Any], new: Any, evolved: bool
) -> None:
    width = 10 if isinstance(source, (IntegerType, LongType)) else 2
    spec = PartitionSpec(PartitionField(1, 1000, TruncateTransform(width), "t"))
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", source), NestedField(2, "v", LongType())
        ),
        partition_spec=None if evolved else spec,
    )
    dtype = pl.Schema(tbl.schema().as_arrow())["a"]
    df = pl.DataFrame({"a": [*values, None], "v": range(len(values) + 1)})
    df = df.cast({"a": dtype})
    df.lazy().sink_iceberg(tbl, mode="append")
    if evolved:
        with tbl.update_spec() as update:
            update.add_field("a", TruncateTransform(width), "t")

    def key(row: tuple[Any, ...]) -> Any:
        a = row[0]
        if a is None:
            return None
        return a - a % width if isinstance(a, int) else a[:width]

    new_df = pl.DataFrame({"a": [new], "v": [9]}).cast({"a": dtype})
    _dynamic_overwrite_check(tbl, df, new_df, key)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("first", "then"),
    [
        ([("b", BucketTransform(4))], []),
        ([("d", IdentityTransform()), ("b", BucketTransform(4))], []),
        # Older files hold rows of every bucket, or of every day.
        ([("d", IdentityTransform())], [("b", BucketTransform(4))]),
        ([("b", BucketTransform(4))], [("d", IdentityTransform())]),
        # A bucket of 4 holds rows of 4 buckets of 16.
        ([("b", BucketTransform(4))], [("-b", None), ("b16", BucketTransform(16))]),
        # Two buckets: only the written pairs go.
        ([], [("b", BucketTransform(4)), ("db", BucketTransform(8))]),
    ],
)
def test_sink_iceberg_dynamic_partition_overwrite_bucket(
    tmp_path: Path,
    first: list[tuple[str, Transform[Any, Any]]],
    then: list[tuple[str, Transform[Any, Any] | None]],
) -> None:
    source = {"b": 1, "b16": 1, "d": 2, "db": 2}
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "d", DateType()),
            NestedField(3, "v", LongType()),
        ),
        partition_spec=PartitionSpec(
            *(
                PartitionField(source[name], 1000 + i, transform, name)
                for i, (name, transform) in enumerate(first)
            )
        ),
    )
    d1, d2 = date(2026, 1, 1), date(2026, 1, 2)
    df = pl.DataFrame(
        {
            "id": [*range(16), None, None, 5],
            "d": [d1, d2] * 8 + [d1, d2, None],
            "v": range(19),
        }
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    for name, transform in then:
        with tbl.update_spec() as update:
            if transform is None:
                update.remove_field(name[1:])
            else:
                update.add_field(("id", "d")[source[name] - 1], transform, name)

    def key(row: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for field in tbl.spec().fields:
            value = row[field.source_id - 1]
            out.append(
                field.transform.transform(tbl.schema().find_type(field.source_id))(
                    value
                )
            )
        return tuple(out)

    new = pl.DataFrame({"id": [1, 3, None], "d": [d1, d2, d2], "v": [90, 91, 92]})
    _dynamic_overwrite_check(tbl, df, new, key)


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_uuid_bucket(tmp_path: Path) -> None:
    transform: Transform[Any, Any] = BucketTransform(4)
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "u", UUIDType()), NestedField(2, "v", LongType())
        ),
        partition_spec=PartitionSpec(PartitionField(1, 1000, transform, "b")),
    )
    ids = [uuid.UUID(int=i).bytes for i in range(8)]
    df = pl.DataFrame({"u": [*ids, None], "v": range(9)})
    df.lazy().sink_iceberg(tbl, mode="append")
    new = pl.DataFrame({"u": [ids[0]], "v": [9]})
    _dynamic_overwrite_check(
        tbl, df, new, lambda row: transform.transform(UUIDType())(row[0])
    )


@pytest.mark.write_disk
def test_dynamic_overwrite_filter_is_shared_by_buckets(tmp_path: Path) -> None:
    from pyiceberg.typedef import Record

    from polars.io.iceberg._sink import _dynamic_overwrite_filter

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "d", DateType())
        ),
        partition_spec=PartitionSpec(
            PartitionField(2, 1000, DayTransform(), "d_day"),
            PartitionField(1, 1001, BucketTransform(16), "b16"),
        ),
    )

    def filter_of(*partitions: tuple[int, int | None]) -> Any:
        return _dynamic_overwrite_filter(tbl.metadata, {Record(*p) for p in partitions})

    one = filter_of((20454, 3))
    assert filter_of(*((20454, b) for b in range(16))) == one
    # Other days and the null bucket keep their own filter.
    assert filter_of((20454, 3), (20455, 3)) != one
    assert filter_of((20454, 3), (20454, None)) != one


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_truncate_promoted(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", IntegerType()), NestedField(2, "v", LongType())
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(10), "a_trunc")
        ),
    )
    df = pl.DataFrame(
        {"a": [-(2**31)], "v": [1]}, schema={"a": pl.Int32, "v": pl.Int64}
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    with tbl.update_schema() as update:
        update.update_column("a", LongType())

    # The key of the old file wrapped at 32 bits.
    df.with_columns(
        pl.col("a").cast(pl.Int64), v=pl.lit(2, pl.Int64)
    ).lazy().sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    assert pl.scan_iceberg(tbl).collect()["v"].to_list() == [2]
    df.lazy().sink_iceberg(tbl, mode="append", schema_mode="merge")
    assert [t.file.partition[0] for t in tbl.scan().plan_files()] == [-2147483650] * 2


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_dotted_name(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "s.f", LongType()), NestedField(2, "v", LongType())
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "s.f")
        ),
    )
    pl.LazyFrame({"s.f": [1, 2], "v": [1, 2]}).sink_iceberg(tbl, mode="append")
    pl.LazyFrame({"s.f": [1], "v": [3]}).sink_iceberg(
        tbl, mode="overwrite", partition_overwrite="dynamic"
    )
    assert sorted(pl.scan_iceberg(tbl).collect()["v"]) == [2, 3]


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_nested_source(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(
                1,
                "s",
                StructType(NestedField(2, "x", LongType(), required=True)),
                required=True,
            ),
            NestedField(3, "v", LongType()),
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "x")),
    )
    df = pl.DataFrame({"s": [{"x": 1}, {"x": 2}], "v": [1, 2]})
    df.lazy().sink_iceberg(tbl, mode="append")

    pl.DataFrame({"s": [{"x": 2}], "v": [20]}).lazy().sink_iceberg(
        tbl, mode="overwrite", partition_overwrite="dynamic"
    )
    assert_frame_equal(
        _scan_sorted(tbl).select(pl.col("s").struct.field("x"), "v"),
        pl.DataFrame({"x": [1, 2], "v": [1, 20]}),
    )


@pytest.mark.write_disk
def test_sink_iceberg_dynamic_partition_overwrite_struct_field_bounds(
    tmp_path: Path,
) -> None:
    x = NestedField(2, "x", LongType(), required=True)
    schema = IcebergSchema(NestedField(1, "s", StructType(x), required=True))
    source, catalog = new_iceberg_table(tmp_path, schema=schema)
    df = pl.DataFrame({"s": [{"x": 1}, {"x": 2}]})
    df.lazy().sink_iceberg(source, mode="append")

    # Other writers record bounds of struct fields.
    [task] = source.scan().plan_files()
    task.file.lower_bounds[2] = struct.pack("<q", 1)
    task.file.upper_bounds[2] = struct.pack("<q", 2)
    tbl = catalog.create_table((source.name()[0], "bounds"), schema)
    with tbl.transaction() as tx, tx.update_snapshot().fast_append() as append:
        append.append_data_file(task.file)
    with tbl.update_spec() as update:
        update.add_identity("s.x")

    df[:1].lazy().sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df, check_row_order=False)
    assert len(list(tbl.scan().plan_files())) == 2


@pytest.mark.write_disk
def test_sink_iceberg_create_if_not_exists(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")

    df = pl.DataFrame(
        {
            "a": [1, 2, None],
            "b": ["x", None, "z"],
            "c": [[1], [], None],
            "d": [{"x": 1.0}, None, {"x": None}],
            "e": [date(2020, 1, 1), None, date(1970, 1, 1)],
            "f": [datetime(2020, 1, 1), None, None],
        }
    )

    with pytest.raises(pyiceberg.exceptions.NoSuchTableError):
        df.lazy().sink_iceberg("ns.t", mode="append", catalog=catalog)

    assert not catalog.table_exists("ns.t")

    df.lazy().sink_iceberg(
        "ns.t", mode="append", create_if_not_exists=True, catalog=catalog
    )
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("ns.t")).collect(), df)

    # Existing table is appended to.
    df.lazy().sink_iceberg(
        "ns.t", mode="append", create_if_not_exists=True, catalog=catalog
    )
    assert_frame_equal(
        pl.scan_iceberg(catalog.load_table("ns.t")).collect(), pl.concat([df, df])
    )

    tbl = catalog.load_table("ns.t")
    with pytest.raises(TypeError, match="requires a table identifier"):
        df.lazy().sink_iceberg(tbl, mode="append", create_if_not_exists=True)

    # The plan is resolved after a serialization roundtrip (e.g. on a remote
    # worker), where the table is created from the serialized schema.
    state = IcebergSinkState.new("ns.t2", create_if_not_exists=True, catalog=catalog)
    lf = state.attach_sink(df.lazy())
    pl.LazyFrame.deserialize(io.BytesIO(lf.serialize())).collect()
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("ns.t2")).collect(), df)


@pytest.mark.write_disk
def test_sink_iceberg_create_namespace_if_not_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )

    df = pl.DataFrame({"a": [1, 2]})

    with pytest.raises(pyiceberg.exceptions.NoSuchTableError):
        df.lazy().sink_iceberg("ns.t", mode="append", catalog=catalog)

    with pytest.raises(pyiceberg.exceptions.NoSuchNamespaceError):
        df.lazy().sink_iceberg(
            "ns.t", mode="append", create_if_not_exists=True, catalog=catalog
        )

    with pytest.raises(ValueError, match="requires create_if_not_exists=True"):
        df.lazy().sink_iceberg(
            "ns.t", mode="append", create_namespace_if_not_exists=True, catalog=catalog
        )

    assert not catalog.namespace_exists("ns")

    df.lazy().sink_iceberg(
        "ns.t",
        mode="append",
        create_if_not_exists=True,
        create_namespace_if_not_exists=True,
        catalog=catalog,
    )
    assert catalog.namespace_exists("ns")
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("ns.t")).collect(), df)

    # Missing parent namespaces are created first. Like the REST catalog, report a
    # missing parent as a `RESTError` rather than a `NoSuchNamespaceError`.
    create_namespace = SqlCatalog.create_namespace
    created = []

    def create_namespace_requires_parent(
        self: SqlCatalog, namespace: Any, *args: Any, **kwargs: Any
    ) -> Any:
        namespace = self.identifier_to_tuple(namespace)
        if len(namespace) > 1 and not self.namespace_exists(namespace[:-1]):
            raise pyiceberg.exceptions.RESTError(namespace[:-1])
        created.append(namespace)
        return create_namespace(self, namespace, *args, **kwargs)

    monkeypatch.setattr(
        SqlCatalog, "create_namespace", create_namespace_requires_parent
    )

    df.lazy().sink_iceberg(
        "a.b.t",
        mode="append",
        create_if_not_exists=True,
        create_namespace_if_not_exists=True,
        catalog=catalog,
    )
    assert created == [("a",), ("a", "b")]
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("a.b.t")).collect(), df)

    # The retried child create may land with its response lost.
    def create_namespace_requires_parent_lost_response(
        self: SqlCatalog, namespace: Any, *args: Any, **kwargs: Any
    ) -> Any:
        create_namespace_requires_parent(self, namespace, *args, **kwargs)
        if len(self.identifier_to_tuple(namespace)) > 1:
            msg = "lost response"
            raise ConnectionError(msg)

    monkeypatch.setattr(
        SqlCatalog, "create_namespace", create_namespace_requires_parent_lost_response
    )

    created.clear()
    df.lazy().sink_iceberg(
        "c.d.t",
        mode="append",
        create_if_not_exists=True,
        create_namespace_if_not_exists=True,
        catalog=catalog,
    )
    assert created == [("c",), ("c", "d")]
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("c.d.t")).collect(), df)

    # The namespace create may land with its response lost.
    def create_namespace_lost_response(
        self: SqlCatalog, *args: Any, **kwargs: Any
    ) -> Any:
        create_namespace(self, *args, **kwargs)
        msg = "lost response"
        raise ConnectionError(msg)

    monkeypatch.setattr(SqlCatalog, "create_namespace", create_namespace_lost_response)

    df.lazy().sink_iceberg(
        "ns2.t",
        mode="append",
        create_if_not_exists=True,
        create_namespace_if_not_exists=True,
        catalog=catalog,
    )
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("ns2.t")).collect(), df)

    # Errors are raised if the namespace was not created.
    def create_namespace_fails(self: SqlCatalog, *args: Any, **kwargs: Any) -> Any:
        msg = "create failed"
        raise ConnectionError(msg)

    monkeypatch.setattr(SqlCatalog, "create_namespace", create_namespace_fails)

    with pytest.raises(ConnectionError, match="create failed"):
        df.lazy().sink_iceberg(
            "ns3.t",
            mode="append",
            create_if_not_exists=True,
            create_namespace_if_not_exists=True,
            catalog=catalog,
        )


@pytest.mark.write_disk
def test_sink_iceberg_create_if_not_exists_lost_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")

    create_table = SqlCatalog.create_table

    def create_table_lost_response(self: SqlCatalog, *args: Any, **kwargs: Any) -> Any:
        create_table(self, *args, **kwargs)
        msg = "lost response"
        raise ConnectionError(msg)

    monkeypatch.setattr(SqlCatalog, "create_table", create_table_lost_response)

    df = pl.DataFrame({"a": [1, 2]})
    df.lazy().sink_iceberg(
        "ns.t", mode="append", create_if_not_exists=True, catalog=catalog
    )
    assert_frame_equal(pl.scan_iceberg(catalog.load_table("ns.t")).collect(), df)

    # Errors are raised if the table was not created.
    def create_table_fails(self: SqlCatalog, *args: Any, **kwargs: Any) -> Any:
        msg = "create failed"
        raise ConnectionError(msg)

    monkeypatch.setattr(SqlCatalog, "create_table", create_table_fails)

    with pytest.raises(ConnectionError, match="create failed"):
        df.lazy().sink_iceberg(
            "ns.t2", mode="append", create_if_not_exists=True, catalog=catalog
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("schema_mode", [None, "merge"])
def test_sink_iceberg_create_if_not_exists_dtypes(
    tmp_path: Path, schema_mode: Literal["merge"] | None
) -> None:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")

    dt = datetime(2020, 1, 1, 1, 2, 3, 456000)
    # (values, dtype, iceberg type, dtype read back)
    columns: dict[str, tuple[list[Any], pl.DataType, str, pl.DataType]] = {
        "bool": ([True], pl.Boolean(), "boolean", pl.Boolean()),
        "i8": ([-128], pl.Int8(), "int", pl.Int32()),
        "i16": ([-32768], pl.Int16(), "int", pl.Int32()),
        "i32": ([-(2**31)], pl.Int32(), "int", pl.Int32()),
        "i64": ([-(2**63)], pl.Int64(), "long", pl.Int64()),
        "u8": ([255], pl.UInt8(), "int", pl.Int32()),
        "u16": ([65535], pl.UInt16(), "int", pl.Int32()),
        "u32": ([2**32 - 1], pl.UInt32(), "long", pl.Int64()),
        "f16": ([1.5], pl.Float16(), "float", pl.Float32()),
        "f32": ([1.5], pl.Float32(), "float", pl.Float32()),
        "f64": ([1.5], pl.Float64(), "double", pl.Float64()),
        "dec": ([D("1.25")], pl.Decimal(38, 2), "decimal(38, 2)", pl.Decimal(38, 2)),
        "str": (["x"], pl.String(), "string", pl.String()),
        "cat": (["x"], pl.Categorical(), "string", pl.String()),
        "cat_own": (
            ["x"],
            pl.Categorical(pl.Categories.random()),
            "string",
            pl.String(),
        ),
        "enum": (["x"], pl.Enum(["x", "y"]), "string", pl.String()),
        "bin": ([b"x"], pl.Binary(), "binary", pl.Binary()),
        "date": ([date(2020, 1, 1)], pl.Date(), "date", pl.Date()),
        "time": ([dt.time()], pl.Time(), "time", pl.Time()),
        "dt_ms": ([dt], pl.Datetime("ms"), "timestamp", pl.Datetime("us")),
        "dt_us": ([dt], pl.Datetime("us"), "timestamp", pl.Datetime("us")),
        "dt_tz": (
            [dt],
            pl.Datetime("ms", "Asia/Tokyo"),
            "timestamptz",
            pl.Datetime("us", "UTC"),
        ),
        "list": ([[1, None]], pl.List(pl.UInt8), "list<int>", pl.List(pl.Int32)),
        "arr": ([[1, 2]], pl.Array(pl.Int16, 2), "list<int>", pl.List(pl.Int32)),
        "struct": (
            [{"x": 1, "y": "a", "z": [[1]]}],
            pl.Struct(
                {
                    "x": pl.UInt32,
                    "y": pl.Enum(["a"]),
                    "z": pl.List(pl.Array(pl.Int8, 1)),
                }
            ),
            "struct<x: long, y: string, z: list<list<int>>>",
            pl.Struct({"x": pl.Int64, "y": pl.String, "z": pl.List(pl.List(pl.Int32))}),
        ),
        "map": (
            [{"a": {"x": 1}, "b": None}],
            pl.Map(pl.String, pl.Struct({"x": pl.UInt8})),
            "map<string, struct<x: int>>",
            pl.Map(pl.String, pl.Struct({"x": pl.Int32})),
        ),
        "list_map": (
            [[{"a": 255}, {}]],
            pl.List(pl.Map(pl.String, pl.UInt8)),
            "list<map<string, int>>",
            pl.List(pl.Map(pl.String, pl.Int32)),
        ),
    }

    df = pl.DataFrame(
        [
            pl.Series(name, values + [None], dtype=dtype)
            for name, (values, dtype, _, _) in columns.items()
        ]
    )
    expected = df.cast({name: c[3] for name, c in columns.items()})

    for _ in range(2):  # Created, then appended to.
        df.lazy().sink_iceberg(
            "ns.t",
            mode="append",
            schema_mode=schema_mode,
            create_if_not_exists=True,
            catalog=catalog,
        )

    tbl = catalog.load_table("ns.t")
    assert {
        f.name: re.sub(r"\d+: |optional ", "", str(f.field_type))
        for f in tbl.schema().fields
    } == {name: c[2] for name, c in columns.items()}

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), pl.concat([expected, expected]))


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("schema", "partition_spec", "error", "match"),
    [
        (
            IcebergSchema(NestedField(1, "a", DoubleType())),
            PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "a")),
            NotImplementedError,
            "floating-point",
        ),
        (
            IcebergSchema(NestedField(1, "a", UUIDType())),
            PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "a")),
            NotImplementedError,
            "does not support uuid",
        ),
        (
            IcebergSchema(
                NestedField(
                    1,
                    "s",
                    StructType(NestedField(2, "x", LongType(), required=True)),
                    required=False,
                )
            ),
            PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "x")),
            NotImplementedError,
            "nested within an optional struct",
        ),
    ],
)
def test_sink_iceberg_dynamic_partition_overwrite_unsupported(
    tmp_path: Path,
    schema: IcebergSchema,
    partition_spec: PartitionSpec,
    error: type[Exception],
    match: str,
) -> None:
    tbl, _ = new_iceberg_table(tmp_path, schema=schema, partition_spec=partition_spec)
    lf = pl.LazyFrame(schema=pl.Schema(schema.as_arrow()))
    with pytest.raises(error, match=match):
        lf.sink_iceberg(tbl, mode="overwrite", partition_overwrite="dynamic")
    # Rejected before any data is written.
    assert not list((tmp_path).rglob("*.parquet"))


def test_sink_iceberg_dynamic_partition_overwrite_timestamp_ns() -> None:
    from polars.io.iceberg._sink import _check_dynamic_overwrite_spec

    # Nanosecond timestamps require V3 tables, which PyIceberg cannot write yet.
    with pytest.raises(NotImplementedError, match="nanosecond"):
        _check_dynamic_overwrite_spec(
            PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "t")),
            IcebergSchema(NestedField(1, "t", TimestampNanoType())),
        )


@pytest.mark.write_disk
def test_sink_iceberg_overwrite_filter_validation(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    lf = pl.LazyFrame({"a": [1]})

    with pytest.raises(ValueError, match="require mode='overwrite'"):
        lf.sink_iceberg(tbl, mode="append", overwrite_filter="a = 1")
    with pytest.raises(ValueError, match="require mode='overwrite'"):
        lf.sink_iceberg(tbl, mode="append", partition_overwrite="dynamic")
    with pytest.raises(ValueError, match="mutually exclusive"):
        lf.sink_iceberg(
            tbl,
            mode="overwrite",
            overwrite_filter="a = 1",
            partition_overwrite="dynamic",
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        lf.sink_iceberg(
            tbl, mode="overwrite", schema_mode="overwrite", overwrite_filter="a = 1"
        )
    with pytest.raises(ValueError, match="invalid partition_overwrite"):
        lf.sink_iceberg(tbl, mode="overwrite", partition_overwrite="static")  # type: ignore[arg-type]
    # Unknown columns fail when resolving the sink, before writing data.
    with pytest.raises(ValueError, match="Could not find field"):
        lf.sink_iceberg(tbl, mode="overwrite", overwrite_filter="b = 1")
    assert not list((tmp_path).rglob("*.parquet"))


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("dtype", "match"),
    [
        (pl.UInt64(), r"'c' \(UInt64\)"),
        (pl.Int128(), r"'c' \(Int128\)"),
        (
            pl.Datetime("ns"),
            r"'c' \(Datetime\(time_unit='ns'.*cast to Datetime\('us'\)",
        ),
        (pl.Duration("us"), r"'c' \(Duration"),
        (pl.Null(), r"'c' \(Null\)"),
        (pl.Object(), r"'c' \(Object\)"),
        (pl.List(pl.UInt64), r"'c\[\]' \(UInt64\)"),
        (pl.Struct({"x": pl.Int64, "y": pl.Duration("ms")}), r"'c.y' \(Duration"),
        # Polars cannot cast map keys
        (pl.Map(pl.Int8, pl.String), r"'c' \(Map\(Int8, String\)\): .* keys to Int32"),
        (pl.List(pl.Map(pl.Struct({"x": pl.Int8}), pl.String)), r"'c\[\]' \(Map.*cast"),
        # Iceberg times are microseconds: nanosecond keys could merge
        (pl.Map(pl.Time, pl.String), r"'c' \(Map\(Time, String\)\): .* microseconds"),
    ],
)
def test_sink_iceberg_create_if_not_exists_unsupported_dtypes(
    tmp_path: Path, dtype: pl.DataType, match: str
) -> None:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")

    lf = pl.LazyFrame({"a": [1], "c": [None]}, schema={"a": pl.Int64, "c": dtype})
    with pytest.raises(TypeError, match=match):
        lf.sink_iceberg(
            "ns.t", mode="append", create_if_not_exists=True, catalog=catalog
        )

    assert not catalog.table_exists("ns.t")


_ICEBERG_TEMPORAL_SORT_TRANSFORMS: list[Any] = [
    YearTransform(),
    MonthTransform(),
    DayTransform(),
    BucketTransform(4),
]


@pytest.mark.slow
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
@pytest.mark.parametrize(
    ("source_type", "transform", "values"),
    [
        (LongType(), IdentityTransform(), [3, -1, 2, 0, -1, 4]),
        (BooleanType(), IdentityTransform(), [True, False, True, False, True, False]),
        (StringType(), IdentityTransform(), ["é", "a", "😁", "aa", "中", "a"]),
        (BinaryType(), IdentityTransform(), [b"\xff", b"", b"\x00", b"a", b"aa", b"a"]),
        (
            DecimalType(20, 2),
            IdentityTransform(),
            [D("1.23"), D("-1.20"), D("0"), D("1.23"), D("2.01"), D("-3.20")],
        ),
        (LongType(), TruncateTransform(10), [19, -1, -11, 10, 0, -10]),
        (StringType(), TruncateTransform(2), ["abc", "aa", "😁ab", "a", "ab", "😁aa"]),
        (
            BinaryType(),
            TruncateTransform(2),
            [b"abc", b"aa", b"\xffab", b"a", b"ab", b"\xffaa"],
        ),
        (
            DecimalType(20, 2),
            TruncateTransform(10),
            [D("1.23"), D("-1.21"), D("-1.20"), D("0"), D("1.20"), D("-0.01")],
        ),
        (LongType(), BucketTransform(4), [34, -1, 0, 10, 35, -100]),
        (StringType(), BucketTransform(4), ["iceberg", "a", "", "😁", "aa", "a"]),
        (
            DecimalType(20, 2),
            BucketTransform(4),
            [D("1.23"), D("-1.21"), D("-1.20"), D("0"), D("1.20"), D("-0.01")],
        ),
        (
            BinaryType(),
            BucketTransform(4),
            [b"abc", b"aa", b"\xffab", b"a", b"ab", b"\xffaa"],
        ),
        (LongType(), VoidTransform(), [3, -1, 2, 0, -1, 4]),
        *[
            (
                DateType(),
                transform,
                [
                    date(1970, 1, 2),
                    date(1969, 12, 31),
                    date(2000, 2, 29),
                    date(1970, 1, 1),
                    date(1969, 1, 1),
                    date(2000, 1, 31),
                ],
            )
            for transform in _ICEBERG_TEMPORAL_SORT_TRANSFORMS
        ],
        *[
            (
                TimestampType(),
                transform,
                [
                    datetime(1970, 1, 1, 0, 1),
                    datetime(1969, 12, 31, 23, 59),
                    datetime(2000, 2, 29, 23),
                    datetime(1970, 1, 1),
                    datetime(1969, 1, 1),
                    datetime(2000, 1, 31),
                ],
            )
            for transform in [*_ICEBERG_TEMPORAL_SORT_TRANSFORMS, HourTransform()]
        ],
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_sort_order(
    tmp_path: Path,
    source_type: Any,
    transform: Any,
    values: list[Any],
    *,
    partitioned: bool,
    descending: bool,
    nulls_last: bool,
) -> None:
    values = [*values, None, None]
    ids = list(reversed(range(len(values))))
    df = pl.DataFrame(
        pa.table(
            {
                "id": pa.array(ids, type=pa.int64()),
                "value": pa.array(values, type=schema_to_pyarrow(source_type)),
                "partition": pa.array([i % 2 for i in ids], type=pa.int64()),
            }
        )
    )
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "value", source_type),
            NestedField(3, "partition", LongType()),
        ),
        partition_spec=(
            PartitionSpec(PartitionField(3, 1000, IdentityTransform(), "partition"))
            if partitioned
            else None
        ),
        sort_order=SortOrder(
            SortField(
                2,
                transform,
                direction=SortDirection.DESC if descending else SortDirection.ASC,
                null_order=NullOrder.NULLS_LAST
                if nulls_last
                else NullOrder.NULLS_FIRST,
            ),
            SortField(1, direction=SortDirection.ASC),
        ),
    )
    original_sort_order = tbl.sort_order()
    df.lazy().sink_iceberg(tbl, mode="append", maintain_order=False, row_group_size=2)
    tbl = catalog.load_table(tbl.name())
    assert tbl.sort_order() == original_sort_order
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df, check_row_order=False)

    transform_value = transform.transform(source_type)
    for task in tbl.scan().plan_files():
        assert task.file.sort_order_id == original_sort_order.order_id
        with tbl.io.new_input(task.file.file_path).open() as file:
            actual = pq.read_table(file).column("id").to_pylist()
        partition_ids = [
            i for i in sorted(ids) if not partitioned or i % 2 == task.file.partition[0]
        ]
        keys = {i: transform_value(values[ids.index(i)]) for i in partition_ids}
        null_ids = [i for i in partition_ids if keys[i] is None]
        non_null_ids = sorted(
            (i for i in partition_ids if keys[i] is not None),
            key=lambda i: keys[i],
            reverse=descending,
        )
        expected = non_null_ids + null_ids if nulls_last else null_ids + non_null_ids
        assert actual == expected


@pytest.mark.parametrize("maintain_order", [False, True])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_multiple_files(
    tmp_path: Path, *, maintain_order: bool, partitioned: bool
) -> None:
    from pyiceberg.table import TableProperties

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "partition", LongType())
        ),
        partition_spec=(
            PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "partition"))
            if partitioned
            else None
        ),
        sort_order=SortOrder(SortField(1, direction=SortDirection.DESC)),
        properties={TableProperties.WRITE_TARGET_FILE_SIZE_BYTES: "1000"},
    )
    df = pl.DataFrame({"id": range(2000), "partition": [i % 3 for i in range(2000)]})
    df.sample(fraction=1, shuffle=True, seed=0).lazy().sink_iceberg(
        tbl, mode="append", maintain_order=maintain_order, row_group_size=17
    )
    tasks = list(tbl.scan().plan_files())
    assert len(tasks) > (3 if partitioned else 1)
    assert any(task.file.record_count > 17 for task in tasks)
    for task in tasks:
        assert task.file.sort_order_id == tbl.sort_order().order_id
        with tbl.io.new_input(task.file.file_path).open() as file:
            values = pq.read_table(file).column("id").to_pylist()
        assert values == sorted(values, reverse=True)
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df, check_row_order=False)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_floats(
    tmp_path: Path, dtype: pl.DataType, *, descending: bool
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(
                2, "value", FloatType() if dtype == pl.Float32 else DoubleType()
            ),
        ),
        sort_order=SortOrder(
            SortField(
                2, direction=SortDirection.DESC if descending else SortDirection.ASC
            ),
            SortField(1),
        ),
    )
    ordered = [
        float("-nan"),
        float("-inf"),
        -1.0,
        -0.0,
        0.0,
        1.0,
        float("inf"),
        float("nan"),
    ]
    ids = [4, 7, 0, 3, 6, 1, 5, 2]
    df = pl.DataFrame(
        {"id": ids, "value": pl.Series([ordered[i] for i in ids], dtype=dtype)}
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    [task] = tbl.scan().plan_files()
    assert task.file.sort_order_id == tbl.sort_order().order_id
    with tbl.io.new_input(task.file.file_path).open() as file:
        actual = pq.read_table(file).to_pydict()
    expected_ids = sorted(ids, reverse=descending)
    assert actual["id"] == expected_ids
    assert [struct.pack(">d", value) for value in actual["value"]] == [
        struct.pack(">d", ordered[i]) for i in expected_ids
    ]


def test_sink_iceberg_sort_key_exprs_are_serializable() -> None:
    # Sink-plan serialization happens before sort keys are built; test them directly.
    from polars.io.iceberg._sink import _sort_key_exprs

    exprs, _, _ = _sort_key_exprs(
        IcebergSchema(NestedField(1, "value", LongType())),
        SortOrder(SortField(1, BucketTransform(4))),
        pl.Schema({"value": pl.Int64}),
    )

    lf = pl.LazyFrame({"value": [1, 2, 3]}).select(exprs)
    roundtripped = pl.LazyFrame.deserialize(io.BytesIO(lf.serialize()))

    assert_frame_equal(roundtripped.collect(), lf.collect())


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_nested_schema_merge(
    tmp_path: Path, *, missing: bool
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "payload", StructType(NestedField(3, "key", FloatType()))),
        ),
        sort_order=SortOrder(SortField(3), SortField(1, direction=SortDirection.DESC)),
    )
    payload = [{"key": 3.0}, None, {"key": 1.0}, {"key": 3.0}]
    df = pl.DataFrame({"id": [3, 1, 4, 2], "payload": payload})
    if missing:
        df = df.with_columns(pl.struct(pl.lit(1).alias("other")).alias("payload"))
    df.lazy().sink_iceberg(tbl, mode="append", schema_mode="merge")
    [task] = tbl.scan().plan_files()
    with tbl.io.new_input(task.file.file_path).open() as file:
        ids = pq.read_table(file).column("id").to_pylist()
    assert ids == ([4, 3, 2, 1] if missing else [1, 4, 3, 2])
    assert task.file.sort_order_id == tbl.sort_order().order_id


@pytest.mark.write_disk
def test_sink_iceberg_sort_order_used_at_write_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "id", LongType())),
        sort_order=SortOrder(SortField(1)),
    )
    original_order = tbl.sort_order()
    original_commit = IcebergSinkState.commit

    def commit(self: IcebergSinkState, sinked_files: Any) -> pl.DataFrame:
        with self.table().update_sort_order() as update:
            update.desc("id", IdentityTransform())
        return original_commit(self, sinked_files)

    monkeypatch.setattr(IcebergSinkState, "commit", commit)
    pl.LazyFrame({"id": [3, 1, 2]}).sink_iceberg(tbl, mode="append")
    tbl = catalog.load_table(tbl.name())
    assert tbl.sort_order().order_id != original_order.order_id
    [task] = tbl.scan().plan_files()
    assert task.file.sort_order_id == original_order.order_id
    with tbl.io.new_input(task.file.file_path).open() as file:
        assert pq.read_table(file).column("id").to_pylist() == [1, 2, 3]


@pytest.mark.write_disk
def test_sink_iceberg_sort_order_schema_overwrite_rejected(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "id", LongType())),
        sort_order=SortOrder(SortField(1)),
    )
    with pytest.raises(
        NotImplementedError, match=r"schema_mode='overwrite'.*sort order"
    ):
        pl.LazyFrame({"id": [1]}).sink_iceberg(
            tbl, mode="overwrite", schema_mode="overwrite"
        )
    assert tbl.current_snapshot() is None
    assert not list(tmp_path.rglob("*.parquet"))


@pytest.mark.parametrize("format_version", [1, 2])
@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_append_and_overwrite(
    tmp_path: Path, format_version: int, *, partitioned: bool
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "id", LongType())),
        partition_spec=(
            PartitionSpec(PartitionField(1, 1000, TruncateTransform(10), "partition"))
            if partitioned
            else None
        ),
        sort_order=SortOrder(SortField(1)),
        properties={"format-version": str(format_version)},
    )
    pl.LazyFrame({"id": [3, 1, 2]}).sink_iceberg(tbl, mode="append")
    [old_task] = tbl.scan().plan_files()
    old_order = tbl.sort_order()
    with tbl.update_sort_order() as update:
        update.desc("id", IdentityTransform())
    new_order = tbl.sort_order()
    pl.LazyFrame({"id": [4, 6, 5]}).sink_iceberg(tbl, mode="append")
    tasks = list(tbl.scan().plan_files())
    assert len(tasks) == 2
    for task in tasks:
        existing = task.file.file_path == old_task.file.file_path
        assert task.file.sort_order_id == (
            old_order.order_id if existing else new_order.order_id
        )
        with tbl.io.new_input(task.file.file_path).open() as file:
            assert pq.read_table(file).column("id").to_pylist() == (
                [1, 2, 3] if existing else [6, 5, 4]
            )

    pl.LazyFrame({"id": [-3, -1, -2]}).sink_iceberg(tbl, mode="overwrite")
    [task] = tbl.scan().plan_files()
    assert task.file.sort_order_id == new_order.order_id
    with tbl.io.new_input(task.file.file_path).open() as file:
        assert pq.read_table(file).column("id").to_pylist() == [-1, -2, -3]
    assert Path(old_task.file.file_path.removeprefix("file://")).exists()


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_null_and_missing_keys(
    tmp_path: Path, *, empty: bool, missing: bool
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "value", TimestampType())
        ),
        sort_order=SortOrder(SortField(2, YearTransform())),
    )
    df = pl.DataFrame({"id": [3, 1, 2]})
    if not missing:
        df = df.with_columns(pl.lit(None, dtype=pl.Datetime("us")).alias("value"))
    if empty:
        df = df.clear()
    df.lazy().sink_iceberg(tbl, mode="append", schema_mode="merge")
    for task in tbl.scan().plan_files():
        assert task.file.sort_order_id == tbl.sort_order().order_id
    expected = df.with_columns(pl.lit(None, dtype=pl.Datetime("us")).alias("value"))
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), expected, check_row_order=False)


@pytest.mark.write_disk
def test_sink_iceberg_sort_order_stable_ties(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "value", StringType())),
        sort_order=SortOrder(SortField(1, TruncateTransform(2))),
    )
    pl.LazyFrame({"value": ["abc", "aba", "aac", "abb"]}).sink_iceberg(
        tbl, mode="append", maintain_order=True
    )
    [task] = tbl.scan().plan_files()
    with tbl.io.new_input(task.file.file_path).open() as file:
        assert pq.read_table(file).column("value").to_pylist() == [
            "aac",
            "abc",
            "aba",
            "abb",
        ]


@pytest.mark.parametrize(
    "transform", [DayTransform(), HourTransform(), BucketTransform(16)]
)
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_timezone(tmp_path: Path, transform: Any) -> None:
    from polars.io.iceberg._sink import _sort_key_exprs

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "value", TimestamptzType())
        ),
        sort_order=SortOrder(SortField(2, transform), SortField(1)),
    )
    times = [
        datetime(
            2024, 11, 3, 1, 30, tzinfo=zoneinfo.ZoneInfo("America/New_York"), fold=1
        ),
        datetime(1969, 12, 31, 23, 59, tzinfo=zoneinfo.ZoneInfo("UTC")),
        datetime(
            2024, 11, 3, 1, 30, tzinfo=zoneinfo.ZoneInfo("America/New_York"), fold=0
        ),
        datetime(1969, 12, 31, 20, 0, tzinfo=zoneinfo.ZoneInfo("America/New_York")),
    ]
    df = pl.DataFrame({"id": range(len(times)), "value": times}).with_columns(
        pl.col("value").dt.convert_time_zone("America/New_York")
    )
    transform_value = transform.transform(TimestamptzType())
    expected = sorted(range(len(times)), key=lambda i: transform_value(times[i]))
    exprs, descending, nulls_last = _sort_key_exprs(
        tbl.schema(), tbl.sort_order(), df.schema
    )
    assert (
        df.sort(exprs, descending=descending, nulls_last=nulls_last)["id"].to_list()
        == expected
    )
    df.with_columns(pl.col("value").dt.convert_time_zone("UTC")).lazy().sink_iceberg(
        tbl, mode="append"
    )
    [task] = tbl.scan().plan_files()
    with tbl.io.new_input(task.file.file_path).open() as file:
        assert pq.read_table(file).column("id").to_pylist() == expected


@pytest.mark.parametrize("source_type", [LongType(), DecimalType(38, 0)])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_truncate_extremes(
    tmp_path: Path, source_type: Any
) -> None:
    values = (
        [-(1 << 63), (1 << 63) - 1, 0, -(1 << 63) + 1]
        if isinstance(source_type, LongType)
        else [D("-" + "9" * 38), D("9" * 38), D(0), D("-" + "9" * 37 + "8")]
    )
    df = pl.DataFrame(
        pa.table({"value": pa.array(values, type=schema_to_pyarrow(source_type))})
    )
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "value", source_type)),
        sort_order=SortOrder(SortField(1, TruncateTransform(10))),
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    [task] = tbl.scan().plan_files()
    with tbl.io.new_input(task.file.file_path).open() as file:
        assert pq.read_table(file).column("value").to_pylist() == sorted(values)


@pytest.mark.write_disk
def test_sink_iceberg_sort_order_serialization(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "id", LongType())),
        sort_order=SortOrder(SortField(1, BucketTransform(16))),
    )
    state = IcebergSinkState.new(tbl)
    lf = state.attach_sink(pl.LazyFrame({"id": [3, 1, 2]}))
    pl.LazyFrame.deserialize(io.BytesIO(lf.serialize())).collect()
    tbl.refresh()
    [task] = tbl.scan().plan_files()
    assert task.file.sort_order_id == tbl.sort_order().order_id
    key = cast("Callable[[int], int]", BucketTransform(16).transform(LongType()))
    with tbl.io.new_input(task.file.file_path).open() as file:
        assert pq.read_table(file).column("id").to_pylist() == sorted(
            [3, 1, 2], key=key
        )


@pytest.mark.parametrize("source_type", [UUIDType(), FixedType(16)])
@pytest.mark.parametrize("transform", [IdentityTransform(), BucketTransform(16)])
@pytest.mark.write_disk
def test_sink_iceberg_sort_order_fixed_binary(
    tmp_path: Path, source_type: Any, transform: Any
) -> None:
    values = [b"\xff" * 16, b"a" * 16, b"\x00" * 16, b"b" * 16]
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "value", source_type)),
        sort_order=SortOrder(SortField(1, transform)),
    )
    pl.LazyFrame({"value": values}).sink_iceberg(tbl, mode="append")
    expected = sorted(values, key=transform.transform(source_type))
    [task] = tbl.scan().plan_files()
    with tbl.io.new_input(task.file.file_path).open() as file:
        actual = pq.read_table(file).column("value").to_pylist()
    assert [v.bytes if isinstance(v, uuid.UUID) else v for v in actual] == expected


@pytest.mark.write_disk
def test_sink_iceberg_sort_order_unknown_transform_rejected(tmp_path: Path) -> None:
    from pyiceberg.exceptions import ValidationError
    from pyiceberg.transforms import UnknownTransform

    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "id", LongType()))
    )
    order = SortOrder(SortField(1, UnknownTransform("future")), order_id=1)
    tbl = edited_iceberg_table(
        tbl,
        catalog,
        lambda m: m.update(
            {
                "sort-orders": [order.model_dump(mode="json", by_alias=True)],
                "default-sort-order-id": 1,
            }
        ),
    )
    with pytest.raises(ValidationError, match="Invalid source field"):
        pl.LazyFrame({"id": [1]}).sink_iceberg(tbl, mode="append")
    assert tbl.current_snapshot() is None
    assert not list(tmp_path.rglob("*.parquet"))


@pytest.mark.write_disk
def test_sink_iceberg_uses_native_parquet_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    file_io_type = type(tbl.io)
    original_new_input = file_io_type.new_input

    def new_input(self: Any, location: str) -> Any:
        if "/data/" in location:
            msg = f"unexpected data file read: {location}"
            raise AssertionError(msg)
        return original_new_input(self, location)

    monkeypatch.setattr(file_io_type, "new_input", new_input)

    pl.LazyFrame({"a": [1, 2, 3]}).sink_iceberg(tbl, mode="append")

    [task] = tbl.scan().plan_files()
    assert task.file.record_count == 3
    assert (
        task.file.file_size_in_bytes
        == Path(task.file.file_path.removeprefix("file://")).stat().st_size
    )


@pytest.mark.write_disk
def test_sink_iceberg_parquet_writer_options(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )

    pl.LazyFrame({"a": [1, 2, 3, 4, 5]}).sink_iceberg(
        tbl,
        mode="append",
        compression="gzip",
        compression_level=1,
        row_group_size=2,
        maintain_order=False,
    )

    [task] = tbl.scan().plan_files()
    with tbl.io.new_input(task.file.file_path).open() as input_file:
        metadata = pq.read_metadata(input_file)

    assert metadata.num_row_groups == 3
    assert metadata.row_group(0).column(0).compression == "GZIP"
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("a"),
        pl.DataFrame({"a": [1, 2, 3, 4, 5]}),
    )


@pytest.mark.parametrize(
    ("iceberg_type", "transform", "values"),
    [
        pytest.param(
            StringType(),
            IdentityTransform(),
            ["a", "a", "b"],
            id="identity",
        ),
        pytest.param(
            DateType(),
            YearTransform(),
            [date(1969, 12, 31), date(2024, 1, 1), date(2024, 12, 31)],
            id="year",
        ),
        pytest.param(
            DateType(),
            MonthTransform(),
            [date(2024, 1, 1), date(2024, 1, 31), date(2024, 2, 1)],
            id="month",
        ),
        pytest.param(
            DateType(),
            DayTransform(),
            [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 2)],
            id="day",
        ),
        pytest.param(
            TimestampType(),
            HourTransform(),
            [
                datetime(2024, 1, 1, 1, 15),
                datetime(2024, 1, 1, 1, 45),
                datetime(2024, 1, 1, 2),
            ],
            id="hour",
        ),
        pytest.param(
            LongType(),
            TruncateTransform(10),
            [-11, -1, 0, 9, 10],
            id="truncate-integer",
        ),
        pytest.param(
            StringType(),
            TruncateTransform(2),
            ["éclair", "école", "abc"],
            id="truncate-string",
        ),
        pytest.param(
            BinaryType(),
            TruncateTransform(2),
            [b"\xffabc", b"\xfede", b"\xffabc"],
            id="truncate-binary",
        ),
        pytest.param(
            TimestamptzType(),
            YearTransform(),
            [
                datetime(2024, 12, 31, 23, tzinfo=zoneinfo.ZoneInfo("UTC")),
                datetime(2025, 1, 1, 1, tzinfo=zoneinfo.ZoneInfo("UTC")),
            ],
            id="year-timestamptz-utc-boundary",
        ),
        pytest.param(
            LongType(),
            BucketTransform(4),
            [34, -1, 0, 10, 35, -100, 2**63 - 1, -(2**63)],
            id="bucket-long",
        ),
        pytest.param(
            IntegerType(),
            BucketTransform(3),
            pl.Series([34, -1, 0, 2**31 - 1, -(2**31)], dtype=pl.Int32),
            id="bucket-integer",
        ),
        pytest.param(
            StringType(),
            BucketTransform(4),
            ["iceberg", "a", "", "😁", "aa"],
            id="bucket-string",
        ),
        pytest.param(
            BinaryType(),
            BucketTransform(4),
            [b"\x00\x01\x02\x03", b"", b"\xff", b"abcde"],
            id="bucket-binary",
        ),
        pytest.param(
            DecimalType(9, 2),
            BucketTransform(4),
            pl.Series(
                [
                    D("14.20"),
                    D("0"),
                    D("-0.01"),
                    D("1.28"),
                    D("-1.29"),
                    D("9999999.99"),
                ],
                dtype=pl.Decimal(9, 2),
            ),
            id="bucket-decimal",
        ),
        pytest.param(
            DateType(),
            BucketTransform(4),
            [date(2017, 11, 16), date(1969, 12, 31), date(1970, 1, 1)],
            id="bucket-date",
        ),
        pytest.param(
            TimeType(),
            BucketTransform(4),
            [time(22, 31, 8), time(0), time(23, 59, 59, 999999)],
            id="bucket-time",
        ),
        pytest.param(
            TimestampType(),
            BucketTransform(4),
            [datetime(2017, 11, 16, 22, 31, 8), datetime(1969, 12, 31, 23, 59, 59)],
            id="bucket-timestamp",
        ),
        pytest.param(
            TimestamptzType(),
            BucketTransform(4),
            [
                datetime(2017, 11, 16, 22, 31, 8, tzinfo=zoneinfo.ZoneInfo("UTC")),
                datetime(1969, 12, 31, 23, 59, tzinfo=zoneinfo.ZoneInfo("UTC")),
            ],
            id="bucket-timestamptz",
        ),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_partitioned_transforms(
    tmp_path: Path,
    iceberg_type: Any,
    transform: Any,
    values: list[Any] | pl.Series,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "partition_col", iceberg_type),
            NestedField(2, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, transform, "partition_col_transformed")
        ),
    )
    df = pl.DataFrame({"partition_col": values, "value": range(len(values))})

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    partition_of = transform.transform(iceberg_type)
    expected_partitions = [partition_of(value) for value in values]
    tasks = list(tbl.scan().plan_files())
    assert {task.file.partition[0] for task in tasks} == set(expected_partitions)
    # Every row is in the file of its partition.
    for task in tasks:
        with tbl.io.new_input(task.file.file_path).open() as file:
            rows = pq.read_table(file).column("value").to_pylist()
        assert {expected_partitions[i] for i in rows} == {task.file.partition[0]}


@pytest.mark.parametrize(
    ("iceberg_type", "values"),
    [
        pytest.param(UUIDType(), [uuid.UUID(int=i).bytes for i in range(8)], id="uuid"),
        pytest.param(FixedType(3), [bytes([i, i, i]) for i in range(8)], id="fixed"),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_partitioned_bucket_fixed_binary(
    tmp_path: Path, iceberg_type: Any, values: list[bytes]
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "partition_col", iceberg_type),
            NestedField(2, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, BucketTransform(4), "partition_col_bucket")
        ),
    )
    df = pl.DataFrame(
        {"partition_col": values, "value": range(len(values))},
        schema={"partition_col": pl.Binary, "value": pl.Int64},
    )
    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    bucket = BucketTransform(4).transform(iceberg_type)
    expected_partitions = [bucket(v) for v in values]
    tasks = list(tbl.scan().plan_files())
    assert {task.file.partition[0] for task in tasks} == set(expected_partitions)
    assert len(tasks) > 1
    for task in tasks:
        with tbl.io.new_input(task.file.file_path).open() as file:
            rows = pq.read_table(file).column("value").to_pylist()
        assert {expected_partitions[i] for i in rows} == {task.file.partition[0]}


@pytest.mark.write_disk
def test_sink_iceberg_partitioned_bucket(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "nested", StructType(NestedField(3, "id", LongType()))),
            NestedField(2, "s", StringType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(3, 1000, BucketTransform(8), "id_bucket"),
            PartitionField(2, 1001, BucketTransform(3), "s_bucket"),
        ),
    )
    n = 1000
    df = pl.DataFrame(
        {
            "nested": pl.int_range(n, eager=True).to_frame("id").to_struct(),
            "s": pl.int_range(n, eager=True).cast(pl.String),
        }
    ).with_columns(pl.col("nested").struct.with_fields(pl.field("id") * 7919 - 9))

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df, check_row_order=False)

    id_bucket = BucketTransform(8).transform(LongType())
    s_bucket = BucketTransform(3).transform(StringType())
    tasks = list(tbl.scan().plan_files())
    assert len(tasks) == 24
    for task in tasks:
        with tbl.io.new_input(task.file.file_path).open() as file:
            file_df = pl.from_arrow(pq.read_table(file))
        assert isinstance(file_df, pl.DataFrame)
        assert {
            (id_bucket(row["nested"]["id"]), s_bucket(row["s"]))
            for row in file_df.iter_rows(named=True)
        } == {(task.file.partition[0], task.file.partition[1])}

    # PyIceberg prunes files by their bucket.
    some_id = df["nested"].struct.field("id")[123]
    tasks = list(tbl.scan(row_filter=f"nested.id == {some_id}").plan_files())
    assert len(tasks) == 3
    assert {task.file.partition[0] for task in tasks} == {id_bucket(some_id)}
    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="pyiceberg")
        .filter(pl.col("nested").struct.field("id") == some_id)
        .collect(),
        df[123],
    )


@pytest.mark.write_disk
def test_sink_iceberg_partitioned_bucket_schema_merge(tmp_path: Path) -> None:
    # The partition keys are of the data as written, with the merged schema.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "c", DecimalType(9, 2))),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, BucketTransform(4), "c_bucket")
        ),
    )
    # Values that only fit the widened decimal(18, 2).
    values = [D("1234567890.12"), D("-1234567890.12"), D("1.23")]
    pl.LazyFrame({"c": pl.Series(values, dtype=pl.Decimal(18, 2))}).sink_iceberg(
        tbl, mode="append", schema_mode="merge"
    )

    tbl.refresh()
    assert tbl.schema().find_field(1).field_type == DecimalType(18, 2)
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("c"),
        pl.DataFrame({"c": pl.Series(values, dtype=pl.Decimal(18, 2))}).sort("c"),
    )
    bucket = BucketTransform(4).transform(DecimalType(18, 2))
    assert {task.file.partition[0] for task in tbl.scan().plan_files()} == {
        bucket(v) for v in values
    }


def test_sink_iceberg_bucket_timestamp_ns() -> None:
    from pyiceberg.types import TimestamptzNanoType

    from polars.io.iceberg._sink import _bucket_transform_expr

    nanos = [0, 1, 999, 1000, -1, -999, -1000, -1001, 1510871468123456789]
    for iceberg_type, time_zone in [
        (TimestampNanoType(), None),
        (TimestamptzNanoType(), "UTC"),
    ]:
        bucket = BucketTransform(16).transform(iceberg_type)
        s = pl.Series("a", nanos).cast(pl.Datetime("ns", time_zone))
        expr = _bucket_transform_expr(pl.col("a"), iceberg_type, 16)
        assert expr is not None
        assert s.to_frame().select(expr).to_series().to_list() == [
            bucket(v) for v in nanos
        ]


@pytest.mark.write_disk
def test_sink_iceberg_compound_partition_paths_are_unique(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "first", StringType()),
            NestedField(2, "second", StringType()),
            NestedField(3, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "first"),
            PartitionField(2, 1001, IdentityTransform(), "second"),
        ),
    )
    df = pl.DataFrame(
        {
            "first": ["a", "a\x01"],
            "second": ["\x01b", "b"],
            "value": [1, 2],
        }
    )

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    file_paths = [task.file.file_path for task in tbl.scan().plan_files()]
    assert len(file_paths) == 2
    assert len(set(file_paths)) == 2


@pytest.mark.write_disk
def test_sink_iceberg_partition_key_name_collision(tmp_path: Path) -> None:
    partition_key_name = "__POLARS_ICEBERG_PARTITION_1000"
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "partition_col", LongType()),
            NestedField(2, partition_key_name, LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "partition_col")
        ),
    )
    df = pl.DataFrame(
        {
            "partition_col": [1, 1, 2],
            partition_key_name: [10, 20, 30],
        }
    )

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort(partition_key_name),
        df,
    )


@pytest.mark.write_disk
def test_sink_iceberg_partition_key_name_collision_schema_merge(
    tmp_path: Path,
) -> None:
    partition_key_name = "__POLARS_ICEBERG_PARTITION_1000"
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "partition_col", LongType())),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "partition_col")
        ),
    )
    df = pl.DataFrame(
        {
            "partition_col": [1, 1, 2],
            partition_key_name: [10, 20, 30],
        }
    )

    df.lazy().sink_iceberg(tbl, mode="append", schema_mode="merge")

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort(partition_key_name),
        df,
    )


def _pattern_like_names_table(
    tmp_path: Path,
    *,
    partition_spec: PartitionSpec | None = None,
    sort_order: SortOrder | None = None,
) -> tuple[pyiceberg.table.Table, pl.DataFrame]:
    # `ab` and `s.ab` match the patterns `^a.$` and `*`
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "ab", LongType()),
            NestedField(2, "^a.$", LongType()),
            NestedField(3, "*", LongType()),
            NestedField(
                4,
                "s",
                StructType(
                    NestedField(5, "ab", LongType()), NestedField(6, "^a.$", LongType())
                ),
            ),
        ),
        partition_spec=partition_spec,
        sort_order=sort_order,
    )
    df = pl.DataFrame(
        {
            "ab": [1, 1, 1],
            "^a.$": [3, 1, 2],
            "*": [4, 5, 6],
            "s": [{"ab": 1, "^a.$": v} for v in [7, 8, 9]],
        }
    )
    return tbl, df


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("source_id", "values"), [(2, [1, 2, 3]), (3, [4, 5, 6]), (6, [7, 8, 9])]
)
def test_sink_iceberg_partition_source_pattern_like_name(
    tmp_path: Path, source_id: int, values: list[int]
) -> None:
    # a name such as `^a.$` or `*` is a column name, not a pattern
    tbl, df = _pattern_like_names_table(
        tmp_path,
        partition_spec=PartitionSpec(
            PartitionField(source_id, 1000, IdentityTransform(), "p")
        ),
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    tbl.refresh()
    partitions = sorted(task.file.partition[0] for task in tbl.scan().plan_files())
    assert partitions == values
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df, check_row_order=False)


@pytest.mark.write_disk
def test_sink_iceberg_sort_key_pattern_like_name(tmp_path: Path) -> None:
    tbl, df = _pattern_like_names_table(
        tmp_path,
        sort_order=SortOrder(SortField(source_id=2, transform=IdentityTransform())),
    )
    df.lazy().sink_iceberg(tbl, mode="append")
    tbl.refresh()
    [task] = tbl.scan().plan_files()
    assert task.file.sort_order_id == tbl.sort_order().order_id
    assert pl.scan_iceberg(tbl).collect()["^a.$"].to_list() == [1, 2, 3]


@pytest.mark.write_disk
def test_sink_iceberg_create_if_not_exists_pattern_like_name(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")
    # only `^a.$` is cast to an Iceberg type, not the columns it would match
    df = pl.DataFrame(
        {"ab": [1], "^a.$": [2]}, schema={"ab": pl.Int64, "^a.$": pl.UInt8}
    )
    df.lazy().sink_iceberg(
        "ns.t", mode="append", catalog=catalog, create_if_not_exists=True
    )
    result = pl.scan_iceberg(catalog.load_table("ns.t")).collect()
    assert_frame_equal(result, df.with_columns(pl.nth(1).cast(pl.Int32)))


@pytest.mark.parametrize("metrics_mode", ["none", "counts"])
@pytest.mark.parametrize("column_override", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_partitioned_without_bounds_metrics(
    tmp_path: Path, *, metrics_mode: str, column_override: bool
) -> None:
    # Partition values come from the partition keys, not from the file statistics.
    from pyiceberg.table import TableProperties

    property_name = (
        f"{TableProperties.METRICS_MODE_COLUMN_CONF_PREFIX}.partition_col"
        if column_override
        else TableProperties.DEFAULT_WRITE_METRICS_MODE
    )
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "partition_col", LongType()),
            NestedField(2, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "partition_col")
        ),
        properties={property_name: metrics_mode},
    )

    df = pl.DataFrame({"partition_col": [7, 7, 8], "value": [1, 2, 3]})
    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    assert {task.file.partition[0] for task in tbl.scan().plan_files()} == {7, 8}


@pytest.mark.write_disk
def test_sink_iceberg_partitioned_allows_bounds_metrics_override(
    tmp_path: Path,
) -> None:
    from pyiceberg.table import TableProperties

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "partition_col", LongType()),
            NestedField(2, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "partition_col")
        ),
        properties={
            TableProperties.DEFAULT_WRITE_METRICS_MODE: "none",
            f"{TableProperties.METRICS_MODE_COLUMN_CONF_PREFIX}.partition_col": "full",
        },
    )
    df = pl.DataFrame({"partition_col": [7, 7, 8], "value": [1, 2, 3]})

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    assert {task.file.partition[0] for task in tbl.scan().plan_files()} == {7, 8}


@pytest.mark.write_disk
@pytest.mark.parametrize("nested_metrics_mode", [None, "none"])
def test_sink_iceberg_partitioned_nested_source_name_collision(
    tmp_path: Path, nested_metrics_mode: str | None
) -> None:
    from pyiceberg.conversions import from_bytes
    from pyiceberg.table import TableProperties

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(
                2,
                "b",
                StructType(NestedField(3, "a", LongType())),
            ),
            NestedField(4, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(3, 1000, IdentityTransform(), "nested_a")
        ),
        properties=(
            {
                f"{TableProperties.METRICS_MODE_COLUMN_CONF_PREFIX}.b.a": nested_metrics_mode
            }
            if nested_metrics_mode is not None
            else None
        ),
    )
    df = pl.DataFrame(
        {
            "a": [1, 1, 2, 2, 3],
            "b": [{"a": 10}, {"a": 11}, {"a": 10}, {"a": 11}, None],
            "value": [1, 2, 3, 4, 5],
        }
    )

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    data_files = [task.file for task in tbl.scan().plan_files()]
    top_level_source_id = tbl.schema().find_field("a").field_id
    nested_source_id = tbl.schema().find_field("b.a").field_id
    assert {data_file.partition[0] for data_file in data_files} == {10, 11, None}
    assert all(
        top_level_source_id in (data_file.lower_bounds or {})
        for data_file in data_files
    )
    # PyIceberg after 0.12 keeps bounds of nested columns. These are `b.a`'s, not `a`'s.
    for data_file in data_files:
        for bounds in (data_file.lower_bounds or {}, data_file.upper_bounds or {}):
            if nested_source_id in bounds:
                assert nested_metrics_mode is None
                value = from_bytes(LongType(), bounds[nested_source_id])
                assert value == data_file.partition[0]
    if nested_metrics_mode == "none":
        assert all(
            nested_source_id not in (data_file.value_counts or {})
            for data_file in data_files
        )
        assert all(
            nested_source_id not in (data_file.null_value_counts or {})
            for data_file in data_files
        )
    else:
        assert all(
            nested_source_id in (data_file.value_counts or {})
            for data_file in data_files
        )


@pytest.mark.write_disk
def test_sink_iceberg_partitioned_deeply_nested_source_transform(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(
                1,
                "outer",
                StructType(
                    NestedField(
                        2,
                        "inner",
                        StructType(NestedField(3, "value", LongType())),
                    )
                ),
            ),
            NestedField(4, "row", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(3, 1000, TruncateTransform(10), "value_truncated")
        ),
    )
    df = pl.DataFrame(
        {
            "outer": [
                {"inner": {"value": 11}},
                {"inner": {"value": 12}},
                {"inner": {"value": 21}},
                {"inner": {"value": 22}},
            ],
            "row": [1, 2, 3, 4],
        }
    )

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("row"), df)
    assert {task.file.partition[0] for task in tbl.scan().plan_files()} == {10, 20}


@pytest.mark.write_disk
def test_sink_iceberg_partitioned_nested_source_overwrite(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(
                1,
                "nested",
                StructType(NestedField(2, "partition_col", LongType())),
            ),
            NestedField(3, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(2, 1000, IdentityTransform(), "partition_col")
        ),
    )
    pl.LazyFrame(
        {
            "nested": [{"partition_col": 1}, {"partition_col": 2}],
            "value": [1, 2],
        }
    ).sink_iceberg(tbl, mode="append")
    replacement = pl.DataFrame(
        {
            "nested": [{"partition_col": 3}, {"partition_col": 3}],
            "value": [3, 4],
        }
    )

    replacement.lazy().sink_iceberg(tbl, mode="overwrite")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), replacement)
    assert {task.file.partition[0] for task in tbl.scan().plan_files()} == {3}


@pytest.mark.parametrize(
    ("iceberg_type", "transform", "values"),
    [
        pytest.param(LongType(), VoidTransform(), [1, 2], id="void"),
        pytest.param(DoubleType(), BucketTransform(4), [1.0, 2.0], id="bucket-double"),
        pytest.param(
            DecimalType(10, 2),
            TruncateTransform(10),
            [D("1.23"), D("11.23")],
            id="truncate-decimal",
        ),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_partitioned_unsupported_transform(
    tmp_path: Path,
    iceberg_type: Any,
    transform: Any,
    values: list[Any],
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", iceberg_type))
    )
    spec = PartitionSpec(PartitionField(1, 1000, transform, "part"))
    tbl = edited_iceberg_table(
        tbl,
        catalog,
        lambda m: m.update(
            {
                "partition-specs": [spec.model_dump(mode="json", by_alias=True)],
                "last-partition-id": 1000,
            }
        ),
    )

    with pytest.raises(NotImplementedError, match="partition transform"):
        pl.LazyFrame({"a": values}).sink_iceberg(tbl, mode="append")


@pytest.mark.write_disk
def test_sink_iceberg_schema_merge(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", IntegerType()),
            NestedField(2, "existing", StringType()),
        ),
    )
    original_schema = tbl.schema()

    pl.DataFrame(
        {
            "id": pl.Series([1], dtype=pl.Int32),
            "existing": ["old"],
        }
    ).lazy().sink_iceberg(tbl, mode="append")

    pl.DataFrame(
        {
            "id": pl.Series([2], dtype=pl.Int64),
            "new": ["new"],
        }
    ).lazy().sink_iceberg(tbl, mode="append", schema_mode="merge")

    schema = tbl.schema()
    assert schema.find_field("id").field_id == original_schema.find_field("id").field_id
    assert schema.find_field("id").field_type == LongType()
    assert (
        schema.find_field("existing").field_id
        == original_schema.find_field("existing").field_id
    )
    assert schema.find_field("new").field_id > original_schema.highest_field_id
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("id"),
        pl.DataFrame(
            {
                "id": pl.Series([1, 2], dtype=pl.Int64),
                "existing": ["old", None],
                "new": [None, "new"],
            }
        ),
    )


@pytest.mark.write_disk
def test_sink_iceberg_schema_merge_nested(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(
                1,
                "payload",
                StructType(
                    NestedField(2, "id", LongType()),
                    NestedField(3, "existing", StringType()),
                ),
            ),
        ),
    )
    pl.DataFrame(
        {
            "payload": pl.Series(
                [{"id": 1, "existing": "old"}],
                dtype=pl.Struct({"id": pl.Int64, "existing": pl.String}),
            )
        }
    ).lazy().sink_iceberg(tbl, mode="append")

    pl.DataFrame(
        {
            "payload": pl.Series(
                [{"id": 2, "new": "new"}],
                dtype=pl.Struct({"id": pl.Int64, "new": pl.String}),
            )
        }
    ).lazy().sink_iceberg(tbl, mode="append", schema_mode="merge")

    assert tbl.schema().find_field("payload.id").field_id == 2
    assert tbl.schema().find_field("payload.existing").field_id == 3
    assert tbl.schema().find_field("payload.new").field_id == 4
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("payload"),
        pl.DataFrame(
            {
                "payload": pl.Series(
                    [
                        {"id": 1, "existing": "old", "new": None},
                        {"id": 2, "existing": None, "new": "new"},
                    ],
                    dtype=pl.Struct(
                        {
                            "id": pl.Int64,
                            "existing": pl.String,
                            "new": pl.String,
                        }
                    ),
                )
            }
        ),
    )


@pytest.mark.write_disk
def test_sink_iceberg_schema_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "old", StringType()),
        ),
    )
    pl.LazyFrame({"id": [1], "old": ["old"]}).sink_iceberg(tbl, mode="append")

    commit_table = tbl.catalog.commit_table
    commit_count = 0

    def count_commit(*args: Any, **kwargs: Any) -> Any:
        nonlocal commit_count
        commit_count += 1
        return commit_table(*args, **kwargs)

    monkeypatch.setattr(tbl.catalog, "commit_table", count_commit)

    replacement = pl.DataFrame(
        {
            "id": ["new"],
            "new": pl.Series(
                [{"value": 2}],
                dtype=pl.Struct({"value": pl.Int64}),
            ),
        }
    ).lazy()
    replacement.sink_iceberg(
        tbl,
        mode="overwrite",
        schema_mode="overwrite",
    )

    schema = tbl.schema()
    assert commit_count == 1
    assert [field.name for field in schema.fields] == ["id", "new"]
    assert schema.find_field("id").field_type == StringType()
    assert schema.find_field("new").field_type.is_struct
    assert schema.find_field("new.value").field_type == LongType()
    assert all(field.field_id > 2 for field in schema.fields)
    assert schema.find_field("new.value").field_id > 2
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), replacement.collect())

    with pytest.raises(
        ValueError,
        match="schema_mode='overwrite' requires mode='overwrite'",
    ):
        replacement.sink_iceberg(
            tbl,
            mode="append",
            schema_mode="overwrite",
        )


@pytest.mark.parametrize(
    "options", [{"schema_mode": "merge"}, {"create_if_not_exists": True}], ids=str
)
def test_sink_iceberg_branch_existing_schema(options: dict[str, Any]) -> None:
    from polars.io.iceberg._sink import IcebergSinkState

    with pytest.raises(NotImplementedError, match="branch of an existing table"):
        IcebergSinkState.new("ns.t", branch="dev", **options)


@pytest.mark.write_disk
def test_sink_iceberg_partitioned_schema_overwrite_unsupported(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "a")),
    )

    with pytest.raises(
        NotImplementedError,
        match="schema_mode='overwrite' is not supported for partitioned Iceberg tables",
    ):
        pl.LazyFrame({"a": [1]}).sink_iceberg(
            tbl,
            mode="overwrite",
            schema_mode="overwrite",
        )

    assert tbl.current_snapshot() is None


@pytest.mark.write_disk
def test_sink_iceberg_snapshot_properties(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
    )
    snapshot_properties = {"application": "polars", "run-id": "run-123"}

    def snapshot_ids() -> set[int]:
        return {snapshot.snapshot_id for snapshot in tbl.snapshots()}

    def assert_snapshot_properties(new_snapshot_ids: set[int]) -> None:
        snapshots = [
            snapshot
            for snapshot in tbl.snapshots()
            if snapshot.snapshot_id in new_snapshot_ids
        ]
        assert snapshots
        for snapshot in snapshots:
            assert snapshot.summary is not None
            summary_properties = snapshot.summary.additional_properties
            assert snapshot_properties.items() <= summary_properties.items()

    before_append = snapshot_ids()
    pl.LazyFrame({"a": [1, 2]}).sink_iceberg(
        tbl,
        mode="append",
        snapshot_properties=snapshot_properties,
    )
    assert_snapshot_properties(snapshot_ids() - before_append)

    before_overwrite = snapshot_ids()
    pl.LazyFrame({"a": [3]}).sink_iceberg(
        tbl,
        mode="overwrite",
        snapshot_properties=snapshot_properties,
    )
    assert_snapshot_properties(snapshot_ids() - before_overwrite)


def _sink_uncommitted(
    monkeypatch: pytest.MonkeyPatch,
    tbl: pyiceberg.table.Table,
    lf: pl.LazyFrame | None = None,
    *,
    mode: Literal["append", "overwrite"] = "append",
    schema_mode: Literal["merge", "overwrite"] | None = None,
) -> tuple[IcebergSinkState, list[Any]]:
    if lf is None:
        lf = pl.LazyFrame({"a": [42]})
    captured = []

    def commit(self: IcebergSinkState, sinked_files: Any) -> pl.DataFrame:
        captured.append((self, sinked_files))
        return pl.DataFrame({"metadata_path": [""]})

    with monkeypatch.context() as m:
        m.setattr(IcebergSinkState, "commit", commit)
        lf.sink_iceberg(tbl, mode=mode, schema_mode=schema_mode)

    [(state, sinked_files)] = captured
    return state, sinked_files


# A re-execution of the same sink invocation, as polars-nanook does when a
# committing worker dies. Pickling drops the loaded table.
def _twin(state: IcebergSinkState) -> IcebergSinkState:
    twin: IcebergSinkState = pickle.loads(pickle.dumps(state))
    assert twin.table_.get() is None
    return twin


def _tagged_snapshots(
    tbl: pyiceberg.table.Table, state: IcebergSinkState
) -> list[Snapshot]:
    tbl.refresh()
    return [
        s
        for s in tbl.snapshots()
        if s.summary is not None
        and s.summary.get(_SINK_UUID_PROPERTY) == state.sink_uuid_str
    ]


# The current snapshot, with its manifest list and manifests still on disk.
def _landed_snapshot(tbl: pyiceberg.table.Table) -> Snapshot:
    tbl.refresh()
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    assert tbl.io.new_input(snapshot.manifest_list).exists()
    for manifest in snapshot.manifests(tbl.io):
        assert tbl.io.new_input(manifest.manifest_path).exists()
    return snapshot


def _foreign_append(tbl: pyiceberg.table.Table, values: list[int]) -> None:
    pl.LazyFrame({"a": values}).sink_iceberg(
        tbl.catalog.load_table(tbl.name()), mode="append"
    )


def _rows(tbl: pyiceberg.table.Table) -> list[int]:
    tbl.refresh()
    return sorted(pl.scan_iceberg(tbl).collect()["a"].to_list())


def _count_commit_table(
    monkeypatch: pytest.MonkeyPatch, catalog: pyiceberg.catalog.Catalog
) -> Mock:
    commit_table = Mock(wraps=catalog.commit_table)
    monkeypatch.setattr(catalog, "commit_table", commit_table)
    return commit_table


@pytest.mark.write_disk
def test_sink_iceberg_commit_twin_from_stale_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Without retries, pyiceberg never reaches its refresh, so only the recovery
    # at the catalog call can find the twin.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={"commit.retry.num-retries": "0"},
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    twin = _twin(state)
    twin.table()
    state.commit(sinked_files)
    landed = _landed_snapshot(tbl)

    calls = _count_commit_table(monkeypatch, twin.table().catalog)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    result = twin.commit(sinked_files)

    assert calls.call_count == 1
    assert (
        "IcebergSinkState[commit]: already committed, skipping"
        in capfd.readouterr().err
    )
    assert _landed_snapshot(tbl) == landed
    assert _tagged_snapshots(tbl, state) == [landed]
    assert _rows(tbl) == [42]
    assert result.item() == tbl.metadata_location


@pytest.mark.write_disk
def test_sink_iceberg_commit_twin_lands_during_retry_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    twin = _twin(state)
    twin_catalog = twin.table().catalog

    commit_table = twin_catalog.commit_table
    calls = 0

    def commit_table_after_foreign_append(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            _foreign_append(tbl, [7])
        return commit_table(*args)

    monkeypatch.setattr(twin_catalog, "commit_table", commit_table_after_foreign_append)

    sleep = pyiceberg.table.time.sleep
    slept = False

    def sleep_while_original_commits(seconds: float) -> None:
        nonlocal slept
        if not slept:
            slept = True
            state.commit(sinked_files)
        sleep(0)

    monkeypatch.setattr(pyiceberg.table.time, "sleep", sleep_while_original_commits)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    twin.commit(sinked_files)

    # Only the foreign append fails the first commit, so the twin is found by the
    # check after pyiceberg's retry refresh, without a second commit attempt.
    assert slept
    assert calls == 1
    assert (
        "IcebergSinkState[commit]: already committed, skipping"
        in capfd.readouterr().err
    )
    assert _tagged_snapshots(tbl, state) == [_landed_snapshot(tbl)]


@pytest.mark.write_disk
def test_sink_iceberg_commit_twin_lands_before_partition_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    twin = _twin(state)
    twin_catalog = twin.table().catalog

    commit_table = twin_catalog.commit_table
    calls = 0

    def commit_table_after_foreign_append(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            _foreign_append(tbl, [7])
        return commit_table(*args)

    monkeypatch.setattr(twin_catalog, "commit_table", commit_table_after_foreign_append)

    sleep = pyiceberg.table.time.sleep
    slept = False

    def sleep_while_original_commits_then_spec_changes(seconds: float) -> None:
        nonlocal slept
        if not slept:
            slept = True
            state.commit(sinked_files)
            with tbl.catalog.load_table(tbl.name()).update_spec() as update:
                update.add_identity("a")
        sleep(0)

    monkeypatch.setattr(
        pyiceberg.table.time, "sleep", sleep_while_original_commits_then_spec_changes
    )
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    # the twin's write landed before the spec changed: found, not refused
    twin.commit(sinked_files)

    assert slept
    assert (
        "IcebergSinkState[commit]: already committed, skipping"
        in capfd.readouterr().err
    )
    assert _tagged_snapshots(tbl, state) == [_landed_snapshot(tbl)]
    assert _rows(tbl) == [7, 42]


@pytest.mark.write_disk
def test_sink_iceberg_commit_updates_caller_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The commit goes through a copy of the table with a wrapped catalog.
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )

    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    assert state.table() is tbl
    result = state.commit(sinked_files)
    current = catalog.load_table(tbl.name()).metadata_location
    assert tbl.metadata_location == current
    assert result.item() == current

    # An "already committed" skip also updates it.
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    _twin(state).commit(sinked_files)
    result = state.commit(sinked_files)
    current = catalog.load_table(tbl.name()).metadata_location
    assert tbl.metadata_location == current
    assert result.item() == current
    assert _rows(tbl) == [42, 42]


@pytest.mark.parametrize(
    ("mode", "properties"),
    [
        pytest.param("append", {}, id="append"),
        pytest.param("append", {"commit.retry.num-retries": "0"}, id="no-retries"),
        pytest.param("overwrite", {}, id="overwrite-empty-table"),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_commit_recovers_lost_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    mode: Literal["append", "overwrite"],
    properties: dict[str, str],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties=properties,
    )
    commit_table = tbl.catalog.commit_table

    def commit_table_lose_response(*args: Any) -> Any:
        commit_table(*args)
        msg = "lost response"
        raise pyiceberg.exceptions.CommitFailedException(msg)

    monkeypatch.setattr(tbl.catalog, "commit_table", commit_table_lose_response)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl, mode=mode)
    state.commit(sinked_files)

    assert (
        "IcebergSinkState[commit]: recovered lost commit response"
        in capfd.readouterr().err
    )
    _landed_snapshot(tbl)
    assert len(tbl.snapshots()) == 1
    assert _rows(tbl) == [42]


@pytest.mark.write_disk
def test_sink_iceberg_commit_unverifiable_outcome_keeps_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    commit_table = catalog.commit_table
    load_table = catalog.load_table

    def commit_table_lose_response(*args: Any) -> Any:
        commit_table(*args)
        monkeypatch.setattr(catalog, "load_table", load_table_fails)
        msg = "lost response"
        raise pyiceberg.exceptions.CommitFailedException(msg)

    def load_table_fails(*args: Any) -> Any:
        monkeypatch.setattr(catalog, "load_table", load_table)
        msg = "catalog unavailable"
        raise ConnectionError(msg)

    monkeypatch.setattr(catalog, "commit_table", commit_table_lose_response)

    with pytest.raises(pyiceberg.exceptions.CommitStateUnknownException):
        state.commit(sinked_files)

    _landed_snapshot(tbl)
    assert len(tbl.snapshots()) == 1
    assert _rows(tbl) == [42]


@pytest.mark.write_disk
def test_sink_iceberg_commit_twin_in_recreated_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    original_metadata_location = tbl.metadata_location
    catalog.drop_table(tbl.name())
    catalog.create_table(tbl.name(), tbl.schema())

    # the files were written for the dropped table: the reloaded commit and the one
    # with the caller's table refuse
    for commit in (_twin(state).commit, state.commit):
        with pytest.raises(
            pyiceberg.exceptions.ValidationException,
            match="dropped and created again",
        ):
            commit(sinked_files)

    assert tbl.metadata_location == original_metadata_location
    assert _rows(catalog.load_table(tbl.name())) == []


@pytest.mark.write_disk
def test_sink_iceberg_commit_sequential_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    state.commit(sinked_files)
    landed = _landed_snapshot(tbl)

    twin = _twin(state)
    calls = _count_commit_table(monkeypatch, twin.table().catalog)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    twin.commit(sinked_files)

    assert calls.call_count == 0
    assert (
        "IcebergSinkState[commit]: already committed, skipping"
        in capfd.readouterr().err
    )
    assert _landed_snapshot(tbl) == landed
    assert _tagged_snapshots(tbl, state) == [landed]
    assert _rows(tbl) == [42]


@pytest.mark.write_disk
def test_sink_iceberg_commit_empty_overwrite_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.LazyFrame({"a": [1]}).sink_iceberg(tbl, mode="append")
    state, sinked_files = _sink_uncommitted(
        monkeypatch,
        tbl,
        pl.LazyFrame({"a": []}, schema={"a": pl.Int64}),
        mode="overwrite",
    )
    state.commit(sinked_files)
    assert _rows(tbl) == []
    _foreign_append(tbl, [7])

    _twin(state).commit(sinked_files)

    assert _rows(tbl) == [7]


@pytest.mark.write_disk
def test_sink_iceberg_commit_replay_after_expired_middle_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    state.commit(sinked_files)
    _foreign_append(tbl, [1])
    tbl.refresh()
    middle = tbl.current_snapshot()
    assert middle is not None
    _foreign_append(tbl, [2])
    tbl.refresh()
    tbl.maintenance.expire_snapshots().by_id(middle.snapshot_id).commit()
    assert tbl.snapshot_by_id(middle.snapshot_id) is None

    _twin(state).commit(sinked_files)

    assert len(_tagged_snapshots(tbl, state)) == 1
    assert _rows(tbl) == [1, 2, 42]


@pytest.mark.write_disk
def test_sink_iceberg_commit_replay_after_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.LazyFrame({"a": [1]}).sink_iceberg(tbl, mode="append")
    parent = tbl.current_snapshot()
    assert parent is not None
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    state.commit(sinked_files)
    tbl.manage_snapshots().rollback_to_snapshot(parent.snapshot_id).commit()
    assert _rows(tbl) == [1]

    _twin(state).commit(sinked_files)

    assert len(_tagged_snapshots(tbl, state)) == 1
    assert _rows(tbl) == [1]


@pytest.mark.write_disk
def test_sink_iceberg_commit_retries_after_concurrent_foreign_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={"commit.retry.min-wait-ms": "0"},
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    _foreign_append(tbl, [7])
    calls = _count_commit_table(monkeypatch, catalog)

    state.commit(sinked_files)

    assert calls.call_count == 2
    assert _rows(tbl) == [7, 42]


@pytest.mark.parametrize(
    ("mode", "change", "retries"),
    [
        ("append", "schema-overwrite", "4"),
        ("append", "add-column", "4"),
        ("overwrite", "schema-overwrite", "4"),
        ("overwrite", "add-column", "4"),
        ("append", "add-column", "0"),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_commit_refuses_concurrent_schema_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["append", "overwrite"],
    change: str,
    retries: str,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={
            "commit.retry.min-wait-ms": "0",
            "commit.retry.num-retries": retries,
        },
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl, mode=mode)
    other = tbl.catalog.load_table(tbl.name())
    if change == "schema-overwrite":
        # column 'a' gets a new field id
        pl.LazyFrame({"a": [7]}).sink_iceberg(
            other, mode="overwrite", schema_mode="overwrite"
        )
    else:
        with other.update_schema() as update:
            update.add_column("b", LongType())

    with pytest.raises(
        pyiceberg.exceptions.ValidationException, match="changed during the write"
    ):
        state.commit(sinked_files)

    # the refusal refreshed the table: a rerun with it lands
    rerun = pl.LazyFrame({"a": [42]})
    if change == "add-column":
        rerun = rerun.with_columns(b=pl.lit(None, pl.Int64))
    rerun.sink_iceberg(tbl, mode="append")
    assert _rows(tbl) == ([7, 42] if change == "schema-overwrite" else [42])


@pytest.mark.write_disk
def test_sink_iceberg_reloaded_commit_does_not_create_dropped_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    state.create_if_not_exists = True
    catalog.drop_table(tbl.name())

    with pytest.raises(pyiceberg.exceptions.NoSuchTableError):
        _twin(state).commit(sinked_files)

    assert not catalog.table_exists(tbl.name())


@pytest.mark.write_disk
def test_sink_iceberg_reloaded_commit_refuses_schema_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    with tbl.update_schema() as update:
        update.add_column("b", LongType())

    # the commit loads the table as it is now
    with pytest.raises(
        pyiceberg.exceptions.ValidationException, match="schema changed"
    ):
        _twin(state).commit(sinked_files)

    assert _rows(tbl) == []


@pytest.mark.parametrize("mode", ["append", "overwrite"])
@pytest.mark.write_disk
def test_sink_iceberg_merge_commit_refuses_reused_schema_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["append", "overwrite"],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={"commit.retry.min-wait-ms": "0"},
    )
    # 'c' is written with field id 2
    state, sinked_files = _sink_uncommitted(
        monkeypatch,
        tbl,
        pl.LazyFrame({"a": [1], "c": [2]}),
        mode=mode,
        schema_mode="merge",
    )
    other = tbl.catalog.load_table(tbl.name())
    with other.update_schema() as update:
        update.add_column("x", LongType())
    with other.update_schema(allow_incompatible_changes=True) as update:
        update.delete_column("x")
    # the schema id is back, field id 2 is taken
    assert other.metadata.current_schema_id == tbl.metadata.current_schema_id

    with pytest.raises(
        pyiceberg.exceptions.ValidationException, match="schema changed"
    ):
        state.commit(sinked_files)

    assert _rows(tbl) == []


@pytest.mark.write_disk
def test_delete_iceberg_refusal_refreshes_table(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={"commit.retry.min-wait-ms": "0"},
    )
    pl.DataFrame({"a": [1, 2]}).write_iceberg(tbl, mode="append")
    other = tbl.catalog.load_table(tbl.name())
    with other.update_spec() as update:
        update.add_identity("a")

    # all rows of the file match: dropped from metadata
    with pytest.raises(
        pyiceberg.exceptions.ValidationException, match="partition spec changed"
    ):
        pl.delete_iceberg(tbl, pl.col("a") >= 1)

    # a rerun with the refreshed table deletes
    pl.delete_iceberg(tbl, pl.col("a") >= 1)
    assert _rows(tbl) == []


@pytest.mark.parametrize(
    ("mode", "change", "retries"),
    [
        ("append", "schema-overwrite", "4"),
        # PyIceberg refuses an overwrite onto a moved ref itself
        ("overwrite", "column-replaced", "4"),
        ("append", "partition-spec", "4"),
        ("overwrite", "partition-spec", "4"),
        ("append", "schema-overwrite", "0"),
    ],
)
@pytest.mark.write_disk
def test_write_iceberg_refuses_concurrent_layout_change(
    tmp_path: Path, mode: Literal["append", "overwrite"], change: str, retries: str
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={
            "commit.retry.min-wait-ms": "0",
            "commit.retry.num-retries": retries,
        },
    )
    pl.DataFrame({"a": [1]}).write_iceberg(tbl, mode="append")
    other = tbl.catalog.load_table(tbl.name())
    if change == "schema-overwrite":
        pl.LazyFrame({"a": [7]}).sink_iceberg(
            other, mode="overwrite", schema_mode="overwrite"
        )
    elif change == "column-replaced":
        # a new field id for 'a', without a snapshot
        with other.transaction() as tx:
            with tx.update_schema(allow_incompatible_changes=True) as update:
                update.delete_column("a")
            with tx.update_schema() as update:
                update.add_column("a", LongType())
    else:
        with other.update_spec() as update:
            update.add_identity("a")

    with pytest.raises(
        pyiceberg.exceptions.ValidationException, match="changed during the write"
    ):
        pl.DataFrame({"a": [42]}).write_iceberg(tbl, mode=mode)

    # the refusal refreshed the table: a rerun with it lands
    pl.DataFrame({"a": [42]}).write_iceberg(tbl, mode="append")
    tbl.refresh()
    expected = {
        "schema-overwrite": [7, 42],
        "column-replaced": [42, None],
        "partition-spec": [1, 42],
    }[change]
    assert pl.scan_iceberg(tbl).collect()["a"].sort(nulls_last=True).to_list() == (
        expected
    )


def _expire_first_snapshot(tbl: pyiceberg.table.Table) -> None:
    # a later snapshot still reads its files
    tbl.refresh()
    first = tbl.metadata.snapshots[0].snapshot_id
    tbl.maintenance.expire_snapshots().by_id(first).commit()


# the conftest check resolves the sink once more after a collect
@pytest.mark.may_fail_lazy_schema
@pytest.mark.parametrize("failure", ["commit", "before-resolve", "none"])
@pytest.mark.write_disk
def test_sink_iceberg_failed_run_keeps_files_of_landed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state = IcebergSinkState.new(tbl, mode="append", schema_mode="merge")
    state.attach_sink(pl.LazyFrame({"a": [1]})).collect()
    pl.LazyFrame({"a": [2]}).sink_iceberg(tbl, mode="append")
    _expire_first_snapshot(tbl)
    files = set(tmp_path.rglob("*.parquet"))

    # the sink runs again (another state of it) and fails, or the landed one cleans up
    def fail(*args: Any, **kwargs: Any) -> None:
        msg = "commit failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(IcebergSinkState, "_commit", fail)
    run = IcebergSinkState.new(tbl, mode="append", schema_mode="merge")
    run.sink_uuid_str = state.sink_uuid_str
    if failure == "commit":
        with pytest.raises(RuntimeError, match="commit failed"):
            run.attach_sink(pl.LazyFrame({"a": [1]})).collect()
    elif failure == "before-resolve":
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            run.attach_sink(pl.LazyFrame({"a": [1]}).select(pl.col("missing")))
    else:
        run = state
    monkeypatch.undo()
    run.remove_written_files()

    assert _rows(tbl) == [1, 2]
    # the failed run's own files are gone
    assert set(tmp_path.rglob("*.parquet")) == files


# the conftest check resolves the sink once more after a collect
@pytest.mark.may_fail_lazy_schema
@pytest.mark.parametrize("committer", ["unknown-outcome", "serialized-copy"])
@pytest.mark.write_disk
def test_sink_iceberg_cleanup_gives_up_files_that_may_have_landed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committer: str
) -> None:
    from pyiceberg.exceptions import CommitStateUnknownException

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state, sinked_files = _sink_uncommitted(monkeypatch, tbl)
    if committer == "unknown-outcome":
        # the commit lands, and its outcome is not known
        commit = IcebergSinkState._commit

        def land_unknown(self: IcebergSinkState, *args: Any, **kwargs: Any) -> None:
            commit(self, *args, **kwargs)
            msg = "response lost"
            raise CommitStateUnknownException(msg)

        monkeypatch.setattr(IcebergSinkState, "_commit", land_unknown)
        with pytest.raises(CommitStateUnknownException):
            state.commit(sinked_files)
        monkeypatch.undo()
    else:
        # committed by a copy, as on another worker
        _twin(state).commit(sinked_files)
    pl.LazyFrame({"a": [2]}).sink_iceberg(tbl, mode="append")
    _expire_first_snapshot(tbl)
    files = set(tmp_path.rglob("*.parquet"))

    state.remove_written_files()

    assert set(tmp_path.rglob("*.parquet")) == files
    assert _rows(tbl) == [2, 42]


@pytest.mark.write_disk
def test_sink_iceberg_state_attached_once(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state = IcebergSinkState.new(tbl, mode="append")
    state.attach_sink(pl.LazyFrame({"a": [1]}))
    with pytest.raises(RuntimeError, match="attached only once"):
        state.attach_sink(pl.LazyFrame({"a": [2]}))


@pytest.mark.parametrize("writer", ["overwrite", "compaction"])
@pytest.mark.write_disk
def test_sink_iceberg_failed_nested_write_removes_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    from polars.io.iceberg._maintenance import rewrite_data_files

    tbl, _ = _one_file_table(tmp_path)
    pl.LazyFrame({"k": [4], "v": ["d"]}).sink_iceberg(tbl, mode="append")
    files = set(tmp_path.rglob("*.parquet"))
    commit = IcebergSinkState._commit

    def fail_nested(self: IcebergSinkState, *args: Any, **kwargs: Any) -> None:
        # the nested writer's files are written, then its write fails
        nested = isinstance(self.replace_files, _HandBack)
        if nested:
            msg = "nested write failed"
            raise RuntimeError(msg)
        commit(self, *args, **kwargs)

    def write() -> None:
        if writer == "overwrite":
            pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(
                tbl, mode="overwrite", overwrite_filter=pl.col("k") == 1
            )
        else:
            tbl.refresh()
            rewrite_data_files(
                tbl,
                options={"rewrite-all": "true"},
                row_filter=None,
                storage_options=None,
            )

    monkeypatch.setattr(IcebergSinkState, "_commit", fail_nested)
    with pytest.raises(RuntimeError, match="nested write failed"):
        write()

    # only the overwrite's own file is left; none of a compaction
    left = set(tmp_path.rglob("*.parquet")) - files
    assert len(left) == (1 if writer == "overwrite" else 0)


@pytest.mark.write_disk
def test_sink_iceberg_cleanup_without_run_directory_deletes_nothing(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    state = IcebergSinkState.new(tbl, mode="append")
    state.attach_sink(pl.LazyFrame({"a": [1]})).collect()
    pl.LazyFrame({"a": [2]}).sink_iceberg(tbl, mode="append")
    _expire_first_snapshot(tbl)

    # a copy (as on another worker) does not know which run's files are its own
    copy: IcebergSinkState = pickle.loads(pickle.dumps(state))
    assert copy.remove_written_files() is not None

    assert _rows(tbl) == [1, 2]


@pytest.mark.write_disk
def test_sink_iceberg_rerun_appends_again(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    lf = pl.LazyFrame({"a": [42]})
    lf.sink_iceberg(tbl, mode="append")
    lf.sink_iceberg(tbl, mode="append")

    assert _rows(tbl) == [42, 42]
    uuids = {s.summary.get(_SINK_UUID_PROPERTY) for s in tbl.snapshots()}  # type: ignore[union-attr]
    assert len(uuids) == 2
    assert None not in uuids


@pytest.mark.parametrize(
    ("partitioned_paths", "custom_data_path"),
    [
        pytest.param(None, False, id="defaults"),
        pytest.param(False, False, id="partitioned-paths-false"),
        pytest.param(True, True, id="custom-data-path-trailing-slash"),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_object_storage(
    tmp_path: Path,
    *,
    partitioned_paths: bool | None,
    custom_data_path: bool,
) -> None:
    from pyiceberg.table import TableProperties
    from pyiceberg.table.locations import load_location_provider

    properties = {TableProperties.OBJECT_STORE_ENABLED: "true"}
    if partitioned_paths is not None:
        properties[TableProperties.WRITE_OBJECT_STORE_PARTITIONED_PATHS] = (
            "true" if partitioned_paths else "false"
        )
    if custom_data_path:
        data_path = format_file_uri_iceberg(tmp_path / "custom-data")
        properties[TableProperties.WRITE_DATA_PATH] = f"{data_path}/"

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties=properties,
    )

    effective_partitioned_paths = (
        TableProperties.WRITE_OBJECT_STORE_PARTITIONED_PATHS_DEFAULT
        if partitioned_paths is None
        else partitioned_paths
    )
    location_provider = load_location_provider(
        tbl.metadata.location, tbl.metadata.properties
    )

    def assert_data_file_paths_match_location_provider() -> list[str]:
        file_paths = [task.file.file_path for task in tbl.scan().plan_files()]
        assert len(file_paths) == len(set(file_paths))

        for file_path in file_paths:
            final_path_component = file_path.rsplit("/", 1)[-1]
            file_name = (
                final_path_component
                if effective_partitioned_paths
                else final_path_component.split("-", 1)[1]
            )
            assert file_path == location_provider.new_data_location(file_name)

        return file_paths

    pl.LazyFrame({"a": [1, 2]}).sink_iceberg(tbl, mode="append")
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("a"), pl.DataFrame({"a": [1, 2]})
    )
    first_append_paths = assert_data_file_paths_match_location_provider()
    assert len(first_append_paths) == 1

    pl.LazyFrame({"a": [3]}).sink_iceberg(tbl, mode="append")
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("a"), pl.DataFrame({"a": [1, 2, 3]})
    )
    second_append_paths = assert_data_file_paths_match_location_provider()
    assert len(second_append_paths) == 2
    assert set(first_append_paths) < set(second_append_paths)

    pl.LazyFrame({"a": [4]}).sink_iceberg(tbl, mode="overwrite")
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), pl.DataFrame({"a": [4]}))
    overwrite_paths = assert_data_file_paths_match_location_provider()
    assert len(overwrite_paths) == 1
    assert set(overwrite_paths).isdisjoint(second_append_paths)


@pytest.mark.parametrize("partitioned_paths", [False, True])
@pytest.mark.write_disk
def test_sink_iceberg_partitioned_object_storage(
    tmp_path: Path, *, partitioned_paths: bool
) -> None:
    from pyiceberg.table import TableProperties

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(
                2,
                "nested",
                StructType(NestedField(3, "b", LongType())),
            ),
            NestedField(4, "value", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "a"),
            PartitionField(3, 1001, TruncateTransform(10), "b_truncated"),
        ),
        properties={
            TableProperties.OBJECT_STORE_ENABLED: "true",
            TableProperties.WRITE_OBJECT_STORE_PARTITIONED_PATHS: (
                "true" if partitioned_paths else "false"
            ),
        },
    )
    df = pl.DataFrame(
        {
            "a": [1, 1, 2],
            "nested": [{"b": 11}, {"b": 12}, {"b": 21}],
            "value": [1, 2, 3],
        }
    )

    df.lazy().sink_iceberg(tbl, mode="append")

    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("value"), df)
    tasks = list(tbl.scan().plan_files())
    assert {(task.file.partition[0], task.file.partition[1]) for task in tasks} == {
        (1, 10),
        (2, 20),
    }
    file_paths = [task.file.file_path for task in tasks]
    assert len(file_paths) == 2
    assert len(file_paths) == len(set(file_paths))


@pytest.mark.write_disk
def test_sink_iceberg_object_storage_property_update(tmp_path: Path) -> None:
    from pyiceberg.table import TableProperties
    from pyiceberg.table.locations import load_location_provider

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={TableProperties.OBJECT_STORE_ENABLED: "true"},
    )

    pl.LazyFrame({"a": [1]}).sink_iceberg(tbl, mode="append")
    [first_path] = [task.file.file_path for task in tbl.scan().plan_files()]
    first_file_name = first_path.rsplit("/", 1)[-1]
    initial_location_provider = load_location_provider(
        tbl.metadata.location, tbl.metadata.properties
    )
    assert first_path == initial_location_provider.new_data_location(first_file_name)

    with tbl.transaction() as tx:
        tx.set_properties(
            {TableProperties.WRITE_OBJECT_STORE_PARTITIONED_PATHS: "false"}
        )

    pl.LazyFrame({"a": [2]}).sink_iceberg(tbl, mode="append")
    file_paths = {task.file.file_path for task in tbl.scan().plan_files()}
    assert len(file_paths) == 2
    assert first_path in file_paths
    [second_path] = file_paths - {first_path}
    second_file_name = second_path.rsplit("/", 1)[-1].split("-", 1)[1]
    updated_location_provider = load_location_provider(
        tbl.metadata.location, tbl.metadata.properties
    )
    assert second_path == updated_location_provider.new_data_location(second_file_name)

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("a"), pl.DataFrame({"a": [1, 2]})
    )


@pytest.mark.write_disk
def test_sink_iceberg_raises_on_static_table(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )

    err_cx = pytest.raises(
        TypeError,
        match=r"cannot sink to static Iceberg table.*class.*StaticTable.*class.*NoopCatalog",
    )

    with err_cx:
        IcebergSinkState.new(StaticTable.from_metadata(tbl.metadata_location))

    with err_cx:
        pl.LazyFrame({"a": 1}).sink_iceberg(
            StaticTable.from_metadata(tbl.metadata_location), mode="append"
        )

    with pytest.raises(TypeError, match="cannot use NoopCatalog with sink_iceberg"):
        pl.LazyFrame({"a": 1}).sink_iceberg(
            "namespace.table",
            catalog=StaticTable.from_metadata(tbl.metadata_location).catalog,
            mode="append",
        )


@pytest.mark.write_disk
def test_sink_iceberg_pickle(tmp_path: Path) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "a")),
    )

    sink_state = IcebergSinkState.new(tbl)
    sink_q = sink_state.attach_sink(pl.LazyFrame({"a": 1}))
    sink_q.collect()
    rdf = sink_state.commit_result_df.get()
    assert rdf is not None
    new_md_path = rdf.item(0, "metadata_path")

    tbl = sink_state.table()

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), pl.DataFrame({"a": 1}))
    assert new_md_path == tbl.metadata_location

    snapshot_properties = {"run-id": "pickled-run"}
    sink_state = IcebergSinkState.new(
        tbl,
        schema_mode="merge",
        snapshot_properties=snapshot_properties,
    )
    sink_q = sink_state.attach_sink(pl.LazyFrame({"a": 2, "b": "x"}))
    sink_q = pickle.loads(pickle.dumps(sink_q))
    sink_q.collect()

    new_tbl = catalog.load_table(tbl.name())
    new_md_path = new_tbl.metadata_location

    assert new_tbl.metadata_location != tbl.metadata_location

    tbl = new_tbl

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(),
        pl.DataFrame({"a": [2, 1], "b": ["x", None]}),
    )
    current_snapshot = tbl.current_snapshot()
    assert current_snapshot is not None
    assert current_snapshot.summary is not None
    summary_properties = current_snapshot.summary.additional_properties
    assert snapshot_properties.items() <= summary_properties.items()

    assert new_md_path == tbl.metadata_location


@pytest.mark.write_disk
def test_sink_iceberg_committed_snapshot_id(tmp_path: Path) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )

    sink_state = IcebergSinkState.new(tbl)
    sink_state.attach_sink(pl.LazyFrame({"a": 1})).collect()
    first_id = sink_state.committed_snapshot_id()
    assert first_id is not None

    pl.LazyFrame({"a": 2}).sink_iceberg(tbl, mode="append")

    tbl = catalog.load_table(tbl.name())
    assert first_id != tbl.metadata.current_snapshot_id
    assert_frame_equal(
        pl.scan_iceberg(tbl, snapshot_id=first_id).collect(), pl.DataFrame({"a": 1})
    )

    # A retried commit (e.g. on another process) lands nothing, and reports the
    # sink's own snapshot rather than the table's current one.
    retried = pickle.loads(pickle.dumps(sink_state))
    retried.commit([])
    assert retried.committed_snapshot_id() == first_id


def _sql_catalog(tmp_path: Path, **properties: Any) -> SqlCatalog:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
        **properties,
    )
    catalog.create_namespace("ns")
    catalog.create_table(("ns", "t"), IcebergSchema(NestedField(1, "a", LongType())))
    return catalog


def _capture_catalogs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The catalogs the sink loads its table from, after the plan round trip."""
    catalogs = []
    load_or_create = IcebergSinkState._load_or_create_table

    def capture(self: IcebergSinkState, catalog: Any) -> Any:
        catalogs.append(catalog)
        return load_or_create(self, catalog)

    monkeypatch.setattr(IcebergSinkState, "_load_or_create_table", capture)
    return catalogs


@pytest.mark.write_disk
def test_sink_iceberg_non_string_catalog_properties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # e.g. PyIceberg's `auth` config of a REST catalog (#30671)
    properties = {
        "auth": {"type": "noop", "scopes": ["a", None]},
        "n": 1,
        "f": 2.5,
        "b": True,
        "none": None,
        "big": 2**64 - 1,
    }
    catalog = _sql_catalog(tmp_path, **properties)
    catalogs = _capture_catalogs(monkeypatch)

    pl.LazyFrame({"a": [1]}).sink_iceberg(catalog.load_table("ns.t"), mode="append")
    # Locally, the caller's catalog is used.
    pl.LazyFrame({"a": [2]}).sink_iceberg("ns.t", catalog=catalog, mode="append")
    assert catalogs == [catalog]

    # A serialized sink rebuilds the catalog, from properties of the same types.
    q = IcebergSinkState.new("ns.t", catalog=catalog).attach_sink(
        pl.LazyFrame({"a": [3]})
    )
    pickle.loads(pickle.dumps(q)).collect()

    rebuilt = catalogs[1]
    assert rebuilt is not catalog
    assert {k: rebuilt.properties[k] for k in properties} == properties
    assert type(rebuilt.properties["n"]) is int
    assert type(rebuilt.properties["b"]) is bool
    assert type(rebuilt.properties["big"]) is int

    assert sorted(
        pl.scan_iceberg(catalog.load_table("ns.t")).collect()["a"].to_list()
    ) == [1, 2, 3]


@pytest.mark.write_disk
def test_sink_iceberg_sql_non_string_catalog_properties(tmp_path: Path) -> None:
    catalog = _sql_catalog(tmp_path, auth={"type": "noop"})
    with pl.SQLContext() as ctx:
        ctx.register_catalog("lake", catalog)
        ctx.execute("INSERT INTO lake.ns.t VALUES (1), (2)")
        ctx.execute("UPDATE lake.ns.t SET a = a + 10 WHERE a = 2")
        out = ctx.execute("SELECT a FROM lake.ns.t ORDER BY a", eager=True)
    assert out["a"].to_list() == [1, 12]


@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        (object(), "object"),
        (2**70, "int"),
        ((1, "a"), "tuple"),
        (HTTPStatus.OK, "http.HTTPStatus"),
        ("\ud800", "str"),
        (D("1.5"), "decimal.Decimal"),
        (float("nan"), "float"),
        (float("-inf"), "float"),
        (b"x", "bytes"),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_catalog_property_values_out_of_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: Any, type_name: str
) -> None:
    # Values that JSON can't carry: the dict is kept as it is in this process, and
    # refused with the key when the plan is serialized.
    catalog = _sql_catalog(tmp_path, nested={"value": value})
    config = IcebergCatalogConfig.from_catalog(catalog)
    q = IcebergSinkState.new("ns.t", catalog=config).attach_sink(
        pl.LazyFrame({"a": [1]})
    )

    for serialize in (q.serialize, partial(pickle.dumps, q)):
        with pytest.raises(
            pl.exceptions.ComputeError,
            match=rf"Iceberg property 'nested\.value' of type {re.escape(type_name)}",
        ):
            serialize()

    # Without a catalog instance, the sink rebuilds it from the same objects.
    catalogs = _capture_catalogs(monkeypatch)
    q.collect()
    assert catalogs[0].properties["nested"]["value"] is value
    assert pl.scan_iceberg(catalog.load_table("ns.t")).collect()["a"].to_list() == [1]


@pytest.mark.write_disk
def test_sink_iceberg_property_nesting_limit(tmp_path: Path) -> None:
    catalog = _sql_catalog(tmp_path)
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic

    with pytest.raises(TypeError, match="iceberg_storage_properties") as exc:
        pl.LazyFrame({"a": [1]}).sink_iceberg(
            catalog.load_table("ns.t"), mode="append", storage_options={"x": cyclic}
        )
    assert "'x' is nested deeper than 64 levels" in str(exc.value.__cause__)

    # A dotted key is named whole.
    with pytest.raises(TypeError) as exc:
        pl.LazyFrame({"a": [1]}).sink_iceberg(
            catalog.load_table("ns.t"),
            mode="append",
            storage_options={"s3.region": cyclic},
        )
    assert "'s3.region' is nested" in str(exc.value.__cause__)


@pytest.mark.write_disk
def test_sink_iceberg_table_with_out_of_tree_catalog_property(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The caller's table and catalog are used as they are, in this process.
    catalog = _sql_catalog(tmp_path, session=object())
    catalogs = _capture_catalogs(monkeypatch)
    pl.LazyFrame({"a": [1]}).sink_iceberg(catalog.load_table("ns.t"), mode="append")
    pl.LazyFrame({"a": [2]}).sink_iceberg("ns.t", catalog=catalog, mode="append")
    assert catalogs == [catalog]
    assert sorted(
        pl.scan_iceberg(catalog.load_table("ns.t")).collect()["a"].to_list()
    ) == [1, 2]


@pytest.mark.write_disk
def test_sink_iceberg_property_keys_must_be_distinct_str(tmp_path: Path) -> None:
    class Key(str):
        __hash__ = object.__hash__

        def __eq__(self, other: object) -> bool:
            return self is other

    catalog = _sql_catalog(tmp_path)
    tbl = catalog.load_table("ns.t")
    cases: list[tuple[Any, str]] = [
        ({"a": "1", Key("a"): "2"}, "duplicate Iceberg property key 'a'"),
        ({"a": {1: "x"}}, r"keys must be str: got int in 'a'"),
        ({1: "x"}, "keys must be str: got int at the top level"),
    ]
    for storage_options, match in cases:
        with pytest.raises(TypeError) as exc:
            pl.LazyFrame({"a": [1]}).sink_iceberg(
                tbl, mode="append", storage_options=storage_options
            )
        assert re.search(match, str(exc.value.__cause__)), exc.value.__cause__


@pytest.mark.write_disk
def test_sink_iceberg_storage_options_keep_types_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _sql_catalog(tmp_path)
    seen = []
    convert = IcebergSinkState._get_converted_storage_options

    def capture(self: IcebergSinkState) -> dict[str, Any]:
        seen.append(self.iceberg_storage_properties)
        return convert(self)

    monkeypatch.setattr(IcebergSinkState, "_get_converted_storage_options", capture)

    # `max_retries` must stay an int; of two aliases, the later one wins.
    storage_options = {"max_retries": 2, "s3.region": "first", "aws_region": "second"}
    pl.LazyFrame({"a": [1]}).sink_iceberg(
        catalog.load_table("ns.t"), mode="append", storage_options=storage_options
    )

    assert seen
    assert all(
        list(options.items()) == list(storage_options.items()) for options in seen
    )
    assert type(seen[-1]["max_retries"]) is int
    assert (
        convert(
            IcebergSinkState.new("ns.t", catalog=catalog, storage_options=seen[-1])
        )["aws_region"]
        == "second"
    )


@pytest.mark.parametrize(
    ("snapshot_properties", "match"),
    [
        ({"n": 1}, r"snapshot_properties\['n'\] must be a str mapped to a str"),
        ({1: "x"}, r"snapshot_properties\[1\] must be a str mapped to a str"),
        ([("n", "1")], "snapshot_properties must be a dict"),
    ],
)
@pytest.mark.write_disk
def test_sink_iceberg_snapshot_properties_must_be_strings(
    tmp_path: Path, snapshot_properties: Any, match: str
) -> None:
    catalog = _sql_catalog(tmp_path)
    tbl = catalog.load_table("ns.t")

    with pytest.raises(TypeError, match=match):
        pl.LazyFrame({"a": [1]}).sink_iceberg(
            tbl, mode="append", snapshot_properties=snapshot_properties
        )
    assert catalog.load_table("ns.t").current_snapshot() is None


class _NameMappingRefusingCatalog(SqlCatalog):  # type: ignore[misc]
    """Refuses to set the default name mapping, as Unity Catalog does."""

    def commit_table(self, table: Any, requirements: Any, updates: Any) -> Any:
        from pyiceberg.table.update import SetPropertiesUpdate

        for update in updates:
            if (
                isinstance(update, SetPropertiesUpdate)
                and "schema.name-mapping.default" in update.updates
            ):
                msg = "Table properties contain prohibited keys"
                raise pyiceberg.exceptions.BadRequestError(msg)
        return super().commit_table(table, requirements, updates)


def _name_mapping_refusing_catalog(tmp_path: Path) -> SqlCatalog:
    catalog = _NameMappingRefusingCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")
    return catalog


def _iceberg_rows(table: pyiceberg.table.Table) -> list[tuple[Any, ...]]:
    rows = pl.scan_iceberg(table).collect().sort("k").rows()
    # PyIceberg reads the same rows
    assert rows == pl.DataFrame(table.scan().to_arrow()).sort("k").rows()
    return rows


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "write",
    [
        "append",
        "overwrite",
        "filtered_overwrite",
        "partitioned",
        "dynamic_overwrite",
        "schema_merge",
        "schema_overwrite",
        "empty",
    ],
)
def test_sink_iceberg_leaves_name_mapping_unset(tmp_path: Path, write: str) -> None:
    # Data files carry field IDs, so a commit doesn't need to add a name mapping
    catalog = _name_mapping_refusing_catalog(tmp_path)
    spec = (
        PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "k"))
        if write in ("partitioned", "dynamic_overwrite")
        else PartitionSpec()
    )
    table = catalog.create_table(
        ("ns", "t"),
        IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
        partition_spec=spec,
    )
    lf = pl.LazyFrame({"k": [1, 2], "v": ["a", "b"]})
    expected: list[tuple[Any, ...]] = [(1, "a"), (2, "b")]
    if write == "filtered_overwrite":
        # rewrites the file holding k = 2, keeping k = 1
        lf.sink_iceberg(table, mode="append")
        pl.LazyFrame({"k": [2], "v": ["c"]}).sink_iceberg(
            table, mode="overwrite", overwrite_filter=pl.col("k") == 2
        )
        expected = [(1, "a"), (2, "c")]
    elif write == "schema_overwrite":
        lf.sink_iceberg(table, mode="append")
        pl.LazyFrame({"k": [3], "w": [True]}).sink_iceberg(
            table, mode="overwrite", schema_mode="overwrite"
        )
        expected = [(3, True)]
    elif write == "empty":
        lf.clear().sink_iceberg(table, mode="append")
        expected = []
    elif write == "dynamic_overwrite":
        lf.sink_iceberg(table, mode="append")
        pl.LazyFrame({"k": [2], "v": ["c"]}).sink_iceberg(
            table, mode="overwrite", partition_overwrite="dynamic"
        )
        expected = [(1, "a"), (2, "c")]
    elif write == "schema_merge":
        lf.sink_iceberg(table, mode="append")
        pl.LazyFrame({"k": [3], "v": ["c"], "w": [True]}).sink_iceberg(
            table, mode="append", schema_mode="merge"
        )
        expected = [(1, "a", None), (2, "b", None), (3, "c", True)]
    elif write == "overwrite":
        pl.LazyFrame({"k": [9], "v": ["z"]}).sink_iceberg(table, mode="append")
        lf.sink_iceberg(table, mode="overwrite")
    else:
        lf.sink_iceberg(table, mode="append")

    table = catalog.load_table(("ns", "t"))
    assert "schema.name-mapping.default" not in table.properties
    assert _iceberg_rows(table) == expected


@pytest.mark.write_disk
def test_sql_catalog_writes_leave_name_mapping_unset(tmp_path: Path) -> None:
    catalog = _name_mapping_refusing_catalog(tmp_path)
    with pl.SQLContext() as ctx:
        ctx.register_catalog("lake", catalog, default_namespace="ns", default=True)
        ctx.execute("CREATE TABLE t (k BIGINT, v VARCHAR)")
        ctx.execute("INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')")
        ctx.execute("UPDATE t SET v = 'B' WHERE k = 2")
        ctx.execute("DELETE FROM t WHERE k = 3")
        ctx.execute(
            "MERGE INTO t USING (SELECT 4 AS k, 'd' AS v) AS s ON t.k = s.k "
            "WHEN NOT MATCHED THEN INSERT VALUES (s.k, s.v)"
        )
        ctx.execute("CREATE TABLE t2 AS SELECT * FROM t")
    for name in ("t", "t2"):
        table = catalog.load_table(("ns", name))
        assert "schema.name-mapping.default" not in table.properties
        assert _iceberg_rows(table) == [(1, "a"), (2, "B"), (4, "d")]


def _arrow_field_ids(schema: pa.Schema) -> dict[str, int]:
    """Field IDs of an Arrow schema, nested fields included, by path."""

    def walk(field: pa.Field, path: str) -> dict[str, int]:
        out = {path: int(field.metadata[b"PARQUET:field_id"])}
        if pa.types.is_struct(field.type):
            for child in field.type:
                out |= walk(child, f"{path}.{child.name}")
        elif pa.types.is_map(field.type):
            out |= walk(field.type.key_field, f"{path}.key")
            out |= walk(field.type.item_field, f"{path}.value")
        elif pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
            out |= walk(field.type.value_field, f"{path}[]")
        return out

    return {k: v for f in schema for k, v in walk(f, f.name).items()}


@pytest.mark.write_disk
def test_sink_iceberg_data_files_carry_field_ids(tmp_path: Path) -> None:
    from pyiceberg.io.pyarrow import schema_to_pyarrow

    table, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(
                2,
                "s",
                StructType(
                    NestedField(3, "a", LongType()), NestedField(4, "b", StringType())
                ),
            ),
            NestedField(5, "l", ListType(6, LongType())),
            NestedField(7, "m", MapType(8, StringType(), 9, LongType())),
        ),
    )
    entries = pl.List(pl.Struct({"key": pl.String, "value": pl.Int64}))
    pl.LazyFrame(
        {
            "k": [1],
            "s": [{"a": 1, "b": "x"}],
            "l": [[1, 2]],
            "m": [[{"key": "x", "value": 1}]],
        },
        schema_overrides={
            "s": pl.Struct({"a": pl.Int64, "b": pl.String}),
            "m": entries,
        },
    ).sink_iceberg(table, mode="append")
    # a new column, nested, through schema evolution
    pl.LazyFrame(
        {"k": [2], "s": [{"a": 2, "b": "y"}], "l": [[3]], "t": [{"c": 1.5}]}
    ).sink_iceberg(table, mode="append", schema_mode="merge")

    table = table.refresh()
    expected = _arrow_field_ids(schema_to_pyarrow(table.schema()))
    paths = table.inspect.files().column("file_path").to_pylist()
    got = [_arrow_field_ids(pq.read_schema(p.removeprefix("file://"))) for p in paths]
    assert len(got) == 2
    # every column of every file, nested ones included, has the table's field ID
    for ids in got:
        assert ids == {k: v for k, v in expected.items() if k in ids}
    assert any({"m.key", "m.value"} <= ids.keys() for ids in got)
    assert any({"t", "t.c"} <= ids.keys() for ids in got)
    assert "schema.name-mapping.default" not in table.properties


@pytest.mark.write_disk
def test_sink_iceberg_without_name_mapping_rename_and_reuse(tmp_path: Path) -> None:
    # Columns resolve by field ID: a renamed column keeps its values, and a new
    # column reusing the old name doesn't read them
    table, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
    )
    pl.LazyFrame({"k": [1], "v": ["a"]}).sink_iceberg(table, mode="append")
    with table.update_schema() as update:
        update.rename_column("v", "w")
    with table.update_schema() as update:
        update.add_column("v", StringType())
    table = table.refresh()
    pl.LazyFrame({"k": [2], "w": ["b"], "v": ["c"]}).sink_iceberg(table, mode="append")
    table = table.refresh()
    assert "schema.name-mapping.default" not in table.properties
    assert _iceberg_rows(table) == [(1, "a", None), (2, "b", "c")]


@pytest.mark.write_disk
def test_sink_iceberg_keeps_name_mapping_of_imported_files(tmp_path: Path) -> None:
    # `add_files` sets a name mapping for files without field IDs; sinks keep it
    table, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
    )
    path = tmp_path / "imported.parquet"
    pq.write_table(pa.table({"k": [1], "v": ["a"]}), path)
    table.add_files([format_file_uri_iceberg(path)])
    table = table.refresh()
    mapping = table.properties["schema.name-mapping.default"]

    pl.LazyFrame({"k": [2], "v": ["b"]}).sink_iceberg(table, mode="append")
    table = table.refresh()
    assert table.properties["schema.name-mapping.default"] == mapping
    assert _iceberg_rows(table) == [(1, "a"), (2, "b")]


@pytest.mark.write_disk
def test_sink_iceberg__attach_resolved_sink_deferred_to_ir_resolution(
    tmp_path: Path,
) -> None:
    sink_state = IcebergSinkState.new(
        "x.x",
        catalog=SqlCatalog(
            "default",
            uri="sqlite:///:memory:",
            warehouse=format_file_uri_iceberg(tmp_path / "catalog"),
        ),
    )
    q = sink_state.attach_sink(pl.LazyFrame())

    with pytest.raises(pyiceberg.exceptions.NoSuchTableError):
        q.collect()


@pytest.mark.write_disk
def test_sink_iceberg_internal_path_provider(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [None, ""]})

    df.lazy().sink_parquet(
        pl.PartitionBy(
            tmp_path / "keyed",
            file_path_provider=PlIcebergPathProviderConfig(),
            key="a",
        )
    )

    assert_frame_equal(
        pl.scan_parquet(tmp_path / "keyed").sort("*").collect(),
        df,
    )

    assert (
        _expand_paths(tmp_path / "keyed")
        .with_columns(
            part_prefix=pl.col("path").str.extract(r"/\w{32}(\w{32})00000000\.parquet$")
        )
        .select(
            (pl.col("part_prefix").len() == 2)
            & (pl.col("part_prefix").null_count() == 0)
            & (pl.col("part_prefix").n_unique() == 1)
        )
        .collect()
        .item()
    )

    df.lazy().sink_parquet(
        pl.PartitionBy(
            tmp_path / "max-rows",
            file_path_provider=PlIcebergPathProviderConfig(
                object_storage_partitioned_paths=True
            ),
            max_rows_per_file=1,
        )
    )

    assert_frame_equal(
        pl.scan_parquet(tmp_path / "max-rows").sort("*").collect(),
        df,
    )

    assert (
        _expand_paths(tmp_path / "max-rows/**/*.parquet")
        .with_columns(
            part_prefix=pl.col("path").str.extract(
                r"/[01]{4}/[01]{4}/[01]{4}/[01]{8}/(\w{32})0000000[01]\.parquet$"
            ),
        )
        .select(
            (pl.col("part_prefix").len() == 2)
            & (pl.col("part_prefix").null_count() == 0)
            & (pl.col("part_prefix").n_unique() == 1)
        )
        .collect()
        .item()
    )


@pytest.mark.write_disk
def test_iceberg_dataset_does_not_pickle_table_object(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "row_index", IntegerType()),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    df = pl.DataFrame(
        {"row_index": [0, 1, 2, 3, 4]},
        schema={"row_index": pl.Int32},
    )

    df.write_iceberg(tbl, mode="append")

    dataset = new_iceberg_scan_resolver(tbl)

    assert dataset.table.table_.get() is not None
    dataset = pickle.loads(pickle.dumps(dataset))
    assert dataset.table.table_.get() is None

    assert_frame_equal(dataset.to_dataset_scan()[0].collect(), df)


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.filterwarnings("ignore:Delete operation did not match any records")
@pytest.mark.filterwarnings(
    "ignore:Iceberg does not have a dictionary type. <class 'pyarrow.lib.DictionaryType'> will be inferred as large_string on read."
)
def test_write_iceberg(df: pl.DataFrame, tmp_path: Path) -> None:
    # time64[ns] type is currently not supported in pyiceberg.
    # https://github.com/apache/iceberg-python/issues/1169
    df = df.drop("time", "cat", "enum")

    # in-memory catalog
    catalog = SqlCatalog(
        "default", uri="sqlite:///:memory:", warehouse=format_file_uri_iceberg(tmp_path)
    )
    catalog.create_namespace("foo")
    table = catalog.create_table(
        "foo.bar",
        schema=df.to_arrow().schema,
    )

    df.write_iceberg(table, mode="overwrite")
    actual = pl.scan_iceberg(table).collect()

    assert_frame_equal(df, actual)

    # append on top of already written data, expecting twice the data
    df.write_iceberg(table, mode="append")
    # double the `df` by vertically stacking the dataframe on top of itself
    expected = df.vstack(df)
    actual = pl.scan_iceberg(table).collect()
    assert_frame_equal(expected, actual, check_dtypes=False)


@pytest.mark.write_disk
def test_write_iceberg_required_columns(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default", uri="sqlite:///:memory:", warehouse=format_file_uri_iceberg(tmp_path)
    )
    catalog.create_namespace("ns")
    tbl = catalog.create_table(
        "ns.t",
        IcebergSchema(
            NestedField(1, "id", LongType(), required=True),
            NestedField(2, "v", LongType(), required=False),
        ),
    )

    pl.DataFrame({"id": [1, 2], "v": [None, 2]}).write_iceberg(tbl, mode="append")
    # the null is outside the slice
    pl.DataFrame({"id": [None, 3], "v": [3, 3]}).slice(1).write_iceberg(
        tbl, mode="append"
    )
    pl.DataFrame({"id": [4]}).write_iceberg(tbl, mode="append")
    with pytest.raises(pl.exceptions.SchemaError, match="column 'id' contains nulls"):
        pl.DataFrame({"id": [None, 5]}).write_iceberg(tbl, mode="append")

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect().sort("id"),
        pl.DataFrame({"id": [1, 2, 3, 4], "v": [None, 2, 3, None]}),
    )

    pl.DataFrame({"id": [6], "v": [6]}).write_iceberg(tbl, mode="overwrite")
    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(), pl.DataFrame({"id": [6], "v": [6]})
    )


@pytest.mark.write_disk
def test_scan_iceberg_row_index_renamed(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "row_index", IntegerType()),
            NestedField(2, "file_path", StringType()),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame(
        {"row_index": [0, 1, 2, 3, 4], "file_path": None},
        schema={"row_index": pl.Int32, "file_path": pl.String},
    ).write_iceberg(tbl, mode="append")

    with tbl.update_schema() as sch:
        sch.rename_column("row_index", "row_index_in_file")
        sch.rename_column("file_path", "file_path_in_file")

    file_paths = [
        _normalize_windows_iceberg_file_uri(x.file.file_path)
        for x in tbl.scan().plan_files()
    ]
    assert len(file_paths) == 1

    q = pl.scan_parquet(
        file_paths,
        schema={
            "row_index_in_file": pl.Int32,
            "file_path_in_file": pl.String,
        },
        _column_mapping=(
            "iceberg-column-mapping",
            new_iceberg_scan_resolver(tbl).table.arrow_schema(),
        ),
        include_file_paths="file_path",
        row_index_name="row_index",
        row_index_offset=3,
    )

    assert_frame_equal(
        q.collect().with_columns(normalize_path_separator_pl(pl.col("file_path"))),
        pl.DataFrame(
            {
                "row_index": [3, 4, 5, 6, 7],
                "row_index_in_file": [0, 1, 2, 3, 4],
                "file_path_in_file": None,
                "file_path": file_paths[0],
            },
            schema={
                "row_index": pl.get_index_type(),
                "row_index_in_file": pl.Int32,
                "file_path_in_file": pl.String,
                "file_path": pl.String,
            },
        ),
    )


@pytest.mark.write_disk
def test_scan_iceberg_table_name(tmp_path: Path) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
        ),
    )

    pl.DataFrame({"a": 1}).lazy().sink_iceberg(tbl, mode="append")
    pl.DataFrame({"a": 2}).lazy().sink_iceberg(
        ".".join(tbl.name()),
        mode="append",
        catalog=catalog,
    )

    tbl = catalog.load_table(tbl.name())

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(),
        pl.DataFrame({"a": [2, 1]}),
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl.metadata_location).collect(),
        pl.DataFrame({"a": [2, 1]}),
    )

    assert_frame_equal(
        pl.scan_iceberg(".".join(tbl.name()), catalog=catalog).collect(),
        pl.DataFrame({"a": [2, 1]}),
    )


@pytest.mark.write_disk
def test_scan_iceberg_current_snapshot_missing(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(pa.table({"a": [1, 2, 3]}))
    path = Path(tbl.metadata_location.removeprefix("file:").removeprefix("//"))
    metadata = json.loads(path.read_text())
    metadata.pop("refs")

    def scan(current_snapshot_id: int) -> pl.DataFrame:
        metadata["current-snapshot-id"] = current_snapshot_id
        # A new path: metadata files are cached.
        location = path.with_name(f"{uuid.uuid4()}.metadata.json")
        location.write_text(json.dumps(metadata))
        return pl.scan_iceberg(str(location)).collect()

    # `-1` means no current snapshot.
    assert scan(-1).shape == (0, 1)
    with pytest.raises(
        pl.exceptions.ComputeError, match="current snapshot 1234 not found"
    ):
        scan(1234)


def test_scan_iceberg_rejects_snapshot_id_with_incremental_range() -> None:
    with pytest.raises(ValueError, match="cannot combine `snapshot_id`"):
        pl.scan_iceberg(
            "/tmp/metadata.json",
            snapshot_id=1,
            from_snapshot_id_exclusive=2,
        )


def test_scan_iceberg_rejects_ref_of_other_type() -> None:
    with pytest.raises(TypeError, match="`ref` must be a string, got 'int'"):
        pl.scan_iceberg("/tmp/metadata.json", ref=42)  # type: ignore[arg-type]


@pytest.mark.write_disk
def test_new_pyiceberg_scan_forwards_incremental_range(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
    )
    sentinel = object()
    captured: dict[str, Any] = {}

    def incremental_append_scan(table: Any, **kwargs: Any) -> object:
        assert table is tbl
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(
        pyiceberg.table.Table,
        "incremental_append_scan",
        incremental_append_scan,
    )

    result = _new_pyiceberg_scan(
        tbl,
        snapshot_id=None,
        from_snapshot_id_exclusive=10,
        to_snapshot_id_inclusive=20,
        selected_fields=("a",),
        limit=3,
    )

    assert result is sentinel
    assert captured == {
        "from_snapshot_id_exclusive": 10,
        "to_snapshot_id_inclusive": 20,
        "selected_fields": ("a",),
        "limit": 3,
    }


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", ["native", "pyiceberg"])
def test_scan_iceberg_incremental_append_range(
    tmp_path: Path,
    reader_override: str,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
    )

    tbl.append(pa.table({"a": [1]}))
    first_snapshot = tbl.current_snapshot()
    assert first_snapshot is not None

    tbl.append(pa.table({"a": [2, 3]}))
    second_snapshot = tbl.current_snapshot()
    assert second_snapshot is not None

    query = (
        pl.scan_iceberg(
            tbl,
            from_snapshot_id_exclusive=first_snapshot.snapshot_id,
            to_snapshot_id_inclusive=second_snapshot.snapshot_id,
            reader_override=reader_override,  # type: ignore[arg-type]
        )
        .filter(pl.col("a") > 2)
        .limit(1)
    )
    assert_frame_equal(query.collect(), pl.DataFrame({"a": [3]}))

    tbl.append(pa.table({"a": [4]}))
    assert_frame_equal(query.collect(), pl.DataFrame({"a": [3]}))


@pytest.mark.write_disk
def test_scan_iceberg_incremental_append_tracks_current_snapshot(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
    )

    tbl.append(pa.table({"a": [1]}))
    first_snapshot = tbl.current_snapshot()
    assert first_snapshot is not None

    query = pl.scan_iceberg(
        tbl,
        from_snapshot_id_exclusive=first_snapshot.snapshot_id,
    )

    tbl.append(pa.table({"a": [2]}))
    assert_frame_equal(query.collect(), pl.DataFrame({"a": [2]}))

    tbl.append(pa.table({"a": [3]}))
    assert_frame_equal(query.collect().sort("a"), pl.DataFrame({"a": [2, 3]}))


@pytest.mark.write_disk
def test_scan_iceberg_polars_storage_options_keys(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "row_index", IntegerType()),
            NestedField(2, "file_path", StringType()),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame(
        {"row_index": [0, 1, 2, 3, 4], "file_path": None},
        schema={"row_index": pl.Int32, "file_path": pl.String},
    ).write_iceberg(tbl, mode="append")

    capfd.readouterr()

    pl.scan_iceberg(
        tbl,
        storage_options={
            "file_cache_ttl": 7,
            "max_retries": 3,
            "retry_timeout_ms": 9873,
            "retry_init_backoff_ms": 9874,
            "retry_max_backoff_ms": 9875,
            "retry_base_multiplier": 3.14159,
        },
    ).collect()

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


def _vended_table(
    tmp_path: Path, catalog_properties: dict[str, str], scheme: str
) -> tuple[pyiceberg.table.Table, SqlCatalog]:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        catalog_properties=catalog_properties,
    )
    # Credentials are renewed for the cloud of the table's location only.
    tbl.metadata_location = f"{scheme}://bucket/t.metadata.json"
    tbl.metadata = tbl.metadata.model_copy(update={"location": f"{scheme}://bucket/t"})
    return tbl, catalog


@pytest.mark.write_disk
def test_scan_iceberg_native_unsupported_io_properties(tmp_path: Path) -> None:
    # Remote signing is unsupported by object store, for tables on S3.
    tbl, _ = _vended_table(
        tmp_path, {"s3.signer": "S3V4RestSigner", "s3.region": "eu-west-1"}, "s3"
    )
    resolver = new_iceberg_scan_resolver(tbl)

    # The catalog's FileIO properties are ignored; the user's options are used alone.
    scan_data = resolver._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options is None
    assert scan_data.credential_provider == "auto"

    resolver.table.iceberg_storage_properties = {"s3.region": "us-east-1"}
    scan_data = resolver._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options == {"aws_region": "us-east-1"}

    # Forcing the native reader is not an error either.
    resolver.reader_override = "native"
    assert isinstance(resolver._to_dataset_scan_impl(), _NativeIcebergScanData)


def _gcs_vended_properties(token: str, expires_at: int) -> dict[str, str]:
    return {
        "gcs.oauth2.token": token,
        "gcs.oauth2.token-expires-at": str(expires_at * 1000),
    }


def _native_credential_provider(tbl: pyiceberg.table.Table) -> Any:
    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    # Renewed credentials are not passed as fixed values.
    assert scan_data.storage_options is None
    assert isinstance(scan_data.credential_provider, CredentialProviderBuilder)
    return scan_data.credential_provider.build_credential_provider()


class _Clock:
    def __init__(self, now: int) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def _fixed_clock(plmonkeypatch: PlMonkeyPatch, now: int) -> _Clock:
    """Stop the clock of the credential renewals at `now`."""
    import polars.io.iceberg._credentials as credentials

    clock = _Clock(now)
    plmonkeypatch.setattr(credentials, "_now", clock)
    return clock


@pytest.mark.write_disk
def test_scan_iceberg_renews_vended_credentials(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    now = int(datetime.now().timestamp())
    clock = _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )
    provider = _native_credential_provider(tbl)

    # Renewed a minute before they expire.
    assert provider() == ({"bearer_token": "t1"}, now + 3600 - 60)

    # By reloading the table from the catalog.
    catalog.properties.update(_gcs_vended_properties("t2", now + 7200))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t2"}, now + 7200 - 60)

    # Credentials expiring within the minute are used until they expire.
    clock.now += 60
    catalog.properties.update(_gcs_vended_properties("t3", clock.now + 30))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t3"}, clock.now + 30)

    # Cleared right after a renewal (rejected by the object store): renewed again.
    catalog.properties.update(_gcs_vended_properties("t4", now + 7200))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t4"}, now + 7200 - 60)


@pytest.mark.write_disk
def test_scan_iceberg_pickled_vended_credential_provider(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    now = int(datetime.now().timestamp())
    _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )
    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    catalog.properties.update(_gcs_vended_properties("t2", now + 7200))

    # Other processes start with the scan's credentials, without a catalog request.
    builder = pickle.loads(pickle.dumps(scan_data.credential_provider))
    assert isinstance(scan_data.credential_provider, CredentialProviderBuilder)
    # And share its object store.
    assert (
        builder.stable_cache_key() == scan_data.credential_provider.stable_cache_key()
    )
    provider = builder.build_credential_provider()
    assert provider() == ({"bearer_token": "t1"}, now + 3600 - 60)

    # They renew them with a catalog created from its configuration.
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t2"}, now + 7200 - 60)


@pytest.mark.write_disk
def test_scan_iceberg_vended_credentials_renewal_error(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    now = int(datetime.now().timestamp())
    clock = _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )
    provider = _native_credential_provider(tbl)

    def unreachable(identifier: Any) -> Any:
        msg = "catalog unreachable"
        raise ConnectionError(msg)

    plmonkeypatch.setattr(catalog, "load_table", unreachable)

    # The last credentials are used while they are valid, and the renewal retried.
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t1"}, now + 10)

    clock.now = now + 3600
    provider.clear_cached_credentials()
    with pytest.raises(ConnectionError, match="catalog unreachable"):
        provider()


@pytest.mark.write_disk
def test_scan_iceberg_renews_vended_credentials_by_catalog_name(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from polars.io.iceberg import _catalog_resolver
    from polars.io.iceberg._dataset import IcebergCatalogTableDescriptor

    now = int(datetime.now().timestamp())
    _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )
    names = []

    def resolve(name: str) -> SqlCatalog:
        names.append(name)
        return catalog

    plmonkeypatch.setattr(_catalog_resolver, "ICEBERG_CATALOG_RESOLVER", resolve)

    resolver = new_iceberg_scan_resolver(tbl)
    resolver.table.table_descriptor_ = IcebergCatalogTableDescriptor(
        table_identifier=tbl.name(), catalog_config="sales"
    )
    scan_data = resolver._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    builder = scan_data.credential_provider
    assert isinstance(builder, CredentialProviderBuilder)

    # Only the catalog's name is carried, as by the scan.
    pickled = pickle.dumps(builder)
    assert b"sales" in pickled
    assert b"sqlite" not in pickled
    assert b"SqlCatalog" not in pickled

    # Renewals resolve it.
    provider: Any = builder.build_credential_provider()
    catalog.properties.update(_gcs_vended_properties("t2", now + 7200))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t2"}, now + 7200 - 60)
    assert names == ["sales"]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("scheme", "properties", "credentials"),
    [
        (
            "s3",
            {
                "s3.access-key-id": "key",
                "s3.secret-access-key": "secret",
                "s3.session-token": "session",
                "s3.session-token-expires-at-ms": "{expires_at_ms}",
            },
            {
                "aws_access_key_id": "key",
                "aws_secret_access_key": "secret",
                "aws_session_token": "session",
            },
        ),
        (
            "abfss",
            {
                "adls.sas-token": "sas",
                "adls.sas-token-expires-at-ms": "{expires_at_ms}",
            },
            {"sas_token": "sas"},
        ),
        (
            "gs",
            {
                "gcs.oauth2.token": "t1",
                "gcs.oauth2.token-expires-at": "{expires_at_ms}",
                # Another cloud's, expired.
                "s3.session-token-expires-at-ms": "1000",
            },
            {"bearer_token": "t1"},
        ),
    ],
)
def test_scan_iceberg_renews_vended_credentials_of_any_storage(
    tmp_path: Path, scheme: str, properties: dict[str, str], credentials: dict[str, str]
) -> None:
    now = int(datetime.now().timestamp())
    tbl, _ = _vended_table(
        tmp_path,
        {k: v.format(expires_at_ms=(now + 3600) * 1000) for k, v in properties.items()},
        scheme,
    )

    assert _native_credential_provider(tbl)() == (credentials, now + 3600 - 60)


@pytest.mark.write_disk
def test_scan_iceberg_renews_expired_vended_credentials(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    now = int(datetime.now().timestamp())
    _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(tmp_path, _gcs_vended_properties("t1", now - 1), "gs")
    catalog.properties.update(_gcs_vended_properties("t2", now + 3600))

    provider = _native_credential_provider(tbl)
    assert provider() == ({"bearer_token": "t2"}, now + 3600 - 60)

    # Vended expired again: retried a while later, not on every request.
    catalog.properties.update(_gcs_vended_properties("t3", now - 1))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t3"}, now + 10)


@pytest.mark.write_disk
def test_scan_iceberg_renews_vended_credentials_with_load_credentials(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    now = int(datetime.now().timestamp())
    _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )
    calls = []

    def load_credentials(identifier: Any, location: str) -> dict[str, str]:
        calls.append((identifier, location))
        return _gcs_vended_properties("t2", now + 7200)

    plmonkeypatch.setattr(catalog, "load_credentials", load_credentials, raising=False)
    provider = _native_credential_provider(tbl)
    provider.clear_cached_credentials()

    assert provider() == ({"bearer_token": "t2"}, now + 7200 - 60)
    # For the data path: catalogs match the location by prefix.
    assert calls == [(tbl.name(), "gs://bucket/t/data/")]

    # Catalogs whose server does not support the endpoint reload the table.
    def unsupported(identifier: Any, location: str) -> dict[str, str]:
        raise NotImplementedError

    plmonkeypatch.setattr(catalog, "load_credentials", unsupported)
    catalog.properties.update(_gcs_vended_properties("t3", now + 3600))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t3"}, now + 3600 - 60)

    # As do credentials vended without an expiry, which could not be renewed.
    def without_expiry(identifier: Any, location: str) -> dict[str, str]:
        return {"gcs.oauth2.token": "no-expiry"}

    plmonkeypatch.setattr(catalog, "load_credentials", without_expiry)
    catalog.properties.update(_gcs_vended_properties("t4", now + 7200))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t4"}, now + 7200 - 60)

    # And an endpoint that fails.
    def failing(identifier: Any, location: str) -> dict[str, str]:
        msg = "credentials endpoint failed"
        raise ConnectionError(msg)

    plmonkeypatch.setattr(catalog, "load_credentials", failing)
    catalog.properties.update(_gcs_vended_properties("t5", now + 3600))
    provider.clear_cached_credentials()
    assert provider() == ({"bearer_token": "t5"}, now + 3600 - 60)


@pytest.mark.write_disk
def test_scan_iceberg_fixed_vended_credentials(tmp_path: Path) -> None:
    now = int(datetime.now().timestamp())
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    (tmp_path / "d").mkdir()

    # Without an expiry.
    tbl, _ = _vended_table(tmp_path / "a", {"gcs.oauth2.token": "t1"}, "gs")
    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options == {"bearer_token": "t1"}
    assert scan_data.credential_provider == "auto"

    # Replaced by the user's.
    tbl, catalog = _vended_table(
        tmp_path / "b", _gcs_vended_properties("t1", now + 3600), "gs"
    )
    resolver = new_iceberg_scan_resolver(tbl)
    resolver.table.iceberg_storage_properties = {"gcs.oauth2.token": "user-token"}
    scan_data = resolver._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options == {"bearer_token": "user-token"}
    assert scan_data.credential_provider == "auto"

    # Of a table without a catalog.
    static_table = StaticTable.from_metadata(
        catalog.load_table(tbl.name()).metadata_location,
        _gcs_vended_properties("t1", now + 3600),
    )
    static_table.metadata_location = "gs://bucket/t.metadata.json"
    static_table.metadata = tbl.metadata
    scan_data = new_iceberg_scan_resolver(static_table)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options == {"bearer_token": "t1"}
    assert scan_data.credential_provider == "auto"

    # Of another cloud than the table's: not used at all.
    tbl, _ = _vended_table(
        tmp_path / "c", _gcs_vended_properties("t1", now + 3600), "s3"
    )
    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options is None
    assert scan_data.credential_provider == "auto"

    # With an expiry that is not a timestamp.
    tbl, _ = _vended_table(
        tmp_path / "d",
        {"gcs.oauth2.token": "t1", "gcs.oauth2.token-expires-at": "soon"},
        "gs",
    )
    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options == {"bearer_token": "t1"}
    assert scan_data.credential_provider == "auto"


@pytest.mark.write_disk
def test_scan_iceberg_vended_credential_provider_cache_key(tmp_path: Path) -> None:
    now = int(datetime.now().timestamp())
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    tbl, _ = _vended_table(
        tmp_path / "a", _gcs_vended_properties("t1", now + 3600), "gs"
    )
    other, _ = _vended_table(
        tmp_path / "b", _gcs_vended_properties("t1", now + 3600), "gs"
    )

    def cache_key(tbl: pyiceberg.table.Table) -> bytes:
        scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
        assert isinstance(scan_data, _NativeIcebergScanData)
        assert isinstance(scan_data.credential_provider, CredentialProviderBuilder)
        return scan_data.credential_provider.stable_cache_key()

    # Scans of the same table share the object store (and its credentials).
    assert cache_key(tbl) == cache_key(tbl)
    assert cache_key(tbl) != cache_key(other)

    # Keyed on the table, not on the scan's first data file (which pruning changes).
    from polars.io.iceberg._credentials import renewing_credential_provider
    from polars.io.iceberg._plugin import _data_location

    _, builder = renewing_credential_provider(
        tbl, {"bearer_token": "t1"}, None, _data_location(tbl)
    )
    assert isinstance(builder, CredentialProviderBuilder)
    assert cache_key(tbl) == builder.stable_cache_key()


@pytest.mark.write_disk
def test_scan_iceberg_vended_credential_provider_cache_key_expiry(
    tmp_path: Path,
) -> None:
    now = int(datetime.now().timestamp())
    tbl, _ = _vended_table(tmp_path, {}, "gs")

    def cache_key(token: str, expires_at: int) -> bytes:
        # As vended at the table's load: not part of the catalog's properties.
        tbl.io.properties = _gcs_vended_properties(token, expires_at)
        scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
        assert isinstance(scan_data, _NativeIcebergScanData)
        assert isinstance(scan_data.credential_provider, CredentialProviderBuilder)
        return scan_data.credential_provider.stable_cache_key()

    # The same credentials vended with a later expiry share the object store.
    assert cache_key("t1", now + 3600) == cache_key("t1", now + 3605)
    # Other credentials (a caller with different access) do not.
    assert cache_key("t1", now + 3600) != cache_key("t2", now + 3600)


@pytest.mark.write_disk
def test_iceberg_catalog_table_descriptor_reuses_catalog(tmp_path: Path) -> None:
    from pyiceberg.catalog.noop import NoopCatalog

    from polars.io.iceberg._dataset import (
        IcebergCatalogConfig,
        IcebergCatalogTableDescriptor,
    )

    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )

    # Constructed from the configuration, then reused: SqlCatalog is thread-safe.
    descriptor = IcebergCatalogTableDescriptor(
        table_identifier=tbl.name(),
        catalog_config=IcebergCatalogConfig.from_catalog(catalog),
    )
    constructed = descriptor.catalog()
    assert isinstance(constructed, SqlCatalog)
    assert constructed is not catalog
    assert descriptor.catalog() is constructed

    # A given instance is used as is.
    descriptor = IcebergCatalogTableDescriptor(
        table_identifier=tbl.name(),
        catalog_config=IcebergCatalogConfig.from_catalog(catalog),
        catalog_=NoPickleOption(catalog),
    )
    assert descriptor.catalog() is catalog

    # Catalogs that are not thread-safe are constructed per use.
    descriptor = IcebergCatalogTableDescriptor(
        table_identifier=tbl.name(),
        catalog_config=IcebergCatalogConfig.from_catalog(NoopCatalog("noop")),
    )
    assert descriptor.catalog() is not descriptor.catalog()


@pytest.mark.write_disk
def test_scan_iceberg_renews_only_provider_credentials(tmp_path: Path) -> None:
    now = int(datetime.now().timestamp())
    tbl, _ = _vended_table(
        tmp_path,
        {
            "adls.sas-token": "sas",
            "adls.sas-token-expires-at-ms": str((now + 3600) * 1000),
            # Not renewed: the credential provider cannot return it.
            "adls.client-secret": "secret",
        },
        "abfss",
    )
    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl()
    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.storage_options == {"azure_storage_client_secret": "secret"}
    assert isinstance(scan_data.credential_provider, CredentialProviderBuilder)
    provider = scan_data.credential_provider.build_credential_provider()
    assert provider is not None
    assert provider() == ({"sas_token": "sas"}, now + 3600 - 60)


@pytest.mark.parametrize(
    ("properties", "location", "expected"),
    [
        # The token of the URL's account, whatever its endpoint.
        (
            {
                "adls.sas-token.other.dfs.core.windows.net": "other",
                "adls.sas-token.acct.dfs.core.windows.net": "sas",
            },
            "abfss://c@acct.dfs.core.windows.net/t",
            {"azure_storage_sas_key": "sas"},
        ),
        (
            {"adls.sas-token.acct.dfs.core.windows.net": "sas"},
            "wasbs://c@ACCT.blob.core.windows.net/t",
            {"azure_storage_sas_key": "sas"},
        ),
        # Without an account in the URL, that of `adls.account-name`.
        (
            {
                "adls.account-name": "acct",
                "adls.sas-token.acct.dfs.core.windows.net": "sas",
            },
            "az://c/t",
            {"azure_storage_account_name": "acct", "azure_storage_sas_key": "sas"},
        ),
        # The URL's account is the one accessed, as by object store.
        (
            {
                "adls.account-name": "other",
                "adls.sas-token.other.dfs.core.windows.net": "other",
                "adls.sas-token.acct.dfs.core.windows.net": "sas",
            },
            "abfss://c@acct.dfs.core.windows.net/t",
            {"azure_storage_account_name": "other", "azure_storage_sas_key": "sas"},
        ),
        # It replaces `adls.sas-token`, which PyIceberg sets to any account's.
        (
            {
                "adls.sas-token": "other",
                "adls.sas-token.other.dfs.core.windows.net": "other",
                "adls.sas-token.acct.dfs.core.windows.net": "sas",
            },
            "abfss://c@acct.dfs.core.windows.net/t",
            {"azure_storage_sas_key": "sas"},
        ),
        # Without one for the account, `adls.sas-token` is used.
        (
            {
                "adls.sas-token": "plain",
                "adls.sas-token.other.dfs.core.windows.net": "other",
            },
            "abfss://c@acct.dfs.core.windows.net/t",
            {"azure_storage_sas_key": "plain"},
        ),
        # Other accounts' tokens, empty ones, and tokens for an unknown account are
        # not used.
        (
            {"adls.sas-token.other.dfs.core.windows.net": "other"},
            "abfss://c@acct.dfs.core.windows.net/t",
            {},
        ),
        (
            {"adls.sas-token.acct.dfs.core.windows.net": ""},
            "abfss://c@acct.dfs.core.windows.net/t",
            {},
        ),
        ({"adls.sas-token.acct.dfs.core.windows.net": "sas"}, "az://c/t", {}),
        ({"adls.sas-token.acct.dfs.core.windows.net": "sas"}, "s3://b/t", {}),
    ],
)
def test_iceberg_per_account_sas_token(
    properties: dict[str, str], location: str, expected: dict[str, str]
) -> None:
    from polars.io.iceberg._plugin import _catalog_storage_options, _storage_options

    assert _catalog_storage_options(properties, location) == expected
    # The user's credentials replace it.
    assert _storage_options(properties, location, {"account_key": "k"}) == {
        **{k: v for k, v in expected.items() if k != "azure_storage_sas_key"},
        "account_key": "k",
    }


@pytest.mark.write_disk
def test_scan_iceberg_renews_per_account_sas_token(tmp_path: Path) -> None:
    now = int(datetime.now().timestamp())

    def vended(token: str, expires_at: int) -> dict[str, str]:
        properties = {}
        for account in ("other", "acct"):
            host = f"{account}.dfs.core.windows.net"
            properties[f"adls.sas-token.{host}"] = f"{token}-{account}"
            # The other account's token expires sooner.
            properties[f"adls.sas-token-expires-at-ms.{host}"] = str(
                (expires_at if account == "acct" else now + 120) * 1000
            )
        return properties

    tbl, catalog = _vended_table(tmp_path, vended("sas", now + 3600), "abfss")
    tbl.metadata = tbl.metadata.model_copy(
        update={"location": "abfss://c@acct.dfs.core.windows.net/t"}
    )
    # As PyIceberg leaves it after a read: the first token, without its expiry.
    tbl.io.properties["adls.sas-token"] = "sas-other"

    provider = _native_credential_provider(tbl)
    assert provider() == ({"sas_token": "sas-acct"}, now + 3600 - 60)

    catalog.properties.update(vended("new", now + 7200))
    provider.clear_cached_credentials()
    assert provider() == ({"sas_token": "new-acct"}, now + 7200 - 60)


class _SinkArgs(Exception):
    pass


def _sink_parquet_kwargs(
    tbl: pyiceberg.table.Table | str, plmonkeypatch: PlMonkeyPatch, **sink_kwargs: Any
) -> dict[str, Any]:
    """Keyword arguments `sink_iceberg` passes to `sink_parquet` for `tbl`."""

    def capture(self: pl.LazyFrame, *args: Any, **kwargs: Any) -> Any:
        raise _SinkArgs(kwargs)

    plmonkeypatch.setattr(pl.LazyFrame, "sink_parquet", capture)
    with pytest.raises(_SinkArgs) as e:
        pl.DataFrame({"a": [1]}).lazy().sink_iceberg(tbl, mode="append", **sink_kwargs)
    kwargs: dict[str, Any] = e.value.args[0]
    return kwargs


@pytest.mark.write_disk
def test_sink_iceberg_catalog_storage_options(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    tbl, _ = _vended_table(
        tmp_path,
        {
            "s3.region": "eu-west-1",
            "s3.access-key-id": "vended-key",
            "s3.secret-access-key": "vended-secret",
        },
        "s3",
    )

    kwargs = _sink_parquet_kwargs(tbl, plmonkeypatch)
    assert kwargs["storage_options"] == {
        "aws_region": "eu-west-1",
        "aws_access_key_id": "vended-key",
        "aws_secret_access_key": "vended-secret",
    }
    assert kwargs["credential_provider"] == "auto"


@pytest.mark.write_disk
def test_sink_iceberg_renews_vended_credentials(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from polars.io.iceberg._credentials import renewing_credential_provider
    from polars.io.iceberg._plugin import _native_storage_options

    now = int(datetime.now().timestamp())
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )

    kwargs = _sink_parquet_kwargs(tbl, plmonkeypatch)
    assert kwargs["storage_options"] == {}
    provider = kwargs["credential_provider"].build_credential_provider()
    assert provider() == ({"bearer_token": "t1"}, now + 3600 - 60)

    # A sink by catalog name carries only the name, as its state does.
    from polars.io.iceberg import _catalog_resolver

    plmonkeypatch.setattr(catalog, "load_table", lambda identifier: tbl)
    plmonkeypatch.setattr(
        _catalog_resolver, "ICEBERG_CATALOG_RESOLVER", lambda name: catalog
    )
    kwargs = _sink_parquet_kwargs("ns.t", plmonkeypatch, catalog="sales")
    pickled = pickle.dumps(kwargs["credential_provider"])
    assert b"sales" in pickled
    assert b"SqlCatalog" not in pickled
    plmonkeypatch.undo()

    # A table staged by `CREATE TABLE AS` cannot be loaded before its commit.
    staged = catalog.create_table_transaction(
        (*tbl.name()[:-1], "staged"), tbl.schema()
    )._table
    location = "gs://bucket/staged/data"
    storage_options = _native_storage_options(staged, None, location)
    assert storage_options == {"bearer_token": "t1"}
    assert renewing_credential_provider(staged, storage_options, None, location) == (
        storage_options,
        "auto",
    )


@pytest.mark.write_disk
def test_sink_iceberg_commit_renews_file_io(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import polars.io.iceberg._credentials as credentials

    now = int(datetime.now().timestamp())
    clock = _fixed_clock(plmonkeypatch, now)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    tbl, catalog = _vended_table(
        tmp_path / "a", _gcs_vended_properties("t1", now + 3600), "gs"
    )

    # The table's FileIO is kept while its credentials are valid.
    file_io = tbl.io
    credentials.renew_file_io(tbl)
    assert tbl.io is file_io

    # Unless the caller cannot renew them underway.
    credentials.renew_file_io(tbl, force=True)
    assert tbl.io is not file_io
    file_io = tbl.io

    # A catalog that cannot be reached leaves it as it is.
    clock.now = now + 3600
    load_table = catalog.load_table
    plmonkeypatch.setattr(catalog, "load_table", lambda identifier: 1 / 0)
    credentials.renew_file_io(tbl)
    assert tbl.io is file_io

    # A table the caller loaded already is not loaded again.
    catalog.properties.update(_gcs_vended_properties("t2", now + 7200))
    credentials.renew_file_io(tbl, load_table(tbl.name()))
    assert tbl.io.properties["gcs.oauth2.token"] == "t2"

    plmonkeypatch.setattr(catalog, "load_table", load_table)
    clock.now = now + 7200
    catalog.properties.update(_gcs_vended_properties("t3", now + 9000))
    credentials.renew_file_io(tbl)
    assert tbl.io.properties["gcs.oauth2.token"] == "t3"

    # Only the credentials are renewed: a FileIO of another object store or type
    # is not taken over. Files listed with the one may be deleted with the other.
    file_io = tbl.io
    clock.now = now + 9000
    catalog.properties.update(_gcs_vended_properties("t4", now + 9900))
    for key, value in (
        ("gcs.service.host", "http://other:4443"),
        ("py-io-impl", "pyiceberg.io.fsspec.FsspecFileIO"),
    ):
        catalog.properties[key] = value
        assert load_table(tbl.name()).io.properties["gcs.oauth2.token"] == "t4"
        credentials.renew_file_io(tbl)
        assert tbl.io is file_io
        del catalog.properties[key]
    # Properties of the catalog itself may change.
    catalog.properties.update(
        {**_gcs_vended_properties("t5", now + 9900), "token": "new"}
    )
    credentials.renew_file_io(tbl)
    assert tbl.io.properties["gcs.oauth2.token"] == "t5"

    # The sink does so before it commits: manifests are written with the FileIO.
    renewed: list[pyiceberg.table.Table] = []
    plmonkeypatch.setattr(credentials, "renew_file_io", renewed.append)
    tbl, _ = new_iceberg_table(
        tmp_path / "b", schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.LazyFrame({"a": [1]}).sink_iceberg(tbl, mode="append")
    assert [t is tbl for t in renewed] == [True]


@pytest.mark.write_disk
def test_renewing_file_io(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> None:
    import polars.io.iceberg._credentials as credentials

    now = int(datetime.now().timestamp())
    clock = _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _vended_table(
        tmp_path, _gcs_vended_properties("t1", now + 3600), "gs"
    )
    loaded = tbl.io
    file_io = credentials.renewing_file_io(tbl)

    def token() -> str:
        return str(file_io.renewed().properties["gcs.oauth2.token"])

    # The table's own FileIO, while its credentials are valid.
    assert file_io.renewed() is loaded

    # Renewed on use, before they expire.
    catalog.properties.update(_gcs_vended_properties("t2", now + 7200))
    clock.now = now + 3600 - 30
    assert token() == "t2"
    assert file_io.properties["gcs.oauth2.token"] == "t2"
    assert file_io.renewed() is tbl.io

    # A catalog that cannot be reached is asked again after a while, not at every use.
    clock.now = now + 7200 - 30
    loads: list[Any] = []
    load_table = catalog.load_table

    def unreachable(identifier: Any) -> Any:
        loads.append(identifier)
        raise ConnectionError

    plmonkeypatch.setattr(catalog, "load_table", unreachable)
    assert token() == "t2"
    assert token() == "t2"
    assert len(loads) == 1
    clock.now += 10
    assert token() == "t2"
    assert len(loads) == 2

    # But again once the credentials expire, if that is sooner: the catalog may be
    # back by then.
    clock.now = now + 7200 - 4
    assert token() == "t2"
    assert len(loads) == 3
    clock.now = now + 7200 - 1
    assert token() == "t2"
    assert len(loads) == 3
    clock.now = now + 7200
    assert token() == "t2"
    assert len(loads) == 4

    # A failure that takes long is not repeated at every use: the wait starts after
    # the attempt.
    def slow(identifier: Any) -> Any:
        clock.now += 30
        return unreachable(identifier)

    plmonkeypatch.setattr(catalog, "load_table", slow)
    clock.now += 10
    assert token() == "t2"
    assert token() == "t2"
    assert len(loads) == 5

    # A step that cannot renew them underway starts with new ones.
    plmonkeypatch.setattr(catalog, "load_table", load_table)
    clock.now = now
    catalog.properties.update(_gcs_vended_properties("t3", now + 9000))
    assert token() == "t2"
    assert file_io.renewed(force=True).properties["gcs.oauth2.token"] == "t3"


def _azure_vended_table(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, properties: dict[str, str]
) -> tuple[pyiceberg.table.Table, SqlCatalog]:
    """An Azure table with PyIceberg's own FileIO for it; only `adlfs` is stubbed."""
    plmonkeypatch.setitem(sys.modules, "adlfs", Mock())
    tbl, catalog = _vended_table(
        tmp_path,
        {**properties, "py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"},
        "abfss",
    )
    tbl.metadata = tbl.metadata.model_copy(
        update={"location": "abfss://c@acct.dfs.core.windows.net/t"}
    )
    return tbl, catalog


def _sas_vended_properties(
    token: str, expires_at: int, *accounts: str
) -> dict[str, str]:
    """SAS tokens per account, or a single one if no `accounts` are given."""
    suffixes = [f".{account}.dfs.core.windows.net" for account in accounts] or [""]
    return {
        k: v
        for suffix in suffixes
        for k, v in (
            (f"adls.sas-token{suffix}", token),
            (f"adls.sas-token-expires-at-ms{suffix}", str(expires_at * 1000)),
        )
    }


@pytest.mark.write_disk
@pytest.mark.parametrize("accounts", [(), ("acct",), ("other", "acct")])
def test_renew_file_io_azure_after_use(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, accounts: tuple[str, ...]
) -> None:
    from polars.io.iceberg._credentials import renew_file_io

    now = int(datetime.now().timestamp())
    clock = _fixed_clock(plmonkeypatch, now)
    tbl, catalog = _azure_vended_table(
        tmp_path, plmonkeypatch, _sas_vended_properties("t1", now + 3600, *accounts)
    )

    # PyIceberg sets `adls.account-name` in the properties of a FileIO it uses. The
    # reloaded table's does not have it yet.
    tbl.io.new_input(f"{tbl.location()}/metadata/m.avro")
    clock.now = now + 3600
    renewed = _sas_vended_properties("t2", now + 7200, *accounts)
    catalog.properties.update(renewed)
    renew_file_io(tbl)
    assert renewed.items() <= tbl.io.properties.items()


@pytest.mark.write_disk
@pytest.mark.parametrize("used", [False, True])
def test_renew_file_io_azure_other_account(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, used: bool
) -> None:
    from polars.io.iceberg._credentials import renew_file_io

    now = int(datetime.now().timestamp())
    clock = _fixed_clock(plmonkeypatch, now)
    vended = _sas_vended_properties("t1", now + 3600, "acct")
    tbl, catalog = _azure_vended_table(tmp_path, plmonkeypatch, vended)
    file_io = tbl.io
    if used:
        file_io.new_input(f"{tbl.location()}/metadata/m.avro")

    # PyIceberg accesses the account of the SAS token, not that of the location.
    clock.now = now + 3600
    for key in vended:
        del catalog.properties[key]
    catalog.properties.update(_sas_vended_properties("t2", now + 7200, "other"))
    renew_file_io(tbl)
    assert tbl.io is file_io


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", ["pyiceberg", "native"])
def test_scan_iceberg_collect_without_version_scans_latest(
    tmp_path: Path,
    reader_override: str,
    capfd: pytest.CaptureFixture[str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )

    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "a", LongType()),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    q = pl.scan_iceberg(tbl, reader_override=reader_override)  # type: ignore[arg-type]

    assert_frame_equal(q.collect(), pl.DataFrame(schema={"a": pl.Int64}))

    pl.DataFrame({"a": 1}).write_iceberg(tbl, mode="append")

    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1}))

    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    snapshot_id = snapshot.snapshot_id

    q_with_id = pl.scan_iceberg(
        tbl,
        reader_override=reader_override,  # type: ignore[arg-type]
        snapshot_id=snapshot_id,
    )

    assert_frame_equal(q_with_id.collect(), pl.DataFrame({"a": 1}))

    pl.DataFrame({"a": 2}).write_iceberg(tbl, mode="append")

    assert_frame_equal(q.collect(), pl.DataFrame({"a": [2, 1]}))

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    assert_frame_equal(q_with_id.collect(), pl.DataFrame({"a": 1}))

    assert (
        "IcebergScanResolver: to_dataset_scan(): early return (snapshot_id_key = "
        in capfd.readouterr().err
    )


@pytest.mark.write_disk
def test_scan_iceberg_extra_columns(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "a", IntegerType()),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame(
        {"a": [0, 1, 2, 3, 4]},
        schema={"a": pl.Int32},
    ).write_iceberg(tbl, mode="append")

    with tbl.update_schema() as sch:
        sch.delete_column("a")
        sch.add_column("a", IntegerType())

    file_paths = [
        _normalize_windows_iceberg_file_uri(x.file.file_path)
        for x in tbl.scan().plan_files()
    ]

    assert len(file_paths) == 1

    q = pl.scan_parquet(
        file_paths,
        schema={"a": pl.Int32},
        _column_mapping=(
            "iceberg-column-mapping",
            new_iceberg_scan_resolver(tbl).table.arrow_schema(),
        ),
    )

    # The original column is considered an extra column despite having the same
    # name as the physical ID does not match.

    with pytest.raises(
        pl.exceptions.SchemaError,
        match="extra column in file outside of expected schema: a",
    ):
        q.collect()

    q = pl.scan_parquet(
        file_paths,
        schema={"a": pl.Int32},
        _column_mapping=(
            "iceberg-column-mapping",
            new_iceberg_scan_resolver(tbl).table.arrow_schema(),
        ),
        extra_columns="ignore",
        missing_columns="insert",
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": [None, None, None, None, None],
            },
            schema={"a": pl.Int32},
        ),
    )


@pytest.mark.write_disk
def test_scan_iceberg_extra_struct_fields(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "a", StructType(NestedField(1, "a", IntegerType()))),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame(
        {"a": [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}, {"a": 5}]},
        schema={"a": pl.Struct({"a": pl.Int32})},
    ).write_iceberg(tbl, mode="append")

    with tbl.update_schema() as sch:
        sch.delete_column(("a", "a"))
        sch.add_column(("a", "a"), IntegerType())

    file_paths = [
        _normalize_windows_iceberg_file_uri(x.file.file_path)
        for x in tbl.scan().plan_files()
    ]

    assert len(file_paths) == 1

    q = pl.scan_parquet(
        file_paths,
        schema={"a": pl.Struct({"a": pl.Int32})},
        _column_mapping=(
            "iceberg-column-mapping",
            new_iceberg_scan_resolver(tbl).table.arrow_schema(),
        ),
    )

    # The original column is considered an extra column despite having the same
    # name as the physical ID does not match.

    with pytest.raises(
        pl.exceptions.SchemaError,
        match="encountered extra struct field: a",
    ):
        q.collect()

    q = pl.scan_parquet(
        file_paths,
        schema={"a": pl.Struct({"a": pl.Int32})},
        _column_mapping=(
            "iceberg-column-mapping",
            new_iceberg_scan_resolver(tbl).table.arrow_schema(),
        ),
        cast_options=pl.ScanCastOptions(
            extra_struct_fields="ignore", missing_struct_fields="insert"
        ),
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": [
                    {"a": None},
                    {"a": None},
                    {"a": None},
                    {"a": None},
                    {"a": None},
                ],
            },
            schema={"a": pl.Struct({"a": pl.Int32})},
        ),
    )


@pytest.mark.write_disk
def test_scan_iceberg_filter_on_struct_field_28476(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "order_id", StringType()),
            NestedField(
                2,
                "order_details",
                StructType(NestedField(3, "qid", StringType())),
            ),
        ),
    )
    df = pl.DataFrame(
        {
            "order_id": ["a", "b", "c"],
            "order_details": [{"qid": "X1"}, {"qid": "X2"}, {"qid": "X3"}],
        },
        schema={
            "order_id": pl.String,
            "order_details": pl.Struct({"qid": pl.String}),
        },
    )
    df.write_iceberg(tbl, mode="append")

    q = pl.scan_iceberg(tbl).filter(pl.col("order_details").struct.field("qid") == "X2")
    expected = df.slice(1, 1)

    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(
        q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
        expected,
    )


@pytest.mark.write_disk
def test_scan_iceberg_column_deletion(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "a", StructType(NestedField(0, "inner", StringType())))
        ),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame({"a": [{"inner": "A"}]}).write_iceberg(tbl, mode="append")

    with tbl.update_schema() as sch:
        sch.delete_column("a").add_column(
            "a", StructType(NestedField(0, "inner", StringType()))
        )

    pl.DataFrame({"a": [{"inner": "A"}]}).write_iceberg(tbl, mode="append")

    expect = pl.DataFrame({"a": [{"inner": "A"}, None]})

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(),
        expect,
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").collect(),
        expect,
    )


@pytest.mark.write_disk
def test_scan_iceberg_nested_column_cast_deletion_rename(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    next_field_id = partial(next, itertools.count())

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(
                field_id=next_field_id(),
                name="column_1",
                field_type=ListType(
                    element_id=next_field_id(),
                    element=StructType(
                        NestedField(
                            field_id=next_field_id(),
                            name="field_1",
                            field_type=MapType(
                                key_id=next_field_id(),
                                key_type=ListType(
                                    element_id=next_field_id(), element=TimestampType(), element_required=False
                                ),
                                value_id=next_field_id(),
                                value_type=ListType(
                                    element_id=next_field_id(), element=IntegerType(), element_required=False
                                ),
                                value_required=False,
                            ),
                            required=False,
                        ),
                        NestedField(
                            field_id=next_field_id(), name="field_2", field_type=IntegerType(), required=False
                        ),
                        NestedField(
                            field_id=next_field_id(), name="field_3", field_type=StringType(), required=False
                        ),
                    ),
                    element_required=False,
                ),
                required=False,
            ),
            NestedField(field_id=next_field_id(), name="column_2", field_type=StringType(), required=False),
            NestedField(
                field_id=next_field_id(),
                name="column_3",
                field_type=MapType(
                    key_id=next_field_id(),
                    key_type=StructType(
                        NestedField(
                            field_id=next_field_id(), name="field_1", field_type=IntegerType(), required=False
                        ),
                        NestedField(
                            field_id=next_field_id(), name="field_2", field_type=IntegerType(), required=False
                        ),
                        NestedField(
                            field_id=next_field_id(), name="field_3", field_type=IntegerType(), required=False
                        ),
                    ),
                    value_id=next_field_id(),
                    value_type=StructType(
                        NestedField(
                            field_id=next_field_id(), name="field_1", field_type=IntegerType(), required=False
                        ),
                        NestedField(
                            field_id=next_field_id(), name="field_2", field_type=IntegerType(), required=False
                        ),
                        NestedField(
                            field_id=next_field_id(), name="field_3", field_type=IntegerType(), required=False
                        ),
                    ),
                    value_required=False,
                ),
                required=False,
            ),
        ),
    )  # fmt: skip

    tbl = catalog.load_table("namespace.table")

    df_dict = {
        "column_1": [
            [
                {
                    "field_1": [
                        {"key": [datetime(2025, 1, 1), None], "value": [1, 2, None]},
                        {"key": [datetime(2025, 1, 2), None], "value": None},
                    ],
                    "field_2": 7,
                    "field_3": "F3",
                }
            ],
            [
                {
                    "field_1": [{"key": [datetime(2025, 1, 1), None], "value": None}],
                    "field_2": 7,
                    "field_3": "F3",
                }
            ],
            [{"field_1": [], "field_2": None, "field_3": None}],
            [None],
            [],
        ],
        "column_2": ["1", "2", "3", "4", None],
        "column_3": [
            [
                {
                    "key": {"field_1": 1, "field_2": 2, "field_3": 3},
                    "value": {"field_1": 7, "field_2": 8, "field_3": 9},
                }
            ],
            [
                {
                    "key": {"field_1": 1, "field_2": 2, "field_3": 3},
                    "value": {"field_1": 7, "field_2": 8, "field_3": 9},
                }
            ],
            [
                {
                    "key": {"field_1": None, "field_2": None, "field_3": None},
                    "value": {"field_1": None, "field_2": None, "field_3": None},
                }
            ],
            [
                {
                    "key": {"field_1": None, "field_2": None, "field_3": None},
                    "value": None,
                }
            ],
            [],
        ],
    }

    df = pl.DataFrame(
        df_dict,
        schema={
            "column_1": pl.List(
                pl.Struct(
                    {
                        "field_1": pl.Map(pl.List(pl.Datetime("us")), pl.List(pl.Int32)),
                        "field_2": pl.Int32,
                        "field_3": pl.String,
                    }
                )
            ),
            "column_2": pl.String,
            "column_3": pl.Map(
                pl.Struct({"field_1": pl.Int32, "field_2": pl.Int32, "field_3": pl.Int32}),
                pl.Struct({"field_1": pl.Int32, "field_2": pl.Int32, "field_3": pl.Int32}),
            ),
        },
    )  # fmt: skip

    # The Iceberg table schema has a `Map` type, whereas the polars DataFrame
    # stores `list[struct{..}]` - directly using `write_iceberg()` causes the
    # following error:
    # * ValueError: PyArrow table contains more columns:
    #   column_1.element.field_1.element
    # We workaround this by constructing a pyarrow table an arrow schema.
    arrow_tbl = pa.Table.from_pydict(
        df_dict,
        schema=pa.schema(
            [
                (
                    "column_1",
                    pa.large_list(
                        pa.struct(
                            [
                                (
                                    "field_1",
                                    pa.map_(pa.large_list(pa.timestamp("us")), pa.large_list(pa.int32())),
                                ),
                                ("field_2", pa.int32()),
                                ("field_3", pa.string()),
                            ]
                        )
                    ),
                ),
                ("column_2", pa.string()),
                (
                    "column_3",
                    pa.map_(
                        pa.struct([("field_1", pa.int32()), ("field_2", pa.int32()), ("field_3", pa.int32())]),
                        pa.struct([("field_1", pa.int32()), ("field_2", pa.int32()), ("field_3", pa.int32())]),
                    ),
                ),
            ]
        ),
    )  # fmt: skip

    assert_frame_equal(pl.DataFrame(arrow_tbl), df)

    tbl.append(arrow_tbl)

    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(), df)
    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="native").collect(), df)

    # Change schema
    # Note: Iceberg doesn't allow modifying the "key" part of the Map type.

    # Promote types
    with tbl.update_schema() as sch:
        sch.update_column(("column_1", "field_2"), LongType())
        sch.update_column(("column_3", "value", "field_1"), LongType())
        sch.update_column(("column_3", "value", "field_2"), LongType())
        sch.update_column(("column_3", "value", "field_3"), LongType())

    # Delete/Rename:
    # * Delete `*_2` fields
    # * Rename:
    #   * `{x}_1` -> `{x}_2`
    #   * `{x}_3` -> `{x}_1`
    #     * And move the field position to 1st

    # Delete `*_2` fields/columns.
    with tbl.update_schema() as sch:
        sch.delete_column("column_2")
        sch.delete_column(("column_3", "value", "field_2"))
        sch.delete_column(("column_1", "field_2"))

    # Shift nested fields in `column_1`
    with tbl.update_schema() as sch:
        sch.rename_column(("column_1", "field_1"), "field_2")

    with tbl.update_schema() as sch:
        sch.rename_column(("column_1", "field_3"), "field_1")

    with tbl.update_schema() as sch:
        sch.move_first(("column_1", "field_1"))

    # Shift nested fields in `column_2`
    with tbl.update_schema() as sch:
        sch.rename_column(("column_3", "value", "field_1"), "field_2")

    with tbl.update_schema() as sch:
        sch.rename_column(("column_3", "value", "field_3"), "field_1")

    with tbl.update_schema() as sch:
        sch.move_first(("column_3", "value", "field_1"))

    # Shift top-level columns
    with tbl.update_schema() as sch:
        sch.rename_column("column_1", "column_2")

    with tbl.update_schema() as sch:
        sch.rename_column("column_3", "column_1")

    with tbl.update_schema() as sch:
        sch.move_first("column_1")

    expect = pl.DataFrame(
        {
            "column_2": [
                [
                    {
                        "field_2": [
                            {"key": [datetime(2025, 1, 1, 0, 0), None], "value": [1, 2, None]},
                            {"key": [datetime(2025, 1, 2), None], "value": None},
                        ],
                        "field_1": "F3",
                    }
                ],
                [{"field_2": [{"key": [datetime(2025, 1, 1, 0, 0), None], "value": None}], "field_1": "F3"}],
                [{"field_2": [], "field_1": None}],
                [None],
                [],
            ],
            "column_1": [
                [{"key": {"field_1": 1, "field_2": 2, "field_3": 3}, "value": {"field_2": 7, "field_1": 9}}],
                [{"key": {"field_1": 1, "field_2": 2, "field_3": 3}, "value": {"field_2": 7, "field_1": 9}}],
                [
                    {
                        "key": {"field_1": None, "field_2": None, "field_3": None},
                        "value": {"field_2": None, "field_1": None},
                    }
                ],
                [{"key": {"field_1": None, "field_2": None, "field_3": None}, "value": None}],
                [],
            ],
        },
        schema={
            "column_1": pl.Map(
                pl.Struct({"field_1": pl.Int32, "field_2": pl.Int32, "field_3": pl.Int32}),
                pl.Struct({"field_1": pl.Int64, "field_2": pl.Int64}),
            ),
            "column_2": pl.List(
                pl.Struct(
                    {
                        "field_1": pl.String,
                        "field_2": pl.Map(
                            pl.List(pl.Datetime(time_unit="us", time_zone=None)),
                            pl.List(pl.Int32),
                        ),
                    }
                )
            ),
        },
    )  # fmt: skip

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(), expect
    )
    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="native").collect(), expect)


@pytest.mark.write_disk
def test_scan_iceberg_nulls_multiple_nesting(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    next_field_id = partial(next, itertools.count())

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(
                field_id=next_field_id(),
                name="column_1",
                field_type=ListType(
                    element_id=next_field_id(),
                    element=StructType(
                        NestedField(
                            field_id=next_field_id(),
                            name="field_1",
                            field_type=ListType(
                                element_id=next_field_id(),
                                element=StructType(
                                    NestedField(field_id=next_field_id(), name="key", field_type=ListType(
                                        element_id=next_field_id(),
                                        element=TimestampType(),
                                        element_required=False,
                                    ), required=True),
                                    NestedField(field_id=next_field_id(), name="value", field_type=ListType(
                                        element_id=next_field_id(),
                                        element=IntegerType(),
                                        element_required=False,
                                    ), required=False),
                                ),
                                element_required=False
                            ),
                            required=False,
                        ),
                        NestedField(field_id=next_field_id(), name="field_2", field_type=IntegerType(), required=False),
                        NestedField(field_id=next_field_id(), name="field_3", field_type=StringType(), required=False),
                    ),
                    element_required=False,
                ),
                required=False,
            ),
        ),
    )  # fmt: skip

    tbl = catalog.load_table("namespace.table")

    df_dict = {
        "column_1": [
            [
                {
                    "field_1": [
                        {"key": [datetime(2025, 1, 1), None], "value": [1, 2, None]}
                    ],
                    "field_2": 7,
                    "field_3": "F3",
                }
            ],
            [
                {
                    "field_1": [{"key": [datetime(2025, 1, 1), None], "value": None}],
                    "field_2": 7,
                    "field_3": "F3",
                }
            ],
            [{"field_1": None, "field_2": None, "field_3": None}],
            [None],
            None,
        ],
    }

    df = pl.DataFrame(
        df_dict,
        schema={
            "column_1": pl.List(
                pl.Struct(
                    {
                        "field_1": pl.List(
                            pl.Struct(
                                {
                                    "key": pl.List(pl.Datetime("us")),
                                    "value": pl.List(pl.Int32),
                                }
                            )
                        ),
                        "field_2": pl.Int32,
                        "field_3": pl.String,
                    }
                )
            ),
        },
    )

    arrow_tbl = pa.Table.from_pydict(
        df_dict,
        schema=pa.schema(
            [
                (
                    "column_1",
                    pa.large_list(
                        pa.struct(
                            [
                                (
                                    "field_1",
                                    pa.large_list(
                                        pa.struct(
                                            [
                                                pa.field(
                                                    "key",
                                                    pa.large_list(pa.timestamp("us")),
                                                    nullable=False,
                                                ),
                                                ("value", pa.large_list(pa.int32())),
                                            ]
                                        )
                                    ),
                                ),
                                ("field_2", pa.int32()),
                                ("field_3", pa.string()),
                            ]
                        )
                    ),
                )
            ]
        ),
    )

    assert_frame_equal(pl.DataFrame(arrow_tbl), df)

    tbl.append(arrow_tbl)

    path = next(iter(tbl.scan().plan_files())).file.file_path
    written = pq.read_table(path.removeprefix("file://"))["column_1"].to_pylist()
    if written[4] == []:
        pytest.xfail(
            "PyIceberg 0.12 writes NULL as empty lists: "
            "apache/iceberg-python#2246, pola-rs/polars#23715"
        )
    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(), df)
    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="native").collect(), df)


@pytest.mark.write_disk
def test_scan_iceberg_nulls_nested(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    next_field_id = partial(next, itertools.count())

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(
                field_id=next_field_id(),
                name="column_1",
                field_type=ListType(
                    element_id=next_field_id(),
                    element=IntegerType(),
                    element_required=False,
                ),
                required=False,
            ),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    df = pl.DataFrame(
        {
            "column_1": [
                [1, 2],
                [None],
                None,
            ],
        },
        schema={
            "column_1": pl.List(pl.Int32),
        },
    )

    df_dict = df.to_dict(as_series=False)

    assert_frame_equal(pl.DataFrame(df_dict, schema=df.schema), df)

    arrow_tbl = pa.Table.from_pydict(
        df_dict,
        schema=pa.schema(
            [
                (
                    "column_1",
                    pa.large_list(pa.int32()),
                )
            ]
        ),
    )

    assert_frame_equal(pl.DataFrame(arrow_tbl), df)

    tbl.append(arrow_tbl)

    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(), df)
    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="native").collect(), df)


@pytest.mark.write_disk
@pytest.mark.parametrize("use_pyiceberg_filter", [True, False])
def test_scan_iceberg_parquet_prefilter_with_column_mapping(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    use_pyiceberg_filter: bool,
) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    next_field_id = partial(next, itertools.count())

    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(
                field_id=next_field_id(),
                name="column_1",
                field_type=StringType(),
                required=False,
            ),
            NestedField(
                field_id=next_field_id(),
                name="column_2",
                field_type=IntegerType(),
                required=False,
            ),
            NestedField(
                field_id=next_field_id(),
                name="column_3",
                field_type=StringType(),
                required=False,
            ),
        ),
    )

    tbl = catalog.load_table("namespace.table")

    df = pl.DataFrame(
        {
            "column_1": ["A", "B", "C", "D", "E", "F"],
            "column_2": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.Int32),
            "column_3": ["P", "Q", "R", "S", "T", "U"],
        }
    )

    df.slice(0, 3).write_iceberg(tbl, mode="append")
    df.slice(3).write_iceberg(tbl, mode="append")

    with tbl.update_schema() as sch:
        sch.update_column("column_2", LongType())

    with tbl.update_schema() as sch:
        sch.delete_column("column_1")

    with tbl.update_schema() as sch:
        sch.rename_column("column_3", "column_1")

    with tbl.update_schema() as sch:
        sch.rename_column("column_2", "column_3")

    with tbl.update_schema() as sch:
        sch.move_first("column_1")

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").collect().sort("column_3"),
        pl.DataFrame(
            {
                "column_1": ["P", "Q", "R", "S", "T", "U"],
                "column_3": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.Int64),
            }
        ),
    )

    expect = pl.DataFrame(
        {
            "column_1": ["T"],
            "column_3": pl.Series([5], dtype=pl.Int64),
        }
    )

    # PyIceberg 0.12.0 handles schema evolution during filter evaluation.
    q = pl.scan_iceberg(
        tbl, reader_override="native", use_pyiceberg_filter=use_pyiceberg_filter
    ).filter(pl.col("column_3") == 5)

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        cx.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "0")
        capfd.readouterr()
        out = q.collect()
        capture = capfd.readouterr().err

    assert_frame_equal(out, expect)

    if use_pyiceberg_filter:
        # Skipped from pyiceberg, we don't see the file at all.
        assert "[MultiScanTaskInit]: 1 source" in capture
        return

    # First file
    assert "Source filter mask initialization via table statistics" in capture
    assert "Predicate pushdown allows skipping 1 / 2 files" in capture
    # Second file
    assert (
        "[ParquetFileReader]: Predicate pushdown: reading 1 / 1 row groups" in capture
    )
    assert (
        "[ParquetFileReader]: Pre-filtered decode enabled (1 live [1 column predicates, 0 rest], 1 non-live)"
        in capture
    )


# Note: This test also generally covers primitive type round-tripping.
@pytest.mark.parametrize(
    "exclude_uuid",
    [True, False] if parse_version(pyiceberg.__version__) >= (0, 10, 0) else [True],
)
@pytest.mark.write_disk
def test_fill_missing_fields_with_identity_partition_values(
    exclude_uuid: bool, tmp_path: Path
) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    table_data = _TableDataAllTypes.new(exclude_uuid=exclude_uuid)
    iceberg_schema = table_data.iceberg_schema
    arrow_tbl = table_data.arrow_table

    tbl = catalog.create_table(
        "namespace.table",
        iceberg_schema,
        partition_spec=PartitionSpec(
            # We have this to offset the indices
            PartitionField(
                iceberg_schema.fields[0].field_id, 0, BucketTransform(32), "bucket"
            ),
            *(
                PartitionField(field.field_id, 0, IdentityTransform(), field.name)
                for field in iceberg_schema.fields[1:]
            ),
        ),
    )

    try:
        tbl.append(arrow_tbl)
    except pa.ArrowNotImplementedError as e:
        # PyIceberg 0.12 cannot partition by a UUID column.
        if exclude_uuid or "Keys of type extension<arrow.uuid>" not in str(e):
            raise
        return

    expect = table_data.polars_df

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(),
        expect,
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").collect(),
        expect,
    )

    dfiles = [*tbl.scan().plan_files()]

    assert len(dfiles) == 1

    p = dfiles[0].file.file_path.removeprefix("file://")

    # Drop every column except 'height_provider'
    pq.write_table(
        pa.Table.from_pydict(
            {"height_provider": [1]},
            schema=schema_to_pyarrow(iceberg_schema.select("height_provider")),
        ),
        p,
    )

    out = pl.DataFrame(tbl.scan().to_arrow())

    assert_frame_equal(
        out.select(pl.col(c).cast(dt) for c, dt in expect.schema.items()),
        expect,
    )

    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="native").collect(), expect)


@pytest.mark.write_disk
def test_fill_missing_fields_with_identity_partition_values_nested(
    tmp_path: Path,
) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    next_field_id = partial(next, itertools.count(1))

    iceberg_schema = IcebergSchema(
        NestedField(next_field_id(), "height_provider", IntegerType()),
        NestedField(
            next_field_id(),
            "struct_1",
            StructType(
                NestedField(
                    next_field_id(),
                    "struct_2",
                    StructType(NestedField(2001, "field_1", LongType())),
                )
            ),
        ),
    )

    tbl = catalog.create_table(
        "namespace.table",
        iceberg_schema,
        partition_spec=PartitionSpec(
            PartitionField(2001, 0, IdentityTransform(), "field_1")
        ),
    )

    pl.DataFrame(
        {"height_provider": [0], "struct_1": [{"struct_2": {"field_1": 300}}]},
        schema=pl.Schema(iceberg_schema.as_arrow()),
    ).write_iceberg(tbl, mode="append")

    expect = pl.DataFrame(
        [
            pl.Series("height_provider", [0], dtype=pl.Int32),
            pl.Series(
                "struct_1",
                [{"struct_2": {"field_1": 300}}],
                dtype=pl.Struct({"struct_2": pl.Struct({"field_1": pl.Int64})}),
            ),
        ]
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(),
        expect,
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").collect(),
        expect,
    )

    # Note: We will still match even if the partition field is renamed, since it still
    # has the same source field ID.
    with tbl.update_spec() as spu:
        spu.rename_field("field_1", "AAA")

    pl.DataFrame(
        {"height_provider": [None], "struct_1": [{"struct_2": {"field_1": 301}}]},
        schema=pl.Schema(iceberg_schema.as_arrow()),
    ).write_iceberg(tbl, mode="append")

    with tbl.update_spec() as spu:
        spu.remove_field("AAA")

    pl.DataFrame(
        {"height_provider": [None], "struct_1": [{"struct_2": {"field_1": 302}}]},
        schema=pl.Schema(iceberg_schema.as_arrow()),
    ).write_iceberg(tbl, mode="append")

    # The value each partition spec's file was written with. PyIceberg after 0.12
    # lists the files in another order.
    written = {0: 300, 1: 301, 2: None}
    filled = []
    for i, data_file in enumerate(tbl.scan().plan_files()):
        p = data_file.file.file_path.removeprefix("file://")
        value = written[data_file.file.spec_id]
        filled.append(None if value is None else {"struct_2": {"field_1": value}})

        pq.write_table(
            pa.Table.from_pydict(
                {"height_provider": [i]},
                schema=schema_to_pyarrow(iceberg_schema.select("height_provider")),
            ),
            p,
        )

    # Deleting partitions only takes effect for newly added files.
    expect = pl.DataFrame(
        [
            pl.Series("height_provider", [0, 1, 2], dtype=pl.Int32),
            pl.Series(
                "struct_1",
                filled,
                dtype=pl.Struct({"struct_2": pl.Struct({"field_1": pl.Int64})}),
            ),
        ]
    )

    assert_frame_equal(pl.scan_iceberg(tbl, reader_override="native").collect(), expect)
    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").select("struct_1").collect(),
        expect.select("struct_1"),
    )


@pytest.mark.slow
@pytest.mark.write_disk
def test_scan_iceberg_min_max_statistics_filter(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    import datetime

    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    test_decimal_and_fixed = parse_version(pyiceberg.__version__) >= (0, 10, 0)

    next_field_id = partial(next, itertools.count(1))

    iceberg_schema = IcebergSchema(
        NestedField(next_field_id(), "height_provider", IntegerType()),
        NestedField(next_field_id(), "BooleanType", BooleanType()),
        NestedField(next_field_id(), "IntegerType", IntegerType()),
        NestedField(next_field_id(), "LongType", LongType()),
        NestedField(next_field_id(), "FloatType", FloatType()),
        NestedField(next_field_id(), "DoubleType", DoubleType()),
        NestedField(next_field_id(), "DateType", DateType()),
        NestedField(next_field_id(), "TimeType", TimeType()),
        NestedField(next_field_id(), "TimestampType", TimestampType()),
        NestedField(next_field_id(), "TimestamptzType", TimestamptzType()),
        NestedField(next_field_id(), "StringType", StringType()),
        NestedField(next_field_id(), "BinaryType", BinaryType()),
        *(
            [
                NestedField(next_field_id(), "DecimalType", DecimalType(18, 2)),
                NestedField(
                    next_field_id(), "DecimalTypeLargeValue", DecimalType(38, 0)
                ),
                NestedField(
                    next_field_id(), "DecimalTypeLargeNegativeValue", DecimalType(38, 0)
                ),
                NestedField(next_field_id(), "FixedType", FixedType(1)),
            ]
            if test_decimal_and_fixed
            else []
        ),
    )

    pl_schema = pl.Schema(
        {
            "height_provider": pl.Int32(),
            "BooleanType": pl.Boolean(),
            "IntegerType": pl.Int32(),
            "LongType": pl.Int64(),
            "FloatType": pl.Float32(),
            "DoubleType": pl.Float64(),
            "DateType": pl.Date(),
            "TimeType": pl.Time(),
            "TimestampType": pl.Datetime(time_unit="us", time_zone=None),
            "TimestamptzType": pl.Datetime(time_unit="us", time_zone="UTC"),
            "StringType": pl.String(),
            "BinaryType": pl.Binary(),
            "DecimalType": pl.Decimal(precision=18, scale=2),
            "DecimalTypeLargeValue": pl.Decimal(precision=38, scale=0),
            "DecimalTypeLargeNegativeValue": pl.Decimal(precision=38, scale=0),
            "FixedType": pl.Binary(),
        }
    )

    df_dict = {
        "height_provider": [1],
        "BooleanType": [True],
        "IntegerType": [1],
        "LongType": [1],
        "FloatType": [1.0],
        "DoubleType": [1.0],
        "DateType": [datetime.date(2025, 1, 1)],
        "TimeType": [datetime.time(11, 30)],
        "TimestampType": [datetime.datetime(2025, 1, 1)],
        "TimestamptzType": [datetime.datetime(2025, 1, 1)],
        "StringType": ["A"],
        "BinaryType": [b"A"],
        **(
            {
                "DecimalType": [D("1.00")],
                # This helps ensure loads are done with the correct endianness.
                "DecimalTypeLargeValue": [D("73377733337777733333377777773333333377")],
                "DecimalTypeLargeNegativeValue": [
                    D("-73377733337777733333377777773333333377")
                ],
                "FixedType": [b"A"],
            }
            if test_decimal_and_fixed
            else {}
        ),
    }

    arrow_tbl = pa.Table.from_pydict(
        df_dict,
        schema=schema_to_pyarrow(iceberg_schema, include_field_ids=False),
    )

    tbl = catalog.create_table(
        "namespace.table",
        iceberg_schema,
        partition_spec=PartitionSpec(
            # We have this to offset the indices
            PartitionField(
                iceberg_schema.fields[0].field_id, 0, BucketTransform(32), "bucket"
            ),
            *(
                PartitionField(field.field_id, 0, IdentityTransform(), field.name)
                for field in iceberg_schema.fields[1:]
            ),
        ),
    )

    tbl.append(arrow_tbl)

    expect = pl.DataFrame(df_dict, schema=pl_schema)

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="pyiceberg").collect(),
        expect,
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").collect(),
        expect,
    )

    # Begin inspecting statistics

    assert resolved_table_statistics(tbl) is None

    min_max_statistics = resolved_table_statistics(
        tbl, filter_columns=["height_provider"]
    )
    assert min_max_statistics is not None

    min_max_values = min_max_statistics.with_columns(
        pl.all().cast(pl.String)
    ).transpose(include_header=True)

    assert_frame_equal(
        min_max_values,
        pl.DataFrame(
            [
                ("len", "1"),
                ("height_provider_nc", "0"),
                ("height_provider_min", "1"),
                ("height_provider_max", "1"),
            ],
            orient="row",
            schema=min_max_values.schema,
        ),
    )

    scan_data = new_iceberg_scan_resolver(tbl)._to_dataset_scan_impl(
        filter_columns=pl_schema.names()
    )

    assert isinstance(scan_data, _NativeIcebergScanData)
    assert scan_data.statistics_loader is not None

    non_coalesced_min_max_values = (
        scan_data.statistics_loader.finish(len(scan_data.sources), {})
        .with_columns(pl.all().cast(pl.String))
        .transpose(include_header=True)
    )

    assert_frame_equal(
        non_coalesced_min_max_values,
        pl.DataFrame(
            [
                ("len", "1"),
                ("height_provider_nc", "0"),
                ("height_provider_min", "1"),
                ("height_provider_max", "1"),
                ("BooleanType_nc", "0"),
                ("BooleanType_min", "true"),
                ("BooleanType_max", "true"),
                ("IntegerType_nc", "0"),
                ("IntegerType_min", "1"),
                ("IntegerType_max", "1"),
                ("LongType_nc", "0"),
                ("LongType_min", "1"),
                ("LongType_max", "1"),
                ("FloatType_nc", "0"),
                ("FloatType_min", None),
                ("FloatType_max", None),
                ("DoubleType_nc", "0"),
                ("DoubleType_min", None),
                ("DoubleType_max", None),
                ("DateType_nc", "0"),
                ("DateType_min", "2025-01-01"),
                ("DateType_max", "2025-01-01"),
                ("TimeType_nc", "0"),
                ("TimeType_min", "11:30:00"),
                ("TimeType_max", "11:30:00"),
                ("TimestampType_nc", "0"),
                ("TimestampType_min", "2025-01-01 00:00:00.000000"),
                ("TimestampType_max", "2025-01-01 00:00:00.000000"),
                ("TimestamptzType_nc", "0"),
                ("TimestamptzType_min", "2025-01-01 00:00:00.000000+00:00"),
                ("TimestamptzType_max", "2025-01-01 00:00:00.000000+00:00"),
                ("StringType_nc", "0"),
                ("StringType_min", "A"),
                ("StringType_max", "A"),
                ("BinaryType_nc", "0"),
                ("BinaryType_min", "A"),
                ("BinaryType_max", "A"),
                ("DecimalType_nc", "0"),
                ("DecimalType_min", "1.00"),
                ("DecimalType_max", "1.00"),
                ("DecimalTypeLargeValue_nc", "0"),
                ("DecimalTypeLargeValue_min", "73377733337777733333377777773333333377"),
                ("DecimalTypeLargeValue_max", "73377733337777733333377777773333333377"),
                ("DecimalTypeLargeNegativeValue_nc", "0"),
                (
                    "DecimalTypeLargeNegativeValue_min",
                    "-73377733337777733333377777773333333377",
                ),
                (
                    "DecimalTypeLargeNegativeValue_max",
                    "-73377733337777733333377777773333333377",
                ),
                ("FixedType_nc", "0"),
                ("FixedType_min", "A"),
                ("FixedType_max", "A"),
            ],
            orient="row",
            schema=non_coalesced_min_max_values.schema,
        ),
    )

    # The PyIceberg planner's statistics before coalescing (above) are internal to it,
    # the coalesced statistics are those of the resolved scan.
    min_max_statistics = resolved_table_statistics(
        tbl, filter_columns=pl_schema.names()
    )
    assert min_max_statistics is not None

    coalesced_min_max_values = min_max_statistics.with_columns(
        pl.all().cast(pl.String)
    ).transpose(include_header=True)

    coalesced_ne_non_coalesced = pl.concat(
        [
            non_coalesced_min_max_values.select(
                pl.struct(pl.all()).alias("non_coalesced")
            ),
            coalesced_min_max_values.select(pl.struct(pl.all()).alias("coalesced")),
        ],
        how="horizontal",
    ).filter(pl.first() != pl.last())

    # Float statistics are available after coalescing from an identity partition field.
    assert_frame_equal(
        coalesced_ne_non_coalesced,
        pl.DataFrame(
            [
                (
                    {"column": "FloatType_min", "column_0": None},
                    {"column": "FloatType_min", "column_0": "1.0"},
                ),
                (
                    {"column": "FloatType_max", "column_0": None},
                    {"column": "FloatType_max", "column_0": "1.0"},
                ),
                (
                    {"column": "DoubleType_min", "column_0": None},
                    {"column": "DoubleType_min", "column_0": "1.0"},
                ),
                (
                    {"column": "DoubleType_max", "column_0": None},
                    {"column": "DoubleType_max", "column_0": "1.0"},
                ),
            ],
            orient="row",
            schema=coalesced_ne_non_coalesced.schema,
        ),
    )

    dfiles = [x.file.file_path for x in tbl.scan().plan_files()]
    assert len(dfiles) == 1

    Path(dfiles[0].removeprefix("file://")).unlink()

    expect_file_not_found_err = pytest.raises(
        OSError,
        match=(
            "The system cannot find the file specified"
            if sys.platform == "win32"
            else "No such file or directory"
        ),
    )

    with expect_file_not_found_err:
        pl.scan_iceberg(tbl, reader_override="native").collect()

    iceberg_table_filter_seen = False

    def ensure_filter_skips_file(filter_expr: pl.Expr) -> None:
        nonlocal iceberg_table_filter_seen

        with plmonkeypatch.context() as cx:
            cx.setenv("POLARS_VERBOSE", "1")
            capfd.readouterr()

            assert_frame_equal(
                pl.scan_iceberg(tbl, reader_override="native").filter(filter_expr),
                pl.LazyFrame(schema=pl_schema),
            )

            capture = capfd.readouterr().err

            if "iceberg_table_filter: Some(<redacted>)" in capture:
                assert "allows skipping 0 / 0 files" in capture
                assert (
                    "apply_scan_predicate_to_scan_ir: PredicateFileSkip { no_residual_predicate: false, original_len: 0 }"
                    in capture
                )

                # Scanning with pyiceberg can also skip the file if the predicate
                # can be converted.
                assert_frame_equal(
                    pl.scan_iceberg(tbl, reader_override="pyiceberg").filter(
                        filter_expr
                    ),
                    pl.LazyFrame(schema=pl_schema),
                )

                iceberg_table_filter_seen = True
            else:
                assert "allows skipping 1 / 1 files" in capture
                assert (
                    "apply_scan_predicate_to_scan_ir: PredicateFileSkip { no_residual_predicate: false, original_len: 1 }"
                    in capture
                )

            capfd.readouterr()

            assert_frame_equal(
                pl.scan_iceberg(tbl, reader_override="native")
                .with_row_index()
                .filter(filter_expr),
                pl.LazyFrame(schema=pl_schema).with_row_index(),
            )

            capture = capfd.readouterr().err

            assert "iceberg_table_filter: Some(<redacted>)" not in capture

    # Check different operators
    ensure_filter_skips_file(pl.col("IntegerType") > 1)
    ensure_filter_skips_file(pl.col("IntegerType") != 1)
    ensure_filter_skips_file(pl.col("IntegerType").is_in([0]))

    # Ensure `use_metadata_statistics=False` does not skip based on statistics
    with expect_file_not_found_err:
        pl.scan_iceberg(
            tbl,
            reader_override="native",
            use_metadata_statistics=False,
        ).filter(pl.col("IntegerType") > 1).collect()

    with expect_file_not_found_err:
        pickle.loads(
            pickle.dumps(
                pl.scan_iceberg(
                    tbl,
                    reader_override="native",
                    use_metadata_statistics=False,
                ).filter(pl.col("IntegerType") > 1)
            )
        ).collect()

    # Check different types
    ensure_filter_skips_file(pl.col("BooleanType") < True)
    ensure_filter_skips_file(pl.col("IntegerType") < 1)
    ensure_filter_skips_file(pl.col("LongType") < 1)
    ensure_filter_skips_file(pl.col("FloatType") < 1.0)
    ensure_filter_skips_file(pl.col("DoubleType") < 1.0)
    ensure_filter_skips_file(pl.col("DateType") < datetime.date(2025, 1, 1))
    ensure_filter_skips_file(pl.col("TimeType") < datetime.time(11, 30))
    ensure_filter_skips_file(pl.col("TimestampType") < datetime.datetime(2025, 1, 1))
    ensure_filter_skips_file(
        pl.col("TimestamptzType")
        < pl.lit(datetime.datetime(2025, 1, 1), dtype=pl.Datetime("ms", "UTC"))
    )
    ensure_filter_skips_file(pl.col("StringType") < "A")
    ensure_filter_skips_file(pl.col("BinaryType") < b"A")
    ensure_filter_skips_file(pl.col("DecimalType") < D("1.00"))
    ensure_filter_skips_file(
        pl.col("DecimalTypeLargeValue") < D("73377733337777733333377777773333333377")
    )
    ensure_filter_skips_file(
        pl.col("DecimalTypeLargeNegativeValue")
        < D("-73377733337777733333377777773333333377")
    )
    ensure_filter_skips_file(pl.col("FixedType") < b"A")

    # Check row index. It should have a null_count statistic column of 0.
    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native")
        .with_row_index()
        .filter(pl.col("index").is_null()),
        pl.LazyFrame(schema={"index": pl.get_index_type(), **pl_schema}),
    )

    assert iceberg_table_filter_seen


def test_import_decimal_from_iceberg_binary_repr_sign_extend_29449() -> None:
    from polars._plr import PySeries
    from polars._utils.wrap import wrap_s

    # Iceberg stores the unscaled value as a two's-complement big-endian integer
    # using the minimum number of bytes, so the leading bytes must be sign-extended.
    assert_series_equal(
        wrap_s(
            PySeries._import_decimal_from_iceberg_binary_repr(
                bytes_list=[b"\xf0\xc9\xa7", b"\x04\xe2", b"\x00", b"\xff", None],
                precision=7,
                scale=2,
            )
        ),
        pl.Series(
            [D("-9969.53"), D("12.50"), D("0.00"), D("-0.01"), None],
            dtype=pl.Decimal(precision=7, scale=2),
        ),
    )


@pytest.mark.write_disk
def test_scan_iceberg_negative_decimal_statistics_29449(tmp_path: Path) -> None:
    dtype = pl.Decimal(precision=7, scale=2)

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "profit", DecimalType(7, 2), required=False)
        ),
    )

    tbl.append(
        pa.table({"profit": pa.array([D("-9969.53"), D("12.50")], pa.decimal128(7, 2))})
    )

    expect = pl.DataFrame(
        {"profit": pl.Series([D("-9969.53"), D("12.50")], dtype=dtype)}
    )

    for reader_override in ["native", "pyiceberg"]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override=reader_override).collect(),  # type: ignore[arg-type]
            expect,
        )

        # The lower bound is the 3-byte two's-complement `f0c9a7`. Decoding it as
        # unsigned used to raise a precision error here.
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override=reader_override)  # type: ignore[arg-type]
            .filter(pl.col("profit") > 0)
            .collect(),
            expect.filter(pl.col("profit") > 0),
        )

    min_max_statistics = resolved_table_statistics(tbl, filter_columns=["profit"])
    assert min_max_statistics is not None
    assert_frame_equal(
        min_max_statistics.select("profit_min", "profit_max"),
        pl.DataFrame(
            {
                "profit_min": pl.Series([D("-9969.53")], dtype=dtype),
                "profit_max": pl.Series([D("12.50")], dtype=dtype),
            }
        ),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("x") == D("-5.00"),
        pl.col("x") < 0,
        pl.col("x") <= D("-5.00"),
    ],
)
def test_scan_iceberg_equal_negative_decimal_29462(
    tmp_path: Path, predicate: pl.Expr
) -> None:
    values = [D("-5.00")] * 3
    dtype = pl.Decimal(precision=5, scale=2)

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", DecimalType(5, 2), required=False)),
    )
    tbl.append(pa.table({"x": pa.array(values, pa.decimal128(5, 2))}))

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native")  # type: ignore[arg-type]
        .filter(predicate)
        .collect(),
        pl.DataFrame({"x": pl.Series(values, dtype=dtype)}),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", ["native", "pyiceberg"])
def test_scan_iceberg_decimal_precision_promotion(
    tmp_path: Path, reader_override: Any
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "d", DecimalType(9, 2)),
        ),
    )

    tbl.append(
        pl.DataFrame(
            {"a": [1], "d": pl.Series([D("1.00")], dtype=pl.Decimal(9, 2))}
        ).to_arrow()
    )

    with tbl.update_schema() as u:
        u.update_column("d", DecimalType(10, 2))

    tbl = tbl.catalog.load_table(tbl.name())

    tbl.append(
        pl.DataFrame(
            {"a": [2], "d": pl.Series([D("12345678.90")], dtype=pl.Decimal(10, 2))}
        ).to_arrow()
    )

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override=reader_override).collect(),
        pl.DataFrame(
            {
                "a": [1, 2],
                "d": pl.Series([D("1.00"), D("12345678.90")], dtype=pl.Decimal(10, 2)),
            }
        ),
        check_row_order=False,
    )


@pytest.mark.write_disk
def test_scan_iceberg_categorical_24140(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    next_field_id = partial(next, itertools.count(1))

    iceberg_schema = IcebergSchema(
        NestedField(
            next_field_id(),
            "values",
            StringType(),
        ),
    )

    tbl = catalog.create_table("namespace.table", iceberg_schema)

    df = pl.DataFrame(
        {"values": "A"},
        schema={"values": pl.Categorical()},
    )

    arrow_tbl = df.to_arrow()

    arrow_type = arrow_tbl.schema.field("values").type
    assert arrow_type.index_type == pa.uint32()
    assert arrow_type.value_type == pa.large_string()

    tbl.append(arrow_tbl)

    expect = pl.DataFrame({"values": "A"}, schema={"values": pl.String})

    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override="native").collect(),
        expect,
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", ["native", "pyiceberg"])
def test_scan_iceberg_fast_count(tmp_path: Path, reader_override: Any) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(NestedField(1, "a", LongType())),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame({"a": [0, 1, 2, 3, 4]}).write_iceberg(tbl, mode="append")

    assert (
        pl.scan_iceberg(
            tbl, reader_override=reader_override, use_metadata_statistics=True
        )
        .select(pl.len())
        .collect()
        .item()
        == 5
    )

    assert (
        pl.scan_iceberg(
            tbl, reader_override=reader_override, use_metadata_statistics=True
        )
        .filter(pl.col("a") <= 2)
        .select(pl.len())
        .collect()
        .item()
        == 3
    )
    assert (
        pl.scan_iceberg(
            tbl, reader_override=reader_override, use_metadata_statistics=True
        )
        .head(3)
        .select(pl.len())
        .collect()
        .item()
        == 3
    )

    assert (
        pl.scan_iceberg(
            tbl, reader_override=reader_override, use_metadata_statistics=True
        )
        .slice(1, 3)
        .select(pl.len())
        .collect()
        .item()
        == 3
    )

    # Replace the data file with one of 3 rows whose manifest entry claims 5.
    tbl.delete()
    tbl = _append_hand_built_data_file(
        tbl,
        pa.Table.from_pydict(
            {"a": [0, 1, 2]},
            schema=schema_to_pyarrow(tbl.schema()),
        ),
        record_count=5,
    )
    [task] = tbl.scan().plan_files()
    p = task.file.file_path.removeprefix("file://")

    if reader_override == "pyiceberg":
        return

    assert (
        pl.scan_iceberg(
            tbl, reader_override=reader_override, use_metadata_statistics=True
        )
        .select(pl.len())
        .collect()
        .item()
        == 5
    )

    # `use_metadata_statistics=False` should disable sourcing the row count from
    # Iceberg metadata.

    assert (
        pl.scan_iceberg(
            tbl,
            reader_override=reader_override,
            use_metadata_statistics=False,
        )
        .select(pl.len())
        .collect()
        .item()
        == 3
    )

    assert (
        pickle.loads(
            pickle.dumps(
                pl.scan_iceberg(
                    tbl, reader_override=reader_override, use_metadata_statistics=False
                ).select(pl.len())
            )
        )
        .collect()
        .item()
        == 3
    )

    Path(p).unlink()

    with pytest.raises(
        OSError,
        match=(
            "The system cannot find the file specified"
            if sys.platform == "win32"
            else "No such file or directory"
        ),
    ):
        pl.scan_iceberg(tbl, reader_override=reader_override).collect()

    # `select(len())` should be able to return the result from the Iceberg metadata
    # without looking at the underlying data files.
    assert (
        pl.scan_iceberg(tbl, reader_override=reader_override)
        .select(pl.len())
        .collect()
        .item()
        == 5
    )


def _statistics_catalog(tmp_path: Path) -> SqlCatalog:
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")
    return catalog


def _remove_data_files(tbl: pyiceberg.table.Table) -> None:
    for task in tbl.scan().plan_files():
        Path(task.file.file_path.removeprefix("file://")).unlink()


def _answered_from_statistics(capfd: pytest.CaptureFixture[str]) -> bool:
    return "answered from table statistics" in capfd.readouterr().err


_STATISTICS_FRAMES = [
    {
        "id": [1, 7],
        "v": [None, None],
        "d": [date(2026, 1, 1), date(2025, 3, 4)],
        "ts": [datetime(2026, 1, 1, 12), datetime(2024, 1, 1)],
        "dec": [D("1.25"), D("-3.50")],
        "b": [True, True],
        "t": [time(1, 2), time(23, 59)],
        "s": ["b", "a"],
        "f": [1.5, 2.5],
    },
    {
        "id": [-4, 3],
        "v": [10, None],
        "d": [date(2020, 1, 1), date(2027, 1, 1)],
        "ts": [datetime(2030, 1, 1), datetime(2023, 1, 1)],
        "dec": [D("9.99"), D("0.01")],
        "b": [False, True],
        "t": [time(0, 0), time(12, 0)],
        "s": ["z", "c"],
        "f": [-1.0, 0.5],
    },
]
_STATISTICS_SCHEMA: dict[str, Any] = {"v": pl.Int64, "dec": pl.Decimal(10, 2)}
_STATISTICS_COLUMNS = ["id", "v", "d", "dec", "b", "t"]


def _statistics_table(catalog: SqlCatalog) -> pyiceberg.table.Table:
    for frame in _STATISTICS_FRAMES:
        pl.LazyFrame(frame, schema_overrides=_STATISTICS_SCHEMA).sink_iceberg(
            "ns.t", catalog=catalog, mode="append", create_if_not_exists=True
        )
    return catalog.load_table("ns.t")


@pytest.mark.write_disk
def test_scan_iceberg_aggregates_from_statistics(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    catalog = _statistics_catalog(tmp_path)
    tbl = _statistics_table(catalog)
    aggs = [
        *(
            getattr(pl.col(c), f)().alias(f"{c}_{f}")
            for c in _STATISTICS_COLUMNS
            for f in ["min", "max", "count", "null_count"]
        ),
        # Timestamps: counts only
        pl.col("ts").count().alias("ts_count"),
        pl.col("ts").null_count().alias("ts_null_count"),
        pl.len(),
        (pl.col("id").max() - pl.col("id").min()).alias("range"),
    ]
    expected = pl.concat(
        pl.DataFrame(f, schema_overrides=_STATISTICS_SCHEMA) for f in _STATISTICS_FRAMES
    ).select(aggs)

    # Without data files, only statistics can answer.
    _remove_data_files(tbl)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    assert_frame_equal(pl.scan_iceberg(tbl).select(aggs).collect(), expected)
    assert _answered_from_statistics(capfd)

    with pl.SQLContext() as ctx:
        ctx.register_catalog("lake", catalog)
        out = ctx.execute(
            "SELECT max(id) AS m, min(d) AS n, count(v) AS c, count(*) AS r "
            "FROM lake.ns.t",
            eager=True,
        )
    assert out.row(0) == (7, date(2020, 1, 1), 1, 4)
    assert _answered_from_statistics(capfd)


@pytest.mark.parametrize(
    "query",
    [
        # strings and floats: bounds may be truncated, NaN counts are not known
        lambda lf: lf.select(pl.col("s").max()),
        lambda lf: lf.select(pl.col("f").max()),
        # timestamps: OneLake floors the bounds of Delta tables to milliseconds
        lambda lf: lf.select(pl.col("ts").max()),
        # not every row, or not only aggregates the statistics hold
        lambda lf: lf.filter(pl.col("id") > 1).select(pl.col("id").max()),
        lambda lf: lf.head(3).select(pl.col("id").max()),
        lambda lf: lf.with_row_index().select(pl.col("index").max()),
        lambda lf: lf.select(pl.col("id").max(), pl.col("id").sum().alias("sum")),
        lambda lf: lf.select(pl.col("id").max() + pl.col("id").first()),
        lambda lf: lf.select(pl.col("v").max(), pl.col("id")),
        # nested evaluation contexts: the height or `len()` differ there
        lambda lf: lf.select(pl.col("id").max().over(pl.lit(1))),
        lambda lf: lf.select(
            pl.col("id").max(), pl.lit([10, 20]).list.eval(pl.len()).alias("x")
        ),
    ],
)
@pytest.mark.write_disk
def test_scan_iceberg_aggregates_need_exact_statistics(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    tbl = _statistics_table(_statistics_catalog(tmp_path))
    expected = query(pl.scan_iceberg(tbl)).collect(
        optimizations=pl.QueryOptFlags.none()
    )
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    out = query(pl.scan_iceberg(tbl)).collect()

    assert not _answered_from_statistics(capfd)
    assert_frame_equal(out, expected, check_row_order=False)


@pytest.mark.write_disk
def test_scan_iceberg_aggregates_from_statistics_fall_back(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    catalog = _statistics_catalog(tmp_path)
    # No bounds for `id`
    tbl = catalog.create_table(
        ("ns", "counts"),
        IcebergSchema(NestedField(1, "id", LongType())),
        properties={"write.metadata.metrics.column.id": "counts"},
    )
    pl.DataFrame({"id": [1, 5]}).write_iceberg(tbl, mode="append")
    tbl = catalog.load_table(("ns", "counts"))
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    max_id = pl.col("id").max()
    assert pl.scan_iceberg(tbl).select(max_id).collect().item() == 5
    assert not _answered_from_statistics(capfd)

    # Deleted rows are still in the statistics.
    tbl = _statistics_table(catalog)
    paths = [task.file.file_path for task in tbl.scan().plan_files()]
    tbl = _add_position_deletes(tbl, {paths[0]: [0, 1]})
    expected = (
        pl.scan_iceberg(tbl)
        .select(max_id)
        .collect(optimizations=pl.QueryOptFlags.none())
    )
    capfd.readouterr()
    assert_frame_equal(pl.scan_iceberg(tbl).select(max_id).collect(), expected)
    assert not _answered_from_statistics(capfd)

    # Opted out, or without optimizations
    tbl = catalog.create_table(
        ("ns", "o"), IcebergSchema(NestedField(1, "id", LongType()))
    )
    pl.DataFrame({"id": [1, 5]}).write_iceberg(tbl, mode="append")
    tbl = catalog.load_table(("ns", "o"))
    capfd.readouterr()
    lf = pl.scan_iceberg(tbl, use_metadata_statistics=False).select(max_id)
    assert lf.collect().item() == 5
    assert not _answered_from_statistics(capfd)
    lf = pl.scan_iceberg(tbl).select(max_id)
    assert lf.collect(optimizations=pl.QueryOptFlags.none()).item() == 5
    assert not _answered_from_statistics(capfd)
    assert lf.collect().item() == 5
    assert _answered_from_statistics(capfd)


@pytest.mark.write_disk
def test_scan_iceberg_aggregates_from_statistics_promoted_and_empty(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    catalog = _statistics_catalog(tmp_path)
    aggs = [
        pl.col("id").min().alias("min"),
        pl.col("id").max().alias("max"),
        pl.col("id").count().alias("count"),
        pl.len(),
    ]
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    tbl = catalog.create_table(
        ("ns", "e"), IcebergSchema(NestedField(1, "id", LongType()))
    )
    capfd.readouterr()
    assert pl.scan_iceberg(tbl).select(aggs).collect().row(0) == (None, None, 0, 0)
    assert _answered_from_statistics(capfd)

    # Bounds of files written before an int -> long promotion are 4 bytes.
    tbl = catalog.create_table(
        ("ns", "p"), IcebergSchema(NestedField(1, "id", IntegerType()))
    )
    pl.DataFrame({"id": pl.Series([3, -7], dtype=pl.Int32)}).write_iceberg(
        tbl, mode="append"
    )
    with tbl.update_schema() as update:
        update.update_column("id", LongType())
    tbl = catalog.load_table(("ns", "p"))
    pl.DataFrame({"id": [2**40, 1]}).write_iceberg(tbl, mode="append")
    tbl = catalog.load_table(("ns", "p"))
    _remove_data_files(tbl)
    capfd.readouterr()

    assert pl.scan_iceberg(tbl).select(aggs).collect().row(0) == (-7, 2**40, 4, 4)
    assert _answered_from_statistics(capfd)


@pytest.mark.write_disk
def test_scan_iceberg_aggregates_from_statistics_requests(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Statistics are only asked for when they can answer the whole select.
    tbl = _statistics_table(_statistics_catalog(tmp_path))
    requests = []
    to_dataset_scan = IcebergScanResolver.to_dataset_scan

    def record(self: Any, *args: Any, **kwargs: Any) -> Any:
        requests.append(kwargs.get("statistics_columns"))
        return to_dataset_scan(self, *args, **kwargs)

    plmonkeypatch.setattr(IcebergScanResolver, "to_dataset_scan", record)
    max_id = pl.col("id").max()
    cases: list[tuple[dict[str, Any], list[pl.Expr], list[str] | None]] = [
        ({}, [max_id, pl.col("s").count()], ["id", "s"]),
        ({}, [max_id, pl.col("s").max()], None),
        ({"use_metadata_statistics": False}, [max_id], None),
        ({"reader_override": "pyiceberg"}, [max_id], None),
    ]
    for scan_kwargs, exprs, statistics_columns in cases:
        requests.clear()
        lf = pl.scan_iceberg(tbl, **scan_kwargs).select(exprs)
        expected = lf.collect(optimizations=pl.QueryOptFlags.none())
        requests.clear()
        assert_frame_equal(lf.collect(), expected)
        assert requests[0] == statistics_columns
        assert len(requests) == 1


@pytest.mark.write_disk
def test_scan_iceberg_aggregates_from_statistics_duplicated_subplan(
    tmp_path: Path,
) -> None:
    tbl = _statistics_table(_statistics_catalog(tmp_path))
    for expr in [pl.col("id").max(), pl.col("s").max()]:
        q = pl.scan_iceberg(tbl).select(expr)
        expected = pl.concat([q, q]).collect(optimizations=pl.QueryOptFlags.none())
        assert_frame_equal(pl.concat([q, q]).collect(), expected)


@pytest.mark.write_disk
def test_scan_iceberg_aggregates_from_statistics_empty_nested(tmp_path: Path) -> None:
    catalog = _statistics_catalog(tmp_path)
    tbl = catalog.create_table(
        ("ns", "l"),
        IcebergSchema(
            NestedField(1, "xs", ListType(2, LongType(), element_required=False))
        ),
    )
    lf = pl.scan_iceberg(tbl).select(pl.col("xs").min())
    expected = pl.DataFrame({"xs": [None]}, schema={"xs": pl.List(pl.Int64)})
    assert_frame_equal(lf.collect(optimizations=pl.QueryOptFlags.none()), expected)
    assert_frame_equal(lf.collect(), expected)


@pytest.mark.write_disk
def test_scan_iceberg_passes_source_sizes(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
    )
    expected = pl.DataFrame({"a": [1, 2, 3]})
    tbl.append(expected.to_arrow())

    lf, scan_args = resolve_scan(tbl)
    assert scan_args["source_sizes"] == [
        task.file.file_size_in_bytes for task in tbl.scan().plan_files()
    ]
    assert_frame_equal(lf.collect(), expected)


def test_scan_iceberg_idxsize_limit() -> None:
    if isinstance(pl.get_index_type(), pl.UInt64):
        assert (
            pl.scan_parquet([b""], schema={}, _row_count=(1 << 32, 0))
            .select(pl.len())
            .collect()
            .item()
            == 1 << 32
        )

        return

    f = io.BytesIO()

    pl.DataFrame({"x": 1}).write_parquet(f)

    q = pl.scan_parquet([f.getvalue()], schema={"x": pl.Int64}, _row_count=(1 << 32, 0))

    assert_frame_equal(q.collect(), pl.DataFrame({"x": 1}))

    with pytest.raises(
        pl.exceptions.ComputeError,
        match=r"row count \(4294967296\) exceeded maximum supported of 4294967295.*Consider installing 'polars\[rt64\]'.",
    ):
        q.select(pl.len()).collect()


@pytest.mark.write_disk
def test_iceberg_filter_bool_26474(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "test", uri="sqlite:///:memory:", warehouse=format_file_uri_iceberg(tmp_path)
    )
    catalog.create_namespace("default")
    tbl = catalog.create_table(
        "default.test",
        IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "foo", BooleanType()),
        ),
    )

    schema = {"id": pl.Int64, "foo": pl.Boolean}

    dfs = [
        pl.DataFrame({"id": [1], "foo": [True]}, schema=schema),
        pl.DataFrame({"id": [2], "foo": [False]}, schema=schema),
        pl.DataFrame({"id": [3], "foo": [None]}, schema=schema),
    ]

    for df in dfs:
        df.write_iceberg(tbl, mode="append")

    assert sum(1 for _ in tbl.scan().plan_files()) == 3

    dfs_concat = pl.concat(dfs)

    for predicate in [
        pl.col("foo"),
        ~pl.col("foo"),
        pl.col("foo") & pl.col("foo"),
        pl.col("foo") | pl.col("foo"),
        pl.col("foo") ^ pl.col("foo"),
        pl.col("foo") & ~pl.col("foo"),
        pl.col("foo") | ~pl.col("foo"),
        pl.col("foo") ^ pl.col("foo"),
        pl.col("foo") & pl.col("foo") | pl.col("foo"),
        pl.col("foo") | pl.col("foo") & pl.col("foo"),
        pl.col("foo") == True,  # noqa: E712
        pl.col("foo") == False,  # noqa: E712
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            dfs_concat.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", ["native", "pyiceberg"])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize(
    ("predicate", "expected_filter_factory"),
    [
        (pl.col("value") == float("nan"), lambda: IsNaN("value")),
        (pl.col("value") != float("nan"), lambda: NotNaN("value")),
        (
            pl.col("value").eq_missing(float("nan")),
            lambda: And(IsNaN("value"), Not(IsNull("value"))),
        ),
        (
            pl.col("value").ne_missing(float("nan")),
            lambda: Or(NotNaN("value"), IsNull("value")),
        ),
        (pl.col("value") > float("nan"), lambda: None),
    ],
)
def test_scan_iceberg_nan_comparisons(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    reader_override: Literal["native", "pyiceberg"],
    dtype: pl.DataType,
    predicate: pl.Expr,
    expected_filter_factory: Callable[[], Any | None],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(
                2,
                "value",
                FloatType() if dtype == pl.Float32 else DoubleType(),
                required=False,
            ),
        ),
    )
    df = pl.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "value": pl.Series([None, float("nan"), 1.0, 2.0], dtype=dtype),
        }
    )
    df.write_iceberg(tbl, mode="append")

    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
    capfd.readouterr()
    actual = (
        pl.scan_iceberg(tbl, reader_override=reader_override)
        .filter(predicate)
        .collect()
    )
    capture = capfd.readouterr().err

    assert_frame_equal(actual, df.filter(predicate), check_row_order=False)
    assert f"iceberg_table_filter = {expected_filter_factory()!r}" in capture


@pytest.mark.write_disk
def test_scan_iceberg_partial_and_pushdown(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")
    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", DoubleType()),
        ),
    )
    tbl = catalog.load_table("namespace.table")
    pl.DataFrame(
        {"a": [1, 2, 3], "b": [10.0, 20.0, 30.0]},
    ).write_iceberg(tbl, mode="append")

    # a > 1 is convertible; cast is not
    q = pl.scan_iceberg(tbl).filter(
        (pl.col("a") > 1) & (pl.col("b").cast(pl.Int64) > 0)
    )

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    # Verify: partial predicate was pushed
    assert "pyarrow_predicate = " in capture
    assert "pa.compute.field('a') > 1" in capture
    # Verify: correctness
    assert len(result) == 2
    assert result["a"].to_list() == [2, 3]

    # Arithmetic lowers to a pyarrow expression but has no PyIceberg equivalent,
    # so only the other conjunct makes it into the table filter.
    q = pl.scan_iceberg(tbl).filter((pl.col("a") > 1) & (pl.col("b") * 2 > 40.0))

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    assert "pa.compute.field('b') *" in capture
    assert result["a"].to_list() == [3]


@pytest.mark.write_disk
def test_scan_iceberg_is_in_pushdown(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")

    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")
    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", StringType()),
        ),
    )
    tbl = catalog.load_table("namespace.table")
    pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).write_iceberg(
        tbl, mode="append"
    )

    q = pl.scan_iceberg(tbl).filter(pl.col("b").is_in(["x", "z"]))

    capfd.readouterr()
    result = q.collect()
    capture = capfd.readouterr().err

    # Verify: `is_in` is lowered into the pyarrow predicate
    assert 'isin(["x","z"])' in capture
    # Verify: correctness
    assert result["a"].to_list() == [1, 3]


@pytest.mark.write_disk
def test_scan_iceberg_is_in_pushdown_thousands_separator(tmp_path: Path) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")
    catalog.create_table(
        "namespace.table", IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl = catalog.load_table("namespace.table")
    for v in [1000, 2000, 5]:
        pl.DataFrame({"a": [v]}).write_iceberg(tbl, mode="append")

    # The pushed-down list must not be rendered as `[1,000,2,000]`.
    with pl.Config(thousands_separator=","):
        result = pl.scan_iceberg(tbl).filter(pl.col("a").is_in([1000, 2000])).collect()

    assert sorted(result["a"].to_list()) == [1000, 2000]


@pytest.mark.write_disk
def test_scan_iceberg_row_estimate(
    tmp_path: Path,
    write_position_deletes: WritePositionDeletes,  # noqa: F811
) -> None:
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")

    catalog.create_table(
        "namespace.table",
        IcebergSchema(NestedField(1, "a", LongType())),
    )

    tbl = catalog.load_table("namespace.table")

    pl.DataFrame({"a": [0, 1, 2, 3, 4]}).write_iceberg(tbl, mode="append")

    q = pl.scan_iceberg(tbl, use_metadata_statistics=True)
    plan = q.explain()

    assert "ESTIMATED ROWS: 5" in plan

    file_paths = [
        _normalize_windows_iceberg_file_uri(x.file.file_path)
        for x in tbl.scan().plan_files()
    ]

    deletion_files = (  # type: ignore[var-annotated]
        "iceberg",
        (
            {
                0: [
                    write_position_deletes(pl.Series([1, 2])),
                ],
            },
            {},
        ),
    )

    q = pl.scan_parquet(
        file_paths,
        _deletion_files=deletion_files,  # type: ignore[arg-type]
        _row_count=(5, 2),
    )
    plan = q.explain()

    assert "ESTIMATED ROWS: 3" in plan
    assert q.select(pl.len()).collect().item() == 3
    assert q.collect().height == 3


def test_convert_iceberg_storage_options_dot_filtering() -> None:
    from polars.io.iceberg._dataset import (
        _convert_iceberg_to_object_store_storage_options,
    )

    result = _convert_iceberg_to_object_store_storage_options(
        {
            "user": "foo",
            "hdfs.host": "localhost",
            "hdfs.port": "9005",
            # "dfs.replication": "3",
            # "write.parquet.compression": "zstd",
            "other.foo": "bar",
        }
    )

    # keep
    assert result["user"] == "foo"
    assert result["hdfs.host"] == "localhost"
    assert result["hdfs.port"] == "9005"

    # drop
    assert "dfs.replication" not in result
    assert "write.parquet.compression" not in result
    assert "other.foo" not in result


@pytest.mark.write_disk
def test_scan_iceberg_v3_field_initial_default(tmp_path: Path) -> None:
    table, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "height_provider", IntegerType()))
    )

    pl.LazyFrame(
        {"height_provider": 1},
        schema={"height_provider": pl.Int32},
    ).sink_iceberg(table, mode="append")

    md_path = Path(
        table.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())

    _upgrade_to_v3(md_object)
    md_object["schemas"][-1]["fields"] += [
{ "id": 102, "name": "BooleanType", "required": False, "type": "boolean", "initial-default": True },
{ "id": 103, "name": "IntegerType", "required": False, "type": "int", "initial-default": 1 },
{ "id": 104, "name": "LongType", "required": False, "type": "long", "initial-default": 1 },
{ "id": 105, "name": "FloatType", "required": False, "type": "float", "initial-default": 1.0 },
{ "id": 106, "name": "DoubleType", "required": False, "type": "double", "initial-default": 1.0 },
{ "id": 107, "name": "DateType", "required": False, "type": "date", "initial-default": "2025-01-01" },
{ "id": 108, "name": "TimeType", "required": False, "type": "time", "initial-default": "11:30:00" },
{ "id": 109, "name": "TimestampType", "required": False, "type": "timestamp", "initial-default": "2025-01-01T00:00:00" },
{ "id": 110, "name": "TimestamptzType", "required": False, "type": "timestamptz", "initial-default": "2025-01-01T00:00:00+00:00" },
{ "id": 111, "name": "StringType", "required": False, "type": "string", "initial-default": "A" },
{ "id": 112, "name": "BinaryType", "required": False, "type": "binary", "initial-default": "41" },
{ "id": 113, "name": "DecimalType", "required": False, "type": "decimal(18, 2)", "initial-default": "1.00" },
{ "id": 114, "name": "FixedType", "required": False, "type": "fixed[1]", "initial-default": "41" },
{ "id": 115, "name": "UUIDType", "required": False, "type": "uuid", "initial-default": "30303030-3131-3131-3030-303031313131" }
]  # fmt: skip

    md_path.write_text(json.dumps(md_object))
    table = catalog.load_table(table.name())
    expect = _TableDataAllTypes.new().polars_df

    assert_frame_equal(
        pl.scan_iceberg(table).collect(),
        expect,
    )


@pytest.mark.write_disk
def test_scan_iceberg_struct_field_initial_default_null_parent(
    tmp_path: Path,
) -> None:
    # A non-null default is still null where the parent struct is null.
    table, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "s", StructType(NestedField(2, "a", LongType())))
        ),
    )

    schema = {"s": pl.Struct({"a": pl.Int64})}
    pl.DataFrame({"s": [{"a": 1}, {"a": 2}]}, schema=schema).write_iceberg(
        table, mode="append"
    )
    pl.DataFrame({"s": [None, {"a": 3}]}, schema=schema).write_iceberg(
        table, mode="append"
    )

    md_path = Path(
        table.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())
    _upgrade_to_v3(md_object)
    md_object["schemas"][-1]["fields"][0]["type"]["fields"].append(
        {"id": 3, "name": "b", "required": False, "type": "long", "initial-default": 5}
    )
    md_path.write_text(json.dumps(md_object))
    table = catalog.load_table(table.name())

    lf = pl.scan_iceberg(table)
    expect = pl.DataFrame(
        {"s": [None]}, schema={"s": pl.Struct({"a": pl.Int64, "b": pl.Int64})}
    )

    assert_frame_equal(lf.filter(pl.col("s").is_null()).collect(), expect)
    assert_frame_equal(
        lf.filter(pl.col("s").struct.field("b").is_null()).collect(), expect
    )
    assert_frame_equal(
        lf.filter(pl.col("s").struct.field("b") == 5).collect(),
        pl.DataFrame(
            {"s": [{"a": 1, "b": 5}, {"a": 2, "b": 5}, {"a": 3, "b": 5}]},
            schema={"s": pl.Struct({"a": pl.Int64, "b": pl.Int64})},
        ),
        check_row_order=False,
    )


def test_scan_iceberg_self_join_28465(tmp_path: Path) -> None:
    table, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "x", LongType()))
    )

    pl.DataFrame({"x": 1}).write_iceberg(table, mode="append")

    lf = pl.scan_iceberg(table)
    q = lf.join(lf, on="x")

    assert_frame_equal(q.collect(), pl.DataFrame({"x": 1}))


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize("query_kind", ["projection", "predicate"])
def test_scan_iceberg_branch_caches_29345(
    tmp_path: Path, engine: EngineType, query_kind: str
) -> None:
    table, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()),
            NestedField(2, "http_method", StringType()),
            NestedField(3, "endpoint", StringType()),
        ),
    )
    pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "http_method": ["GET", "POST", "PUT", "DELETE", "PATCH"],
            "endpoint": ["/a", None, "/c", None, "/e"],
        }
    ).write_iceberg(table, mode="append")

    lf = pl.scan_iceberg(table, reader_override="pyiceberg")
    if query_kind == "projection":
        left = lf.filter(pl.col("id") > 0)
        right = lf.filter(pl.col("endpoint").is_not_null()).select("id").limit(2)
        q = left.join(right, on="id", how="semi").select("id", "http_method")
        expected = pl.DataFrame({"id": [1, 3], "http_method": ["GET", "PUT"]})
    else:
        low = lf.filter(pl.col("id") <= 2).select("id")
        high = lf.filter(pl.col("id") >= 4).select("id")
        q = pl.concat([low, high])
        expected = pl.DataFrame({"id": [1, 2, 4, 5]})

    for _ in range(2):
        assert_frame_equal(q.collect(engine=engine), expected, check_row_order=False)


def test_scan_iceberg_schema_change_24498(
    tmp_path: Path,
) -> None:
    table, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )

    df1 = pl.DataFrame([{"a": 1}])
    df1.write_iceberg(table, mode="append")

    df2 = df1.with_columns(b=pl.col("a") * 2)

    with table.update_schema() as update_schema:
        update_schema.union_by_name(df2.to_arrow().schema)

    df2.write_iceberg(table, mode="overwrite")

    assert pl.scan_iceberg(
        table,
        snapshot_id=table.snapshots()[0].snapshot_id,
    ).collect_schema() == {"a": pl.Int64}

    assert pl.scan_iceberg(
        table,
        snapshot_id=table.snapshots()[1].snapshot_id,
    ).collect_schema() == {"a": pl.Int64, "b": pl.Int64}

    assert pl.scan_iceberg(
        table,
        snapshot_id=table.snapshots()[2].snapshot_id,
    ).collect_schema() == {"a": pl.Int64, "b": pl.Int64}


@pytest.mark.write_disk
def test_scan_iceberg_renamed_column_with_pruned_metadata(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Pruning must preserve renamed columns, which Iceberg maps by field ID.
    catalog = SqlCatalog(
        "default",
        uri="sqlite:///:memory:",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("namespace")
    catalog.create_table(
        "namespace.table",
        IcebergSchema(
            NestedField(1, "old", IntegerType()),
            NestedField(2, "other", IntegerType()),
        ),
    )

    tbl = catalog.load_table("namespace.table")
    pl.DataFrame(
        {"old": [1, 2, 3], "other": [4, 5, 6]},
        schema={"old": pl.Int32, "other": pl.Int32},
    ).write_iceberg(tbl, mode="append")

    with tbl.update_schema() as sch:
        sch.rename_column("old", "new")

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    lf = scan_resolved_heavy(tbl).select("new")

    assert lf.collect().to_series().to_list() == [1, 2, 3]
    # 1 of 2 columns kept.
    assert lf._ldf._retained_parquet_footers(columns=True) == [[(0, 1)]]


def _count_opens(
    monkeypatch: pytest.MonkeyPatch, tbl: pyiceberg.table.Table, suffix: str = ".avro"
) -> list[str]:
    from polars.io.iceberg._cache import CachingFileIO

    assert not isinstance(tbl.io, CachingFileIO)

    file_io_type = type(tbl.io)
    original_new_input = file_io_type.new_input
    opened: list[str] = []

    def new_input(self: Any, location: str) -> Any:
        if location.endswith(suffix):
            opened.append(location)
        return original_new_input(self, location)

    monkeypatch.setattr(file_io_type, "new_input", new_input)
    return opened


@pytest.mark.write_disk
def test_scan_iceberg_metadata_file_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polars.io.iceberg._cache import CachingFileIO, reset_metadata_file_cache

    reset_metadata_file_cache()

    try:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
        )
        for i in range(3):
            pl.DataFrame({"a": [i]}).write_iceberg(tbl, mode="append")

        opened = _count_opens(monkeypatch, tbl)
        expected = pl.DataFrame({"a": [0, 1, 2]})

        assert_frame_equal(
            pl.scan_iceberg(tbl).collect(), expected, check_row_order=False
        )
        first_scan = set(opened)
        assert first_scan
        assert not isinstance(tbl.io, CachingFileIO)

        opened.clear()
        assert_frame_equal(
            pl.scan_iceberg(tbl).collect(), expected, check_row_order=False
        )
        assert opened == []

        # After a commit, files read by earlier scans are not fetched again.
        pl.DataFrame({"a": [3]}).write_iceberg(tbl, mode="append")
        opened.clear()
        assert_frame_equal(
            pl.scan_iceberg(tbl).collect(),
            pl.DataFrame({"a": [0, 1, 2, 3]}),
            check_row_order=False,
        )
        assert first_scan.isdisjoint(opened)
    finally:
        reset_metadata_file_cache()


@pytest.mark.write_disk
def test_scan_iceberg_metadata_file_cache_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    from polars.io.iceberg._cache import reset_metadata_file_cache

    plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "0")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    reset_metadata_file_cache()

    try:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
        )
        pl.DataFrame({"a": [1]}).write_iceberg(tbl, mode="append")

        opened = _count_opens(monkeypatch, tbl)

        assert pl.scan_iceberg(tbl).collect().item() == 1
        first_scan = len(opened)
        assert first_scan > 0

        opened.clear()
        assert pl.scan_iceberg(tbl).collect().item() == 1
        assert len(opened) == first_scan
        assert "metadata file cache: bypassed: disabled" in capfd.readouterr().err
    finally:
        reset_metadata_file_cache()


def test_iceberg_metadata_file_cache_eviction() -> None:
    from polars.io.iceberg._cache import CacheStats, IcebergMetadataFileCache

    cache = IcebergMetadataFileCache(max_bytes=10)
    stats = CacheStats()

    cache.put("a", b"123456", stats)
    cache.put("b", b"123456", stats)
    assert cache.get("a") is None
    assert cache.get("b") == b"123456"
    assert stats.evicted == 1
    assert "POLARS_ICEBERG_METADATA_FILE_CACHE_MB" in stats.describe(cache)

    # Entries larger than the budget are not stored.
    cache.put("c", b"12345678901", stats)
    assert cache.get("c") is None
    assert stats.too_large == 1

    fetches: list[str] = []

    def fetch() -> bytes:
        fetches.append("fetch")
        return b"1234"

    assert cache.get_or_fetch("d", fetch, stats) == b"1234"
    assert cache.get_or_fetch("d", fetch, stats) == b"1234"
    assert len(fetches) == 1
    assert (stats.hits, stats.misses) == (1, 1)
    # The miss on `d` evicted `b`.
    assert stats.evicted == 2

    def fetch_fail() -> bytes:
        raise OSError

    # A failed fetch is not cached.
    with pytest.raises(OSError):
        cache.get_or_fetch("e", fetch_fail, stats)
    assert cache.get_or_fetch("e", fetch, stats) == b"1234"
    assert len(fetches) == 2


_UUID = "0b9d4f5e-1c2a-4b3d-8e7f-6a5b4c3d2e1f"


@pytest.mark.parametrize(
    ("location", "cacheable"),
    [
        (f"s3://bucket/tbl/metadata/snap-1-1-{_UUID}.avro", True),
        (f"s3://bucket/{_UUID}/metadata/snap-1-1-2.avro", False),
        (f"s3://bucket/tbl/metadata/00001-{_UUID}.metadata.json", True),
        (f"s3://bucket/tbl/metadata/00001-{_UUID}.gz.metadata.json", True),
        (f"s3://bucket/{_UUID}/metadata/v1.metadata.json", False),
        (f"C:\\warehouse\\tbl\\metadata\\snap-1-1-{_UUID}.avro", True),
        (f"C:\\warehouse\\{_UUID}\\metadata\\v1.metadata.json", False),
        (f"tbl/metadata/00001-{_UUID}.metadata.json", False),
        (f"file:tbl/metadata/snap-1-1-{_UUID}.avro", False),
    ],
)
def test_iceberg_metadata_file_cacheable(location: str, cacheable: bool) -> None:
    from polars.io.iceberg._cache import _is_cacheable_metadata_file

    assert _is_cacheable_metadata_file(location) is cacheable


@pytest.mark.write_disk
def test_iceberg_load_static_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO
    from pyiceberg.table import StaticTable

    from polars.io.iceberg._cache import load_static_table, reset_metadata_file_cache

    reset_metadata_file_cache()

    try:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
        )
        location = tbl.metadata_location
        properties = {"s3.region": "eu-central-1"}

        # Matches `StaticTable.from_metadata`.
        expected = StaticTable.from_metadata(location, properties=properties)
        first, stats = load_static_table(location, properties)
        assert type(first) is type(expected)
        assert first.name() == expected.name()
        assert first.metadata_location == expected.metadata_location
        assert first.metadata == expected.metadata
        assert type(first.io) is type(expected.io)
        assert first.io.properties == expected.io.properties
        assert type(first.catalog) is type(expected.catalog)
        assert (stats.hits, stats.misses) == (0, 1)

        # Later loads read the cached file and build their own table and FileIO.
        second, stats = load_static_table(location, properties)
        assert (stats.hits, stats.misses) == (1, 0)
        assert second is not first
        assert second.io is not first.io
        assert second.metadata == first.metadata

        # Relative paths resolve against the working directory.
        monkeypatch.chdir(tmp_path)
        relative = os.path.relpath(location.removeprefix("file://"))
        _, stats = load_static_table(relative, properties)
        assert stats.bypass == "relative path"

        # A FileIO that writes to its properties, as adlfs does, changes neither
        # the caller's properties nor the cache scope.
        original_new_input = PyArrowFileIO.new_input

        def new_input(self: Any, location: str) -> Any:
            self.properties.setdefault("adls.account-name", "onelake")
            return original_new_input(self, location)

        monkeypatch.setattr(PyArrowFileIO, "new_input", new_input)
        reset_metadata_file_cache()
        load_static_table(location, properties)
        _, stats = load_static_table(location, properties)
        assert (stats.hits, stats.misses) == (1, 0)
        assert properties == {"s3.region": "eu-central-1"}
    finally:
        reset_metadata_file_cache()


def test_iceberg_metadata_file_cache_invalid_size(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    from polars.io.iceberg._cache import (
        get_metadata_file_cache,
        reset_metadata_file_cache,
    )

    try:
        for value in ("256MiB", "-1"):
            plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", value)
            reset_metadata_file_cache()
            with pytest.raises(
                ValueError, match="POLARS_ICEBERG_METADATA_FILE_CACHE_MB"
            ):
                get_metadata_file_cache()

        plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "5")
        reset_metadata_file_cache()
        assert get_metadata_file_cache().max_bytes == 5 * 2**20
    finally:
        reset_metadata_file_cache()


@pytest.mark.write_disk
def test_iceberg_caching_file_io_scope(tmp_path: Path) -> None:
    from pyiceberg.catalog.rest.auth import NoopAuthManager
    from pyiceberg.io.pyarrow import PyArrowFileIO

    from polars.io.iceberg._cache import CachingFileIO, IcebergMetadataFileCache

    cache = IcebergMetadataFileCache(max_bytes=1024)

    manifest = tmp_path / f"{uuid.uuid4()}-m0.avro"
    manifest.write_bytes(b"data")
    no_uuid = tmp_path / "manifest.avro"
    no_uuid.write_bytes(b"data")

    # (hits, misses) of one read.
    miss, hit, bypass = (0, 1), (1, 0), (0, 0)

    def read(
        properties: dict[str, Any], path: Path = manifest, file_io_cls: Any = None
    ) -> tuple[int, int]:
        file_io = CachingFileIO((file_io_cls or PyArrowFileIO)(properties), cache)
        with file_io.new_input(format_file_uri_iceberg(path)).open() as f:
            assert f.read() == b"data"
        return file_io.stats.hits, file_io.stats.misses

    assert read({"s3.access-key-id": "a"}) == miss

    # Table metadata pointers do not change the scope.
    pointers = {"metadata_location": "v2", "previous_metadata_location": "v1"}
    assert read({"s3.access-key-id": "a", **pointers}) == hit

    # Entries are not shared across credentials.
    assert read({"s3.access-key-id": "b"}) == miss

    # Values that are not plain bypass the cache.
    class Redacted(str):
        def __repr__(self) -> str:
            return "'***'"

    class CustomAuthManager(NoopAuthManager):  # type: ignore[misc]
        pass

    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic

    for opaque in (
        {"s3.secret-access-key": Redacted("x")},
        {"auth": cyclic},
        {"auth": {"type": "basic", "basic": {"password": Redacted("x")}}},
        {"auth": {1: "x"}},
        {"auth": [[0] * 200] * 200},
        {"auth.manager": CustomAuthManager()},
    ):
        assert read({"s3.access-key-id": "a", **opaque}) == bypass

    # Nested settings are scoped by content.
    basic_a = {"auth": {"type": "basic", "basic": {"username": "a", "password": "x"}}}
    basic_b = {"auth": {"type": "basic", "basic": {"username": "b", "password": "y"}}}
    assert read({"s3.access-key-id": "a", **basic_a}) == miss
    assert read({"s3.access-key-id": "a", **basic_a}) == hit
    assert read({"s3.access-key-id": "a", **basic_b}) == miss

    # PyIceberg's built-in REST auth managers do not change the scope.
    for m in (NoopAuthManager(), NoopAuthManager()):
        assert read({"s3.access-key-id": "a", "auth.manager": m}) == hit

    # FileIO classes other than PyIceberg's built-in ones bypass the cache.
    class CustomFileIO(PyArrowFileIO):  # type: ignore[misc]
        pass

    assert read({"s3.access-key-id": "a"}, file_io_cls=CustomFileIO) == bypass

    # File names without a UUID are not cached.
    assert read({"s3.access-key-id": "a"}, no_uuid) == bypass
    assert len(cache) == 4


@pytest.mark.write_disk
def test_iceberg_caching_file_io_copy_pickle(tmp_path: Path) -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO

    from polars.io.iceberg._cache import CachingFileIO, IcebergMetadataFileCache

    manifest = tmp_path / f"{uuid.uuid4()}-m0.avro"
    manifest.write_bytes(b"data")

    file_io = CachingFileIO(PyArrowFileIO(), IcebergMetadataFileCache(1024))

    for copied in (
        copy.copy(file_io),
        copy.deepcopy(file_io),
        pickle.loads(pickle.dumps(file_io)),
    ):
        input_file = copied.new_input(format_file_uri_iceberg(manifest))
        with input_file.open(False) as f:
            assert f.read() == b"data"


def _pyiceberg_read_cached(location: str) -> bytes:
    return b""


def test_iceberg_caching_file_io_forwards_private() -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO

    from polars.io.iceberg._cache import CachingFileIO, IcebergMetadataFileCache

    # PyIceberg reads private FileIO attributes.
    inner = PyArrowFileIO()
    inner._polars_test_attr = 1  # type: ignore[attr-defined]
    # PyIceberg's own cache, as with `io.manifest.cache-enabled`.
    inner._read_cached = _pyiceberg_read_cached  # type: ignore[attr-defined]
    file_io = CachingFileIO(inner, IcebergMetadataFileCache(1024))
    for wrapper in (file_io, copy.copy(file_io)):
        assert wrapper._polars_test_attr == 1  # type: ignore[attr-defined]
        assert wrapper._read_cached is None
    # Used when this cache is bypassed.
    bypassed = CachingFileIO(inner, IcebergMetadataFileCache(0))
    assert bypassed._read_cached is _pyiceberg_read_cached

    copied = pickle.loads(pickle.dumps(CachingFileIO(PyArrowFileIO(), file_io.cache)))
    assert isinstance(copied, CachingFileIO)
    assert copied._read_cached is None
    # The wrapper's own fields are never forwarded.
    bare = CachingFileIO.__new__(CachingFileIO)
    with pytest.raises(AttributeError):
        bare._inner


def test_iceberg_server_side_planning_table_config() -> None:
    from types import SimpleNamespace

    from polars.io.iceberg._planning import _server_side_planning

    class Catalog:
        def supports_server_side_planning(self) -> bool:
            return True

    class TableConfigCatalog:
        # As PyIceberg after 0.12.
        def supports_server_side_planning(
            self, table_config: dict[str, str] | None = None
        ) -> bool:
            return (table_config or {}).get("scan-planning-mode") == "server"

    class ForwardingCatalog(TableConfigCatalog):
        def supports_server_side_planning(self, *args: Any, **kwargs: Any) -> bool:
            return super().supports_server_side_planning(*args, **kwargs)

    assert not _server_side_planning(SimpleNamespace(catalog=None))
    assert _server_side_planning(SimpleNamespace(catalog=Catalog()))
    server = {"scan-planning-mode": "server"}
    for catalog in (TableConfigCatalog(), ForwardingCatalog()):
        for config, expected in (({}, False), (server, True)):
            scan = SimpleNamespace(catalog=catalog, table_config=config)
            assert _server_side_planning(scan) is expected


@pytest.mark.write_disk
@pytest.mark.parametrize("filtered", [False, True])
def test_scan_iceberg_native_reads_use_planning_file_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filtered: bool
) -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO

    import polars.io.iceberg._credentials
    import polars.io.iceberg._dataset as dataset

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.DataFrame({"a": [1, 2]}).write_iceberg(tbl, mode="append")

    real_plan_files = dataset.plan_files
    real_native_storage_options = dataset._native_storage_options
    plan_properties = {**tbl.io.properties, "polars-test-plan-credential": "1"}

    # As server-side planning that returns credentials.
    def plan_files(scan: Any, load_manifests: Any = None) -> Any:
        tasks = real_plan_files(scan, load_manifests)
        scan.io = PyArrowFileIO(plan_properties)
        return tasks

    seen: list[Any] = []

    def native_storage_options(*args: Any) -> Any:
        seen.append(args[3])
        return real_native_storage_options(*args)

    def renewing_credential_provider(*args: Any, **kwargs: Any) -> Any:
        msg = "plan credentials renewed from the table"
        raise AssertionError(msg)

    monkeypatch.setattr(dataset, "plan_files", plan_files)
    monkeypatch.setattr(dataset, "_native_storage_options", native_storage_options)
    monkeypatch.setattr(
        polars.io.iceberg._credentials,
        "renewing_credential_provider",
        renewing_credential_provider,
    )

    lf = pl.scan_iceberg(tbl, reader_override="native")
    if filtered:
        lf = lf.filter(pl.col("a") > 1)
    assert lf.collect().sort("a")["a"].to_list() == ([2] if filtered else [1, 2])
    assert seen == [plan_properties]


def test_iceberg_metadata_file_cache_wraps_once() -> None:
    from types import SimpleNamespace

    from pyiceberg.io.pyarrow import PyArrowFileIO

    from polars.io.iceberg._cache import CachingFileIO, with_metadata_file_cache

    scan = SimpleNamespace(io=PyArrowFileIO())
    with_metadata_file_cache(scan)
    wrapped = scan.io
    assert isinstance(wrapped, CachingFileIO)

    with_metadata_file_cache(scan)
    assert scan.io is wrapped


@pytest.mark.write_disk
def test_scan_iceberg_metadata_file_cache_incremental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polars.io.iceberg._cache import reset_metadata_file_cache

    reset_metadata_file_cache()

    try:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
        )
        for i in range(3):
            pl.DataFrame({"a": [i]}).write_iceberg(tbl, mode="append")

        snapshots = tbl.snapshots()
        opened = _count_opens(monkeypatch, tbl)
        expected = pl.DataFrame({"a": [1, 2]})

        def scan() -> pl.DataFrame:
            return pl.scan_iceberg(
                tbl,
                from_snapshot_id_exclusive=snapshots[0].snapshot_id,
                to_snapshot_id_inclusive=snapshots[-1].snapshot_id,
            ).collect()

        assert_frame_equal(scan(), expected, check_row_order=False)
        assert opened

        opened.clear()
        assert_frame_equal(scan(), expected, check_row_order=False)
        assert opened == []
    finally:
        reset_metadata_file_cache()


@pytest.mark.write_disk
def test_scan_iceberg_reuses_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pyiceberg.catalog.sql import SqlCatalog

    import polars.io.iceberg._dataset as dataset_module

    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.DataFrame({"a": [1, 2]}).write_iceberg(tbl, mode="append")
    name = ".".join(tbl.name())
    expected = pl.DataFrame({"a": [1, 2]})

    constructed = 0
    original_init = SqlCatalog.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal constructed
        constructed += 1
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(SqlCatalog, "__init__", init)

    def scan_twice(catalog: Any) -> None:
        lfs = [pl.scan_iceberg(name, catalog=catalog) for _ in range(2)]
        assert_frame_equal(
            pl.concat(lfs).collect(),
            pl.concat([expected, expected]),
            check_row_order=False,
        )

    # The passed catalog is used for table loads, also by several scans in one query.
    scan_twice(catalog)
    assert constructed == 0

    # The catalog is not pickled; the config is the fallback.
    lf = pickle.loads(pickle.dumps(pl.scan_iceberg(name, catalog=catalog)))
    assert_frame_equal(lf.collect(), expected, check_row_order=False)
    assert constructed == 1

    # Subclasses are used directly as well.
    class SubCatalog(SqlCatalog):  # type: ignore[misc]
        pass

    sub = SubCatalog(catalog.name, **catalog.properties)
    constructed = 0
    scan_twice(sub)
    assert constructed == 0

    # Other catalog classes get a new catalog per scan.
    monkeypatch.setattr(dataset_module, "_REUSABLE_CATALOG_CLASSES", frozenset())
    scan_twice(catalog)
    assert constructed == 2


@pytest.mark.write_disk
def test_scan_iceberg_catalog_descriptor_without_instance(tmp_path: Path) -> None:
    from polars.io.iceberg._dataset import IcebergCatalogTableDescriptor

    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    pl.DataFrame({"a": [1]}).write_iceberg(tbl, mode="append")

    descriptor = IcebergCatalogTableDescriptor(
        table_identifier=".".join(tbl.name()),
        catalog_config=IcebergCatalogConfig.from_catalog(catalog),
    )
    # Descriptors pickled by earlier versions have no `catalog_`.
    del descriptor.catalog_

    wrap = IcebergTableWrap(
        table_=NoPickleOption(),
        table_descriptor_=descriptor,
        serializer=IcebergScanTableSerializer(),
        iceberg_storage_properties=None,
    )
    assert (
        wrap.get().metadata_location == catalog.load_table(tbl.name()).metadata_location
    )


@pytest.mark.write_disk
def test_scan_iceberg_row_index_filter_without_statistics(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(pl.DataFrame({"a": [1, 2, 3]}).to_arrow())

    assert_frame_equal(
        pl.scan_iceberg(tbl, use_metadata_statistics=False)
        .with_row_index()
        .filter(pl.col("index") > 0)
        .collect(),
        pl.DataFrame(
            {"index": pl.Series([1, 2], dtype=pl.get_index_type()), "a": [2, 3]}
        ),
    )


@pytest.mark.write_disk
def test_scan_iceberg_metadata_path_file_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    from polars.io.iceberg._cache import reset_metadata_file_cache

    reset_metadata_file_cache()
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    def metadata_file_reads() -> list[str]:
        # The metadata file cache read of each scan, up to the hit and miss counts.
        prefix = "IcebergTableWrap: metadata file cache: "
        return [
            ", ".join(line.removeprefix(prefix).split(", ")[:2])
            for line in capfd.readouterr().err.splitlines()
            if line.startswith(prefix)
        ]

    try:
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
        )
        pl.DataFrame({"a": [1]}).write_iceberg(tbl, mode="append")
        opened = _count_opens(monkeypatch, tbl, ".metadata.json")
        capfd.readouterr()

        for _ in range(2):
            assert pl.scan_iceberg(tbl.metadata_location).collect().item() == 1
        assert len(opened) == 1
        assert metadata_file_reads() == [
            "hits: 0, misses: 1",
            "hits: 1, misses: 0",
        ]

        metadata = Path(tbl.metadata_location.removeprefix("file://")).read_bytes()

        # Compressed metadata files are cached as well.
        gz = tmp_path / f"00002-{uuid.uuid4()}.gz.metadata.json"
        gz.write_bytes(gzip.compress(metadata))
        opened.clear()
        for _ in range(2):
            assert pl.scan_iceberg(format_file_uri_iceberg(gz)).collect().item() == 1
        assert len(opened) == 1
        assert metadata_file_reads() == [
            "hits: 0, misses: 1",
            "hits: 1, misses: 0",
        ]

        # Metadata file names without a write-time UUID are read on every scan.
        copied = tmp_path / "v1.metadata.json"
        copied.write_bytes(metadata)
        opened.clear()
        for _ in range(2):
            path = format_file_uri_iceberg(copied)
            assert pl.scan_iceberg(path).collect().item() == 1
        assert len(opened) == 2
        assert metadata_file_reads() == ["bypassed: no UUID in file name"] * 2

        # So is every metadata file when the cache is disabled.
        plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "0")
        reset_metadata_file_cache()
        opened.clear()
        for _ in range(2):
            assert pl.scan_iceberg(tbl.metadata_location).collect().item() == 1
        assert len(opened) == 2
        assert metadata_file_reads() == ["bypassed: disabled"] * 2
    finally:
        reset_metadata_file_cache()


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


def write_iceberg_tables(
    tmp_path: Path, frames: dict[str, pl.DataFrame]
) -> tuple[dict[str, pyiceberg.table.Table], dict[str, list[str]]]:
    """Write each frame to its own table; return the tables and their data files."""
    iceberg_types = {pl.Int64: LongType(), pl.Boolean: BooleanType()}
    tables = {}
    for name, df in frames.items():
        fields = (
            NestedField(i + 1, column, iceberg_types[dtype])  # type: ignore[index]
            for i, (column, dtype) in enumerate(df.schema.items())
        )
        tbl, _ = new_iceberg_table(tmp_path, schema=IcebergSchema(*fields), name=name)
        df.write_iceberg(tbl, mode="append")
        tables[name] = tbl

    files = {
        name: [
            _normalize_windows_iceberg_file_uri(f.file.file_path)
            for f in tbl.scan().plan_files()
        ]
        for name, tbl in tables.items()
    }
    return tables, files


@pytest.mark.write_disk
def test_scan_iceberg_join_order_matches_parquet(tmp_path: Path) -> None:
    n = 1000
    tables, files = write_iceberg_tables(
        tmp_path,
        {
            "a": pl.DataFrame({"k": [i % 5 for i in range(n)], "x": range(n)}),
            "b": pl.DataFrame({"k": [i % 5 for i in range(n)], "y": range(n)}),
            "d": pl.DataFrame({"k": range(5), "flag": [True] + 4 * [False]}),
        },
    )

    def query(scan: Callable[[str], pl.LazyFrame]) -> pl.LazyFrame:
        return (
            scan("a")
            .join(scan("b"), on="k")
            .join(scan("d").filter(pl.col("flag")), on="k")
        )

    iceberg = query(lambda name: pl.scan_iceberg(tables[name]))
    parquet = query(lambda name: pl.scan_parquet(files[name]))

    structure = join_structure(iceberg)
    assert structure == join_structure(parquet)

    # The filtered dimension is joined before the other fact.
    plan = "\n".join(structure)
    assert plan.index(files["d"][0]) < plan.index(files["b"][0])


@pytest.mark.write_disk
def test_scan_iceberg_join_order_with_a_filter_above_a_shared_scan(
    tmp_path: Path,
) -> None:
    n = 1000
    tables, files = write_iceberg_tables(
        tmp_path,
        {
            "a": pl.DataFrame(
                {
                    "k": [i % 5 for i in range(n)],
                    "dk": range(n),
                    "ek": range(n),
                    "y": range(n),
                }
            ),
            "b": pl.DataFrame({"k": [i % 5 for i in range(n)]}),
            "d": pl.DataFrame(
                {"dk": range(n), "year": [1900 + i // 5 for i in range(n)]}
            ),
            "e": pl.DataFrame({"ek": range(n), "flag": [i % 20 for i in range(n)]}),
        },
    )

    def query(scan: Callable[[str], pl.LazyFrame]) -> pl.LazyFrame:
        # `d` is read twice, so its filter stays above the shared scan instead of
        # being pushed into it.
        d = scan("d")
        return (
            scan("a")
            .join(scan("b"), on="k")
            .join(d.filter(pl.col("year") == 1999), on="dk")
            .join(scan("e").filter(pl.col("flag") == 0), on="ek")
            .join(d.select(y="dk"), on="y")
        )

    iceberg = query(lambda name: pl.scan_iceberg(tables[name]))
    parquet = query(lambda name: pl.scan_parquet(files[name]))
    assert 'FILTER col("year") == 1999' in iceberg.explain()

    structure = join_structure(iceberg)
    assert structure == join_structure(parquet)

    # The statistics of `year` show the filter keeps far fewer rows than the one on
    # `flag`.
    plan = "\n".join(structure)
    assert plan.index(files["d"][0]) < plan.index(files["e"][0])


@pytest.mark.write_disk
def test_scan_iceberg_cache_decision_matches_parquet_29822(tmp_path: Path) -> None:
    rows = 20_000
    tables, files = write_iceberg_tables(
        tmp_path,
        {
            "fact": pl.DataFrame(
                {
                    "key": [i % 100 for i in range(rows)],
                    "grp": [i % 7 for i in range(rows)],
                    "val": range(rows),
                }
            ),
            "dim": pl.DataFrame({"key": range(100), "name": range(100)}),
        },
    )

    def query(scan: Callable[[str], pl.LazyFrame]) -> pl.LazyFrame:
        # Each branch filters the shared subplan on its own, so the caches are only
        # kept if the statistics show that sharing the subplan is cheaper.
        base = (
            scan("fact")
            .join(scan("dim"), on="key")
            .group_by("grp", "name")
            .agg(pl.col("val").sum())
        )
        return pl.concat(
            [base.filter(pl.col("grp") != i).select("name", "val") for i in range(8)]
        )

    iceberg = query(lambda name: pl.scan_iceberg(tables[name]))
    parquet = query(lambda name: pl.scan_parquet(files[name]))

    assert parquet.explain().count("CACHE[id:") == 8
    assert iceberg.explain().count("CACHE[id:") == 8
    assert_frame_equal(iceberg.collect(), parquet.collect(), check_row_order=False)


@pytest.mark.write_disk
def test_scan_iceberg_statistics_do_not_read_filtered_out_metadata(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", LongType())
        ),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "k")),
    )
    for k in [1, 2]:
        pl.DataFrame({"k": [k] * 10, "v": range(10)}).write_iceberg(tbl, mode="append")
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    # Only a read of partition `k = 2` needs this manifest.
    for manifest in snapshot.manifests(tbl.io):
        entries = manifest.fetch_manifest_entry(tbl.io)
        if all(e.data_file.partition[0] == 2 for e in entries):
            Path(manifest.manifest_path.removeprefix("file://")).unlink()

    scan = pl.scan_iceberg(tbl)
    k1 = scan.filter(pl.col("k") == 1)
    # Different filters over a shared scan, so the cache decision asks for estimates.
    q = pl.concat([k1.filter(pl.col("v") < 5), k1.filter(pl.col("v") >= 5)])
    assert q.collect(engine="in-memory").height == 10
    assert q.collect(engine="streaming").height == 10

    sql = "SELECT k FROM o WHERE s < (SELECT SUM(v) FROM i WHERE i.k = o.k AND i.k = 1)"
    ctx = pl.SQLContext(o=pl.DataFrame({"k": [1], "s": [0]}), i=scan)
    assert ctx.execute(sql).collect().height == 1


@pytest.mark.write_disk
def test_scan_iceberg_shared_scan_reads_one_snapshot(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "x", LongType())), name="a"
    )
    pl.DataFrame({"x": [1]}).write_iceberg(tbl, mode="append")
    scan = pl.scan_iceberg(tbl)

    original = IcebergScanResolver.to_dataset_scan
    calls = 0

    def to_dataset_scan(self: IcebergScanResolver, **kwargs: Any) -> Any:
        nonlocal calls
        resolved = original(self, **kwargs)
        calls += 1
        if calls == 1:
            # A writer commits between two reads of the same scan.
            pl.DataFrame({"x": [2]}).write_iceberg(tbl, mode="append")
        return resolved

    with patch.object(IcebergScanResolver, "to_dataset_scan", to_dataset_scan):
        out = pl.concat([scan, scan]).collect(engine="streaming")

    # Both reads of one scan see the same snapshot.
    assert out["x"].to_list() == [1, 1]


@pytest.mark.write_disk
def test_scan_iceberg_sql_correlated_aggregate_restricted_like_parquet(
    tmp_path: Path,
) -> None:
    tables, files = write_iceberg_tables(
        tmp_path,
        {
            "o": pl.DataFrame({"k": range(10), "s": range(10)}),
            "i": pl.DataFrame({"k": [i % 20 for i in range(100)], "v": range(100)}),
        },
    )
    query = "SELECT k FROM o WHERE s < (SELECT SUM(v) FROM i WHERE i.k = o.k)"

    def plan_and_result(
        scan: Callable[[str], pl.LazyFrame],
    ) -> tuple[str, pl.DataFrame]:
        lf = pl.SQLContext({name: scan(name) for name in tables}).execute(query)
        return lf.explain(), lf.collect()

    iceberg_plan, iceberg = plan_and_result(lambda n: pl.scan_iceberg(tables[n]))
    parquet_plan, parquet = plan_and_result(lambda n: pl.scan_parquet(files[n]))

    # The inner table is over twice the outer one, so the aggregate is restricted to
    # the outer keys.
    assert "SEMI JOIN" in parquet_plan
    assert "SEMI JOIN" in iceberg_plan
    assert_frame_equal(iceberg, parquet, check_row_order=False)


@pytest.mark.write_disk
def test_scan_iceberg_join_on_full_range_decimal_keys(tmp_path: Path) -> None:
    big = 10**38 - 1
    df = pl.from_arrow(
        pa.table({"k": pa.array([D(-big), D(big)], pa.decimal128(38, 0))})
    )
    assert isinstance(df, pl.DataFrame)

    scans = []
    for name in "abc":
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(NestedField(1, "k", DecimalType(38, 0))),
            name=name,
        )
        df.write_iceberg(tbl, mode="append")
        scans.append(pl.scan_iceberg(tbl))

    a, b, c = scans
    q = a.join(b, on="k").join(c, on="k")
    assert_frame_equal(q.collect(), df, check_row_order=False)


@pytest.mark.write_disk
def test_scan_iceberg_join_planning_reads_no_data_files(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", LongType())
        ),
    )
    pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).write_iceberg(tbl, mode="append")

    for f in tbl.scan().plan_files():
        Path(f.file.file_path.removeprefix("file://")).unlink()

    lf = pl.scan_iceberg(tbl)
    plan = lf.join(lf.select("a", c="b"), on="a").explain()
    assert "ESTIMATED ROWS: 3" in plan


@pytest.mark.write_disk
def test_scan_iceberg_fallback_join_keeps_projection(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", LongType()),
            NestedField(3, "c", LongType()),
        ),
    )
    pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]}).write_iceberg(
        tbl, mode="append"
    )

    q = (
        pl.scan_iceberg(tbl, reader_override="pyiceberg")
        .select("a", "b")
        .join(pl.LazyFrame({"a": [2, 3]}), on="a")
    )

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    calls = [
        line
        for line in capfd.readouterr().err.splitlines()
        if line.startswith("IcebergScanResolver: to_dataset_scan(): snapshot ID")
    ]

    # The Python scan is built with the final projection.
    assert "projection: ['a', 'b']" in calls[-1]
    assert_frame_equal(
        out, pl.DataFrame({"a": [2, 3], "b": [5, 6]}), check_row_order=False
    )


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.write_disk
def test_scan_iceberg_runtime_join_filter(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    renamed: bool,
) -> None:
    # The scans here are far smaller than the probe sides worth filtering by default.
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "x", LongType()), NestedField(2, "f", LongType())
        ),
    )
    # One file per append.
    for i in range(3):
        pl.DataFrame(
            {"x": range(100 * i, 100 * i + 100), "f": range(100)}
        ).write_iceberg(tbl, mode="append")

    # The table statistics hold `f`. They only hold `x` if the join key has its name.
    probe = pl.scan_iceberg(tbl).filter(pl.col("f") >= 0)
    key = "k" if renamed else "x"
    q = probe.rename({"x": key}).join(small_build_side(150, 160, key=key), on=key)
    assert 'col("x").dynamic_predicate()' in q.explain(engine="streaming")

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    # The reader prunes row groups only with its capabilities.
    plmonkeypatch.setenv("POLARS_FORCE_EMPTY_READER_CAPABILITIES", "0")
    capfd.readouterr()
    out = q.collect(engine="streaming")
    err = capfd.readouterr().err

    assert err.count("reading 0 / 1 row groups") == 2
    assert err.count("reading 1 / 1 row groups") == 1
    assert_frame_equal(
        out,
        pl.DataFrame({key: [150, 160], "f": [50, 60], "e": [0, 1]}),
        check_row_order=False,
    )


@pytest.mark.write_disk
def test_scan_iceberg_filter_identity_partition_decimal_widened(
    tmp_path: Path,
) -> None:

    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.types import DecimalType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "d", DecimalType(9, 2))),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "d")),
    )
    tbl.append(
        pl.DataFrame(
            {"d": [D("1.00"), D("2.50")]}, schema={"d": pl.Decimal(9, 2)}
        ).to_arrow()
    )
    with tbl.update_schema() as update:
        update.update_column("d", DecimalType(18, 2))
    tbl = tbl.catalog.load_table(tbl.name())

    predicate = pl.col("d") == pl.lit(D("1.00"), pl.Decimal(18, 2))
    assert_frame_equal(
        pl.scan_iceberg(tbl).filter(predicate).collect(),
        pl.DataFrame({"d": [D("1.00")]}, schema={"d": pl.Decimal(18, 2)}),
    )


@pytest.mark.write_disk
def test_scan_iceberg_time_travel_filter_after_schema_change(
    tmp_path: Path,
) -> None:

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", StringType())
        ),
    )
    df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    tbl.append(df.to_arrow())
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    snapshot_id = snapshot.snapshot_id
    # `b` is dropped; `a` is renamed, and another column takes its name.
    with tbl.update_schema() as update:
        update.delete_column("b")
    with tbl.update_schema() as update:
        update.rename_column("a", "a_old")
    with tbl.update_schema() as update:
        update.add_column("a", StringType())
    tbl = tbl.catalog.load_table(tbl.name())

    for predicate in [
        pl.col("b") == "x",
        pl.col("a") == 2,
        (pl.col("a") > 1) & (pl.col("b") != "z"),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, snapshot_id=snapshot_id).filter(predicate).collect(),
            df.filter(predicate),
        )


@pytest.mark.write_disk
def test_scan_iceberg_filter_float_nan_ordering(
    tmp_path: Path,
) -> None:

    from pyiceberg.types import DoubleType

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "f", DoubleType()))
    )
    # One file with NaN and regular values, one with only NaN.
    tbl.append(pl.DataFrame({"f": [1.0, float("nan")]}).to_arrow())
    tbl.append(pl.DataFrame({"f": [float("nan")]}).to_arrow())
    df = pl.DataFrame({"f": [1.0, float("nan"), float("nan")]})

    # In Polars, NaN is greater than all other values.
    for predicate in [
        pl.col("f") > 1.5,
        pl.col("f") >= 1.5,
        ~(pl.col("f") < 1.5),
        ~(pl.col("f") <= 1.5),
        (pl.col("f") > 1.5) | (pl.col("f") == 0.0),
        pl.col("f") < 1.5,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", [None, "pyiceberg"])
def test_scan_iceberg_reader_filter_float_nan(
    tmp_path: Path, reader_override: Literal["pyiceberg"] | None
) -> None:
    from pyiceberg.types import DoubleType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "x", DoubleType()), NestedField(2, "i", LongType())
        ),
    )
    df = pl.DataFrame(
        {"x": [1.0, float("nan"), 3.0, None, 0.0, -0.0], "i": [1, 2, 3, 4, 5, 6]}
    )
    tbl.append(df.to_arrow())

    for predicate in [
        pl.col("x") > 2.0,
        pl.col("x") != 1.0,
        ~(pl.col("x") <= 1.0),
        pl.col("x").is_nan(),
        ~pl.col("x").is_in([1.0]),
        (pl.col("x") > 2.0) & (pl.col("i") > 1),
        pl.col("x") < 2.0,
        pl.col("x") < float("nan"),
        pl.col("x").is_in([3.0]),
        # PyArrow `is_in` distinguishes -0.0 from 0.0.
        pl.col("x").is_in([0.0, 5.0]),
        pl.col("x").is_in([-0.0, 5.0]),
        pl.col("x") == 0.0,
        (pl.col("x") <= 1.0) | (pl.col("i") == 2),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override=reader_override)
            .filter(predicate)
            .collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.write_disk
def test_scan_iceberg_initial_default_identity_partition_added_later(
    tmp_path: Path,
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(pl.DataFrame({"a": [1, 2]}).to_arrow())

    md_path = Path(
        tbl.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())
    _upgrade_to_v3(md_object)
    md_object["schemas"][-1]["fields"].append(
        {
            "id": 2,
            "name": "region",
            "required": False,
            "type": "string",
            "initial-default": "EU",
        }
    )
    md_object["last-column-id"] = 2
    # Partition by `region` after the files were written: those files are in a
    # spec without the identity field.
    md_object["partition-specs"].append(
        {
            "spec-id": 1,
            "fields": [
                {
                    "source-id": 2,
                    "field-id": 1000,
                    "name": "region",
                    "transform": "identity",
                }
            ],
        }
    )
    md_object["default-spec-id"] = 1
    md_object["last-partition-id"] = 1000
    md_path.write_text(json.dumps(md_object))
    tbl = catalog.load_table(tbl.name())

    expect = pl.DataFrame({"a": [1, 2], "region": ["EU", "EU"]})
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), expect)
    assert_frame_equal(
        pl.scan_iceberg(tbl).filter(pl.col("region") == "EU").collect(), expect
    )


@pytest.mark.write_disk
def test_scan_iceberg_initial_default_null_identity_partition_value(
    tmp_path: Path,
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "old", StringType())
        ),
    )
    tbl.append(pa.table({"a": [1], "old": ["x"]}, schema=tbl.schema().as_arrow()))
    with tbl.update_spec() as update:
        update.add_identity("old")
    tbl = catalog.load_table(tbl.name())
    tbl.append(pa.table({"a": [2], "old": [None]}, schema=tbl.schema().as_arrow()))

    md_path = Path(
        tbl.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())
    _upgrade_to_v3(md_object)
    # Replace `old` by a new field `region`, which no file has. Its identity
    # partition (moved over) is null for the second file.
    md_object["schemas"][-1]["fields"][1] = {
        "id": 3,
        "name": "region",
        "required": False,
        "type": "string",
        "initial-default": "EU",
    }
    md_object["last-column-id"] = 3
    for spec in md_object["partition-specs"]:
        for field in spec["fields"]:
            field["source-id"] = 3
            field["name"] = "region"
    md_path.write_text(json.dumps(md_object))
    tbl = catalog.load_table(tbl.name())

    # The file of the unpartitioned spec takes the `initial-default`, and the
    # file with a null identity partition value is null.
    expect = pl.DataFrame({"a": [1, 2], "region": ["EU", None]})
    assert_frame_equal(pl.scan_iceberg(tbl).collect().sort("a"), expect)
    for predicate in [pl.col("region").is_null(), pl.col("region") == "EU"]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            expect.filter(predicate),
        )


@pytest.mark.write_disk
def test_scan_iceberg_filter_struct_fields_swapped(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(
                1,
                "st",
                StructType(
                    NestedField(2, "x", IntegerType()),
                    NestedField(3, "y", IntegerType()),
                ),
            )
        ),
    )
    tbl.append(
        pa.Table.from_pylist(
            [{"st": {"x": 1, "y": None}}, {"st": {"x": 2, "y": None}}],
            schema=tbl.schema().as_arrow(),
        )
    )
    # Swap the names: the file's null counts of `x` are those of the table's `y`.
    with tbl.update_schema() as update:
        update.rename_column("st.x", "tmp")
    with tbl.update_schema() as update:
        update.rename_column("st.y", "x")
    with tbl.update_schema() as update:
        update.rename_column("st.tmp", "y")

    df = pl.DataFrame(
        {"st": [{"y": 1, "x": None}, {"y": 2, "x": None}]},
        schema={"st": pl.Struct({"y": pl.Int32, "x": pl.Int32})},
    )
    f = pl.col("st").struct.field
    for predicate in [
        f("x").is_null(),
        f("y").is_not_null(),
        f("y") == 1,
        f("x").is_not_null(),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(), df.filter(predicate)
        )


@pytest.mark.write_disk
def test_scan_iceberg_filter_float_identity_partition_changed(tmp_path: Path) -> None:
    from pyiceberg.types import DoubleType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "f", DoubleType()), NestedField(2, "i", LongType())
        ),
    )
    tbl.append(pl.DataFrame({"f": [1.0], "i": [1]}).to_arrow())
    with tbl.update_spec() as update:
        update.add_identity("f")
    tbl.append(pl.DataFrame({"f": [100.0], "i": [2]}).to_arrow())
    with tbl.update_spec() as update:
        update.remove_field("f")
    tbl.append(pl.DataFrame({"f": [200.0], "i": [3]}).to_arrow())

    df = pl.DataFrame({"f": [1.0, 100.0, 200.0], "i": [1, 2, 3]})
    for predicate in [pl.col("f") > 50, (pl.col("f") == 1.0) | (pl.col("i") == 3)]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_scan_iceberg_reader_pyiceberg_negative_slice(
    tmp_path: Path, engine: EngineType
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    for i in range(3):
        tbl.append(pl.DataFrame({"a": [i]}).to_arrow())

    lf = pl.scan_iceberg(tbl, reader_override="pyiceberg")
    df = lf.collect()
    assert df.height == 3

    assert_frame_equal(lf.tail(2).collect(engine=engine), df.tail(2))
    assert_frame_equal(lf.slice(-2, 1).collect(engine=engine), df.slice(-2, 1))
    assert lf.tail(2).select(pl.len()).collect(engine=engine).item() == 2


@pytest.mark.write_disk
def test_scan_iceberg_reader_pyiceberg_filter_nested_columns(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(
                2, "m", MapType(3, StringType(), 4, LongType(), value_required=False)
            ),
            NestedField(5, "li", ListType(6, LongType(), element_required=False)),
        ),
    )
    tbl.append(
        pa.Table.from_pylist(
            [{"a": 1, "m": None, "li": None}, {"a": 2, "m": [("k", 1)], "li": [1]}],
            schema=tbl.schema().as_arrow(),
        )
    )
    df = pl.DataFrame(tbl.scan().to_arrow())

    for predicate in [
        pl.col("m").is_null(),
        pl.col("li").is_null(),
        pl.col("li").is_not_null() & (pl.col("a") > 0),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override="pyiceberg")
            .filter(predicate)
            .collect(),
            df.filter(predicate),
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", [None, "pyiceberg"])
def test_scan_iceberg_filter_not_in_one_value_nulls_equal(
    tmp_path: Path, reader_override: Literal["pyiceberg"] | None
) -> None:
    # PyIceberg turns `In` of one value into `EqualTo`, whose negation drops nulls.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "p", StringType())
        ),
    )
    df = pl.DataFrame({"id": [1, 2, 3], "p": ["a", None, "b"]})
    tbl.append(df.to_arrow())

    for predicate in [
        ~pl.col("p").is_in(["a"], nulls_equal=True),
        ~(pl.col("p").is_in(["a"], nulls_equal=True) & (pl.col("id") > 0)),
        pl.col("p") != "a",
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override=reader_override)
            .filter(predicate)
            .collect(),
            df.filter(predicate),
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", [None, "pyiceberg"])
@pytest.mark.parametrize("width", [3, 10])
def test_scan_iceberg_filter_truncate_partition_type_minimum(
    tmp_path: Path, reader_override: Literal["pyiceberg"] | None, width: int
) -> None:
    # The truncated value of the type's minimum wraps to a large positive value.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", IntegerType())),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(width), "x_trunc")
        ),
    )
    for v in [-(2**31), -1, 0, 15]:
        tbl.append(pl.DataFrame({"x": [v]}, schema={"x": pl.Int32}).to_arrow())
    with tbl.update_schema() as update:
        update.update_column("x", LongType())
    tbl.append(pl.DataFrame({"x": [-(2**63), 5]}).to_arrow())

    df = pl.DataFrame({"x": [-(2**31), -1, 0, 15, -(2**63), 5]})

    for predicate in [
        pl.col("x") < 0,
        pl.col("x") <= -5,
        pl.col("x") == -(2**31),
        pl.col("x") == -(2**63),
        pl.col("x").is_in([-(2**31), 15]),
        pl.col("x") >= 10,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override=reader_override)
            .filter(predicate)
            .collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", [None, "pyiceberg"])
def test_scan_iceberg_filter_categorical_literal(
    tmp_path: Path, reader_override: Literal["pyiceberg"] | None
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "s", StringType()))
    )
    df = pl.DataFrame({"s": ["a", "b"]})
    tbl.append(df.to_arrow())

    for dtype in [pl.Categorical(), pl.Enum(["a", "b"])]:
        assert_frame_equal(
            pl.scan_iceberg(tbl, reader_override=reader_override)
            .filter(pl.col("s") == pl.lit("a", dtype))
            .collect(),
            df.head(1),
        )


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", [None, "pyiceberg"])
def test_scan_iceberg_collect_after_schema_change(
    tmp_path: Path, reader_override: Literal["pyiceberg"] | None
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", LongType())
        ),
    )
    tbl.append(pl.DataFrame({"a": [1, 2], "b": [10, 20]}).to_arrow())
    first_snapshot_id = tbl.current_snapshot().snapshot_id  # type: ignore[union-attr]

    lf = pl.scan_iceberg(tbl, reader_override=reader_override)
    lf_snapshot = pl.scan_iceberg(
        tbl, snapshot_id=first_snapshot_id, reader_override=reader_override
    )
    expected = lf.collect()
    assert_frame_equal(lf_snapshot.collect(), expected)

    # Swap the column names, without a new snapshot. Scans are resolved by name, so
    # the scan must not mix the fields.
    with tbl.update_schema() as update:
        update.rename_column("a", "tmp")
    with tbl.update_schema() as update:
        update.rename_column("b", "a")
    with tbl.update_schema() as update:
        update.rename_column("tmp", "b")

    for q in [
        lf,
        lf.filter(pl.col("a") > 0),
        pl.concat([lf.filter(pl.col("a") > 0), lf.filter(pl.col("b") > 0)]),
    ]:
        with pytest.raises(pl.exceptions.ComputeError, match="table schema changed"):
            q.collect()

    assert_frame_equal(lf_snapshot.collect(), expected)
    assert_frame_equal(
        pl.scan_iceberg(tbl, reader_override=reader_override).collect(),
        pl.DataFrame({"b": [1, 2], "a": [10, 20]}),
    )


@pytest.mark.write_disk
def test_scan_iceberg_filter_struct_column_added_later(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "id", LongType()))
    )
    tbl.append(pl.DataFrame({"id": [1]}).to_arrow())
    with tbl.update_schema() as update:
        update.add_column("st", StructType(NestedField(3, "x", LongType())))
    df = pl.DataFrame(
        {"id": [1, 2], "st": [None, {"x": 9}]},
        schema={"id": pl.Int64, "st": pl.Struct({"x": pl.Int64})},
    )
    tbl.append(df.tail(1).to_arrow())

    for predicate in [
        pl.col("st").struct.field("x") == 9,
        pl.col("st").is_null(),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
        )


def test_scan_iceberg_statistics_without_metrics() -> None:
    from types import SimpleNamespace

    from pyiceberg.types import LongType

    from polars.io.iceberg._utils import (
        IcebergColumnStatisticsLoader,
        LoadFromBytesImpl,
    )

    # The metric maps of data files are optional.
    loader = IcebergColumnStatisticsLoader(
        column_name="a",
        column_dtype=pl.Int64(),
        field_id=1,
        load_from_bytes_impl=LoadFromBytesImpl.init_for_field_type(
            LongType(), {LongType()}, pl.Int64()
        ),
        null_count=[],
        min_values=[],
        max_values=[],
    )
    loader.push_file_statistics(
        SimpleNamespace(  # type: ignore[arg-type]
            null_value_counts=None, lower_bounds=None, upper_bounds=None
        )
    )

    assert loader.finish(1, None).row(0) == (None, None, None)


@pytest.mark.write_disk
def test_scan_iceberg_v3_nested_field_initial_default(tmp_path: Path) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "s", StructType(NestedField(2, "a", LongType()))),
            NestedField(
                3,
                "ls",
                ListType(
                    4,
                    StructType(NestedField(5, "a", LongType())),
                    element_required=False,
                ),
            ),
            NestedField(
                6,
                "m",
                MapType(
                    7,
                    StringType(),
                    8,
                    StructType(NestedField(9, "a", LongType())),
                    value_required=False,
                ),
            ),
        ),
    )
    tbl.append(
        pa.Table.from_pylist(
            [{"s": {"a": 1}, "ls": [{"a": 1}, None], "m": [("k", {"a": 1})]}],
            schema=tbl.schema().as_arrow(),
        )
    )

    md_path = Path(
        tbl.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())
    _upgrade_to_v3(md_object)
    fields = md_object["schemas"][-1]["fields"]

    def new_field(field_id: int, default: int) -> dict[str, Any]:
        return {
            "id": field_id,
            "name": "b",
            "required": False,
            "type": "long",
            "initial-default": default,
        }

    fields[0]["type"]["fields"].append(new_field(10, 5))
    fields[1]["type"]["element"]["fields"].append(new_field(11, 6))
    fields[2]["type"]["value"]["fields"].append(new_field(12, 7))
    md_object["last-column-id"] = 12
    md_path.write_text(json.dumps(md_object))
    tbl = catalog.load_table(tbl.name())

    struct = pl.Struct({"a": pl.Int64, "b": pl.Int64})
    expect = pl.DataFrame(
        {
            "s": [{"a": 1, "b": 5}],
            "ls": [[{"a": 1, "b": 6}, None]],
            "m": [{"k": {"a": 1, "b": 7}}],
        },
        schema={"s": struct, "ls": pl.List(struct), "m": pl.Map(pl.String, struct)},
    )

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), expect)
    assert_frame_equal(
        pl.scan_iceberg(tbl).filter(pl.col("s").struct.field("b") == 5).collect(),
        expect,
    )


@pytest.mark.write_disk
def test_scan_iceberg_reader_pyiceberg_time_travel_filter(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", StringType())
        ),
    )
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    tbl.append(df.to_arrow())
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    with tbl.update_schema() as update:
        update.delete_column("b")
    with tbl.update_schema() as update:
        update.rename_column("a", "c")
    with tbl.update_schema() as update:
        update.add_column("a", StringType())
    tbl = tbl.catalog.load_table(tbl.name())

    for predicate in [pl.col("a") >= 2, pl.col("b") == "x"]:
        assert_frame_equal(
            pl.scan_iceberg(
                tbl, snapshot_id=snapshot.snapshot_id, reader_override="pyiceberg"
            )
            .filter(predicate)
            .collect(),
            df.filter(predicate),
        )


@pytest.mark.write_disk
def test_scan_iceberg_time_travel_filter_identity_partition_before_promotion(
    tmp_path: Path,
) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.types import IntegerType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "p", IntegerType())),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "p")),
    )
    tbl.append(pl.DataFrame({"p": [1, 2]}, schema={"p": pl.Int32}).to_arrow())
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    with tbl.update_schema() as update:
        update.update_column("p", LongType())
    tbl = tbl.catalog.load_table(tbl.name())
    tbl.append(pl.DataFrame({"p": [3]}).to_arrow())

    assert_frame_equal(
        pl.scan_iceberg(tbl, snapshot_id=snapshot.snapshot_id)
        .filter(pl.col("p") == 1)
        .collect(),
        pl.DataFrame({"p": [1]}, schema={"p": pl.Int32}),
    )


@pytest.mark.write_disk
def test_scan_iceberg_reader_pyiceberg_incremental_len(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    snapshot_ids = []
    for i in range(3):
        tbl.append(pl.DataFrame({"a": [i, i]}).to_arrow())
        snapshot = tbl.current_snapshot()
        assert snapshot is not None
        snapshot_ids.append(snapshot.snapshot_id)

    lf = pl.scan_iceberg(
        tbl,
        reader_override="pyiceberg",
        from_snapshot_id_exclusive=snapshot_ids[0],
        to_snapshot_id_inclusive=snapshot_ids[2],
    )
    assert lf.select(pl.len()).collect().item() == 4
    assert lf.head(3).select(pl.len()).collect().item() == 3


@pytest.mark.ci_only
def test_convert_predicate_nanosecond_literal() -> None:
    # Truncating to microseconds would narrow the predicate.
    assert (
        try_convert_pyarrow_predicate(
            "(pa.compute.field('t') < to_py_datetime(1500,'ns'))"
        )
        is None
    )
    assert try_convert_pyarrow_predicate(
        "(pa.compute.field('t') < to_py_datetime(2000,'ns'))"
    ) == LessThan("t", "1970-01-01T00:00:00.000002")


@pytest.mark.write_disk
@pytest.mark.parametrize("iceberg_type", [FloatType(), DoubleType()])
def test_sink_iceberg_identity_partition_nan_and_signed_zero(
    tmp_path: Path, iceberg_type: Any
) -> None:
    # Parquet statistics have no bounds for NaN columns, and do not tell signed zeros
    # apart; Iceberg keeps -0.0 and 0.0 in separate partitions.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "f", iceberg_type), NestedField(2, "i", LongType())
        ),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "f")),
    )
    dtype = pl.Float32 if isinstance(iceberg_type, FloatType) else pl.Float64
    df = pl.DataFrame(
        {
            "f": pl.Series(
                [float("nan"), float("nan"), 1.5, None, -0.0, 0.0], dtype=dtype
            ),
            "i": range(6),
        }
    )
    df.lazy().sink_iceberg(tbl, mode="append")

    def partition_key(v: float | None) -> bytes | str | None:
        # Tells signed zeros apart.
        return None if v is None else "nan" if math.isnan(v) else struct.pack(">d", v)

    partitions = {
        (partition_key(task.file.partition[0]), task.file.record_count)
        for task in tbl.scan().plan_files()
    }
    assert partitions == {
        ("nan", 2),
        (partition_key(1.5), 1),
        (None, 1),
        (partition_key(-0.0), 1),
        (partition_key(0.0), 1),
    }

    for predicate in [
        pl.col("f").is_not_null(),
        pl.col("f").is_nan(),
        pl.col("f").is_null(),
        pl.col("f") == 0.0,
        pl.col("f") > 1.0,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect().sort("i"),
            df.filter(predicate),
        )


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("iceberg_type", "dtype", "bits"),
    [(IntegerType(), pl.Int32, 32), (LongType(), pl.Int64, 64)],
)
def test_sink_iceberg_truncate_partition_near_minimum(
    tmp_path: Path, iceberg_type: Any, dtype: pl.DataType, bits: int
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "x", iceberg_type), NestedField(2, "i", LongType())
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(10), "x_trunc")
        ),
    )
    minimum = -(1 << (bits - 1))
    values = [minimum, minimum + 5, -1, 0]
    df = pl.DataFrame({"x": pl.Series(values, dtype=dtype), "i": range(len(values))})
    df.lazy().sink_iceberg(tbl, mode="append")

    def wrapped_truncate(v: int) -> int:
        # As Iceberg Java (and PyIceberg's append) write it: a wrapping subtraction.
        t = v - v % 10
        return (t - minimum) % (1 << bits) + minimum

    assert {task.file.partition[0] for task in tbl.scan().plan_files()} == {
        wrapped_truncate(v) for v in values
    }
    for predicate in [pl.col("x") < 0, pl.col("x") == minimum, pl.col("x") >= -1]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect().sort("i"),
            df.filter(predicate),
        )


@pytest.mark.write_disk
def test_scan_iceberg_truncate_partition_near_int_minimum_after_promotion(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", IntegerType())),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(100), "x_trunc")
        ),
    )
    # One manifest whose partition summary bounds (written while `x` is an int) hide
    # `truncate[100]` of `-2**31`, wrapped to 2147483596, below the upper bound
    # 2147483600.
    df = pl.DataFrame({"x": pl.Series([-(2**31), 5, 2**31 - 1], dtype=pl.Int32)})
    tbl.append(df.to_arrow())
    with tbl.update_schema() as update:
        update.update_column("x", LongType())

    df = df.cast(pl.Int64)
    for predicate in [
        pl.col("x") <= -5,
        pl.col("x") == -(2**31),
        pl.col("x") < 0,
        pl.col("x") >= 2**31 - 1,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect().sort("x"),
            df.filter(predicate).sort("x"),
        )


@pytest.mark.write_disk
def test_scan_iceberg_truncate_partition_near_int_minimum_merged_manifest(
    tmp_path: Path,
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", IntegerType())),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(100), "x_trunc")
        ),
        properties={
            "commit.manifest-merge.enabled": "true",
            "commit.manifest.min-count-to-merge": "2",
        },
    )
    df = pl.DataFrame({"x": pl.Series([-(2**31), 2147483400], dtype=pl.Int32)})
    tbl.append(df.to_arrow())
    with tbl.update_schema() as update:
        update.update_column("x", LongType())
    tbl = catalog.load_table(tbl.name())

    # Merged into one manifest with the int-era files: its upper bound lies beyond
    # the int range, and `truncate[100]` of `-2**31`, wrapped to 2147483596, between
    # its bounds.
    appended = pl.DataFrame({"x": [3_000_000_000]})
    tbl.append(appended.to_arrow())
    assert len(tbl.current_snapshot().manifests(tbl.io)) == 1  # type: ignore[union-attr]

    df = pl.concat([df.cast(pl.Int64), appended])
    for predicate in [
        pl.col("x") < 0,
        pl.col("x") == -(2**31),
        pl.col("x") >= 3_000_000_000,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect().sort("x"),
            df.filter(predicate).sort("x"),
        )


@pytest.mark.write_disk
def test_scan_iceberg_truncate_partition_near_int_minimum_int_schema_removed(
    tmp_path: Path,
) -> None:
    from pyiceberg.table.update import RemoveSchemasUpdate

    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", IntegerType())),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(100), "x_trunc")
        ),
    )
    # The manifest's partition summary bounds hide `truncate[100]` of `-2**31`,
    # wrapped to 2147483596, below the upper bound 2147483600.
    df = pl.DataFrame({"x": pl.Series([-(2**31), 5, 2**31 - 1], dtype=pl.Int32)})
    tbl.append(df.to_arrow())
    first_snapshot_id = tbl.current_snapshot().snapshot_id  # type: ignore[union-attr]
    with tbl.update_schema() as update:
        update.update_column("x", LongType())
    tbl = catalog.load_table(tbl.name())
    appended = pl.DataFrame({"x": [7]})
    tbl.append(appended.to_arrow())

    # Metadata cleanup: once no snapshot uses the int schema, it can be removed. The
    # manifest written while `x` was an int is unchanged.
    tbl.maintenance.expire_snapshots().by_id(first_snapshot_id).commit()
    with tbl.transaction() as tx:
        tx._apply((RemoveSchemasUpdate.model_validate({"schema-ids": [0]}),))
    tbl = catalog.load_table(tbl.name())
    assert [s.schema_id for s in tbl.metadata.schemas] == [1]

    df = pl.concat([df.cast(pl.Int64), appended])
    for predicate in [
        pl.col("x") < 0,
        pl.col("x") == -(2**31),
        pl.col("x") <= -5,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect().sort("x"),
            df.filter(predicate).sort("x"),
        )


@pytest.mark.write_disk
def test_sink_iceberg_partition_long_values(tmp_path: Path) -> None:
    # Parquet statistics of long values are truncated.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "s", StringType()),
            NestedField(2, "b", BinaryType()),
            NestedField(3, "t", StringType()),
            NestedField(4, "i", LongType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "s"),
            PartitionField(2, 1001, IdentityTransform(), "b"),
            PartitionField(3, 1002, TruncateTransform(70), "t_trunc"),
        ),
    )
    long = "é" * 50 + "x" * 50
    df = pl.DataFrame(
        {
            "s": [long, long, "a"],
            "b": [long.encode(), long.encode(), b"a"],
            "t": [long, long + "y", "a"],
            "i": [0, 1, 2],
        }
    )
    df.lazy().sink_iceberg(tbl, mode="append")

    partitions = [task.file.partition for task in tbl.scan().plan_files()]
    assert {(p[0], p[1], p[2]) for p in partitions} == {
        (long, long.encode(), long[:70]),
        ("a", b"a", "a"),
    }
    assert_frame_equal(
        pl.scan_iceberg(tbl).filter(pl.col("s") == long).collect().sort("i"),
        df.head(2),
    )


@pytest.mark.write_disk
def test_scan_iceberg_missing_struct_with_child_initial_default_is_null(
    tmp_path: Path,
) -> None:
    # A struct added after data was written is null in the older files, even if its
    # fields have defaults.
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(pa.Table.from_pylist([{"a": 1}], schema=tbl.schema().as_arrow()))

    md_path = Path(
        tbl.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())
    _upgrade_to_v3(md_object)
    md_object["schemas"][-1]["fields"].append(
        {
            "id": 2,
            "name": "s",
            "required": False,
            "type": {
                "type": "struct",
                "fields": [
                    {
                        "id": 3,
                        "name": "b",
                        "required": False,
                        "type": "long",
                        "initial-default": 5,
                    }
                ],
            },
        }
    )
    md_object["last-column-id"] = 3
    md_path.write_text(json.dumps(md_object))
    tbl = catalog.load_table(tbl.name())

    expect = pl.DataFrame(
        {"a": [1], "s": [None]},
        schema={"a": pl.Int64, "s": pl.Struct({"b": pl.Int64})},
    )
    for reader_override in [None, "pyiceberg"]:
        lf = pl.scan_iceberg(tbl, reader_override=reader_override)  # type: ignore[arg-type]
        assert_frame_equal(lf.collect(), expect)
        assert_frame_equal(lf.filter(pl.col("s").is_null()).collect(), expect)
        assert lf.filter(pl.col("s").struct.field("b") == 5).collect().height == 0


@pytest.mark.write_disk
def test_scan_iceberg_missing_struct_child_default_with_identity_partition(
    tmp_path: Path,
) -> None:
    # The identity-partition values of files whose spec lacks the identity field hold
    # the field's `initial-default`, which is not partition data: a struct missing from
    # such a file stays null. A file of a spec with the identity field gets the struct
    # from its partition value.
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(pa.Table.from_pylist([{"a": 1}], schema=tbl.schema().as_arrow()))

    with tbl.update_schema() as update:
        update.add_column("s", StructType(NestedField(3, "b", LongType())))
    tbl = catalog.load_table(tbl.name())
    b_id = tbl.schema().find_field("s.b").field_id
    with tbl.update_spec() as update:
        update.add_identity("s.b")
    tbl = catalog.load_table(tbl.name())
    tbl.append(
        pa.Table.from_pylist([{"a": 2, "s": {"b": 7}}], schema=tbl.schema().as_arrow())
    )

    # Leave only `a` in the second file, so that `s` comes from its partition value.
    for task in tbl.scan().plan_files():
        if task.file.spec_id != 0:
            pq.write_table(
                pa.Table.from_pylist(
                    [{"a": 2}],
                    schema=schema_to_pyarrow(tbl.schema().select("a")),
                ),
                task.file.file_path.removeprefix("file://"),
            )

    md_path = Path(
        tbl.metadata_location.removeprefix("file:")
        # Windows //C:/... -> C:/...
        .removeprefix("//")
    )
    md_object = json.loads(md_path.read_text())
    _upgrade_to_v3(md_object)
    for schema in md_object["schemas"]:
        for field in schema["fields"]:
            if field["name"] == "s":
                field["type"]["fields"][0]["initial-default"] = 5
                assert field["type"]["fields"][0]["id"] == b_id
    md_path.write_text(json.dumps(md_object))
    tbl = catalog.load_table(tbl.name())

    dtype = pl.Struct({"b": pl.Int64})
    expect = pl.DataFrame(
        {"a": [1, 2], "s": [None, {"b": 7}]}, schema={"a": pl.Int64, "s": dtype}
    )
    engines: list[EngineType] = ["in-memory", "streaming"]
    for engine in engines:
        lf = pl.scan_iceberg(tbl, reader_override="native")
        assert_frame_equal(
            lf.collect(engine=engine),
            expect,
            check_row_order=False,
        )
        assert_frame_equal(
            lf.filter(pl.col("s").is_null()).collect(engine=engine),
            expect.head(1),
        )
        assert (
            lf.filter(pl.col("s").struct.field("b") == 5).collect(engine=engine).height
            == 0
        )
        # Files pruned by `a` shift the source indices of the presence masks.
        for a, i in [(1, 0), (2, 1)]:
            assert_frame_equal(
                lf.filter(pl.col("a") == a).collect(engine=engine),
                expect.slice(i, 1),
            )


@pytest.mark.write_disk
def test_scan_iceberg_required_column_added_without_default(tmp_path: Path) -> None:
    # PyIceberg and Java allow it (as an incompatible change); older files hold
    # nulls. (PyIceberg's reader refuses these files.)
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(
        pa.Table.from_pylist([{"a": 1}, {"a": 2}], schema=tbl.schema().as_arrow())
    )
    with tbl.update_schema(allow_incompatible_changes=True) as update:
        update.add_column("r", LongType(), required=True)
    tbl = catalog.load_table(tbl.name())

    lf = pl.scan_iceberg(tbl)
    assert lf.filter(pl.col("r").is_null()).collect().height == 2
    assert lf.filter(~pl.col("r").is_not_null()).collect().height == 2


@pytest.mark.write_disk
@pytest.mark.parametrize("reader_override", [None, "pyiceberg"])
def test_scan_iceberg_or_predicate_with_null_partition_values(
    tmp_path: Path, reader_override: str | None
) -> None:
    # PyIceberg's residual evaluator fails on `i > 0` for a null partition value.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "i", IntegerType()), NestedField(2, "s", StringType())
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "i_p")
        ),
    )
    arrow_schema = pa.schema([pa.field("i", pa.int32()), pa.field("s", pa.string())])
    df = pl.DataFrame(
        {"i": [1, None, -5, None], "s": ["a", "b", "c", "a"]},
        schema={"i": pl.Int32, "s": pl.String},
    )
    tbl.append(df.head(2).to_arrow().cast(arrow_schema))
    tbl.append(df.tail(2).to_arrow().cast(arrow_schema))

    lf = pl.scan_iceberg(tbl, reader_override=reader_override)  # type: ignore[arg-type]
    for predicate in [
        (pl.col("i") > 0) | (pl.col("s") == "a"),
        ~((pl.col("i") > 0) & (pl.col("s") == "b")),
        (pl.col("i") > 0) ^ (pl.col("s") == "a"),
    ]:
        assert_frame_equal(
            lf.filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.write_disk
def test_scan_iceberg_files_without_field_ids_use_name_mapping(
    tmp_path: Path,
) -> None:
    # E.g. files imported with `add_files`: their columns are found by the table's
    # name mapping, including after renames.
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "s", StructType(NestedField(3, "x", StringType()))),
            NestedField(4, "l", ListType(5, LongType(), element_required=False)),
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(
        pa.table(
            {
                "a": pa.array([1, 2], pa.int64()),
                "s": pa.array([{"x": "p"}, {"x": "q"}]),
                "l": pa.array([[1], [2, 3]], pa.list_(pa.int64())),
            }
        ),
        path,
    )
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    tbl = catalog.load_table(tbl.name())

    expect = pl.DataFrame(
        {"b": [1, 2], "s": [{"x": "p"}, {"x": "q"}], "l": [[1], [2, 3]]}
    )
    lf = pl.scan_iceberg(tbl)
    assert_frame_equal(lf.collect(), expect)
    assert_frame_equal(lf.filter(pl.col("b") == 2).collect(), expect.tail(1))


@pytest.mark.write_disk
@pytest.mark.parametrize("reuse", [True, False])
def test_scan_iceberg_reused_name_in_name_mapping_30689(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    reuse: bool,
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    if reuse:
        # moves `a` to the new field, also for the file
        with tbl.update_schema() as update:
            update.add_column("a", LongType())
    tbl = catalog.load_table(tbl.name())

    values = [None, None] if reuse else [1, 2]
    predicate = pl.col("b").is_null() if reuse else pl.col("b") > 1
    message = "not using the file statistics"

    lf = pl.scan_iceberg(tbl)
    b = pl.col("b")
    matches = lf.filter(predicate).select(pl.len())
    aggregates = lf.select(b.max(), n=b.null_count())

    def query() -> tuple[int, Any, int]:
        return matches.collect().item(), *aggregates.collect().row(0)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    assert lf.collect()["b"].to_list() == values
    assert query() == ((2, None, 2) if reuse else (1, 2, 0))
    assert (message in capfd.readouterr().err) == reuse

    # Without the check. One query in a row: another one replaces the resolved scan.
    n = matches.collect().item()
    plmonkeypatch.setenv("POLARS_ICEBERG_ALLOW_REUSED_NAMES", "1")
    capfd.readouterr()
    assert matches.collect().item() == (0 if reuse else n)
    assert message not in capfd.readouterr().err
    plmonkeypatch.setenv("POLARS_ICEBERG_ALLOW_REUSED_NAMES", "0")
    assert matches.collect().item() == n

    _remove_data_files(tbl)
    assert lf.select(pl.len()).collect().item() == 2
    if not reuse:
        assert aggregates.collect().row(0) == (2, 0)


@pytest.mark.write_disk
def test_scan_iceberg_dropped_name_in_name_mapping_30689(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", LongType())
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": [1, 2]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    with tbl.update_schema(allow_incompatible_changes=True) as update:
        update.delete_column("a")
    with tbl.update_schema() as update:
        update.add_column("a", LongType())
    tbl = catalog.load_table(tbl.name())

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    message = "not using the file statistics"
    capfd.readouterr()
    assert pl.scan_iceberg(tbl).filter(pl.col("b") > 5).collect().is_empty()
    assert message not in capfd.readouterr().err
    # The old schema has the dropped field.
    lf = pl.scan_iceberg(tbl, snapshot_id=snapshot.snapshot_id)
    assert lf.filter(pl.col("a").is_null()).collect().height == 2
    assert message in capfd.readouterr().err


@pytest.mark.write_disk
def test_scan_iceberg_dropped_name_of_partition_column_30689(tmp_path: Path) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform

    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", LongType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "b")),
    )
    # Its partition is null.
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [7]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema(allow_incompatible_changes=True) as update:
        update.delete_column("a")
    with tbl.update_schema() as update:
        update.rename_column("b", "a")

    lf = pl.scan_iceberg(catalog.load_table(tbl.name()))
    assert lf.collect()["a"].to_list() == [7]
    assert lf.filter(pl.col("a") == 7).collect().height == 1


@pytest.mark.write_disk
def test_scan_iceberg_reused_name_keeps_other_statistics_30689(tmp_path: Path) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform

    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "k", LongType()),
            NestedField(3, "p", LongType()),
        ),
        partition_spec=PartitionSpec(PartitionField(3, 1000, IdentityTransform(), "p")),
    )
    for i in range(3):
        path = tmp_path / f"{i}.parquet"
        pq.write_table(pa.table({"a": [i], "k": [10 * i], "p": [i]}), path)
        tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    with tbl.update_schema() as update:
        update.add_column("a", LongType())
    lf = pl.scan_iceberg(catalog.load_table(tbl.name()))
    a, b, k, p = pl.col("a"), pl.col("b"), pl.col("k"), pl.col("p")
    assert lf.filter(b.is_null()).collect()["a"].sort().to_list() == [0, 1, 2]
    assert lf.filter((b.is_null()) & (k == 20)).collect()["a"].to_list() == [2]
    assert lf.filter(~(b.is_not_null()) & (p == 2)).collect()["a"].to_list() == [2]
    assert lf.filter((b == 7) | (k == 20)).collect()["a"].to_list() == [2]

    # A query fails if it opens a file that is not there.
    for i in range(2):
        (tmp_path / f"{i}.parquet").unlink()
    for predicate in [k == 20, p == 2, (k == 20) & b.is_null(), (p > 1) & (a == 2)]:
        assert lf.filter(predicate).collect()["a"].to_list() == [2]
    assert lf.select(k.max(), p.min()).collect().row(0) == (20, 0)


@pytest.mark.write_disk
def test_scan_iceberg_dropped_struct_name_30689(tmp_path: Path) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform

    def struct_of(field_id: int) -> StructType:
        return StructType(NestedField(field_id, "x", LongType()))

    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", struct_of(3)), NestedField(2, "b", struct_of(4))
        ),
        partition_spec=PartitionSpec(PartitionField(4, 1000, IdentityTransform(), "p")),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [{"x": 7}]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema(allow_incompatible_changes=True) as update:
        update.delete_column("a")
    with tbl.update_schema() as update:
        update.rename_column("b", "a")

    lf = pl.scan_iceberg(catalog.load_table(tbl.name()))
    x = pl.col("a").struct.field("x")
    assert lf.select(x).collect().item() == 7
    assert lf.filter(x == 7).collect().height == 1


@pytest.mark.write_disk
def test_scan_iceberg_reused_name_of_removed_schema_30689(tmp_path: Path) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "c", LongType())
        ),
    )

    def rename(old: str, new: str) -> None:
        with tbl.update_schema() as update:
            update.rename_column(old, new)

    rename("a", "b")
    rename("c", "a")
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [7, 0]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    rename("a", "c")
    with tbl.update_schema() as update:
        update.add_column("a", LongType())

    # Only a schema that is removed now had `a` as the name of field 2.
    def remove_schema(metadata: dict[str, Any]) -> None:
        metadata["schemas"] = [
            schema
            for schema in metadata["schemas"]
            if all(f["id"] != 2 or f["name"] != "a" for f in schema["fields"])
        ]

    lf = pl.scan_iceberg(edited_iceberg_table(tbl, catalog, remove_schema))
    rows = lf.collect()
    c = pl.col("c")
    assert lf.filter(c.is_null()).collect().height == rows["c"].null_count()
    aggregates = [c.min(), c.max().alias("max"), c.null_count().alias("n")]
    assert_frame_equal(lf.select(aggregates).collect(), rows.select(aggregates))


@pytest.mark.write_disk
def test_scan_iceberg_files_positions(tmp_path: Path) -> None:
    from polars.io.iceberg.functions import _scan_iceberg_files

    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "v", LongType()))
    )
    for i in range(3):
        tbl.append(pa.table({"v": pa.array([10 * i, 10 * i + 1], pa.int64())}))
    tbl = catalog.load_table(tbl.name())

    def group(task: Any) -> int:
        return int(_scan_iceberg_files(tbl, [task], None).collect()["v"][0]) // 10

    path = next(t for t in tbl.scan().plan_files() if group(t) == 1).file.file_path
    tbl = _add_position_deletes(tbl, {path: [0]})
    tasks = list(tbl.scan().plan_files())
    ids = {group(t): i for i, t in enumerate(tasks)}
    lf = _scan_iceberg_files(tbl, tasks, None, positions=("f", "p"))

    expect = pl.DataFrame({"v": [0, 1, 11, 20, 21]}).with_columns(
        f=(pl.col("v") // 10).replace_strict(ids, return_dtype=pl.UInt32),
        p=(pl.col("v") % 10).cast(pl.get_index_type()),
    )
    assert_frame_equal(lf.collect().sort("v"), expect)
    # Again, through the cached expansion.
    assert_frame_equal(lf.collect().sort("v"), expect)
    # The row index moves after the deletes, next to the position.
    full = lf.collect().with_row_index()
    assert_frame_equal(lf.with_row_index().tail(2).collect(), full.tail(2))
    assert_frame_equal(lf.select("f").collect().sort("f"), expect.select("f").sort("f"))
    assert_frame_equal(lf.select("p").collect().sort("p"), expect.select("p").sort("p"))
    assert_frame_equal(
        lf.filter(pl.col("p") == 1).collect().sort("v"), expect[[1, 2, 4]]
    )
    with pytest.raises(ValueError):
        _scan_iceberg_files(tbl, tasks, None, positions=("v", "p")).collect_schema()


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("query", "n_columns"),
    [
        (lambda lf: lf.filter(pl.col("a") > 4).select("b"), 2),  # swapped renames
        (lambda lf: lf.select("c"), 0),  # added later
        (lambda lf: lf.select(pl.len()), 0),  # all pruned
    ],
)
def test_scan_iceberg_pruned_metadata_by_field_id(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    n_columns: int,
) -> None:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", LongType()),
            NestedField(3, "d", LongType()),
        ),
    )
    pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "d": [7, 8, 9]}).write_iceberg(
        tbl, mode="append"
    )
    # Swap a <-> b, then add c.
    for old, new in [("a", "tmp"), ("b", "a"), ("tmp", "b")]:
        with tbl.update_schema() as update:
            update.rename_column(old, new)
    with tbl.update_schema() as update:
        update.add_column("c", LongType())
    tbl = catalog.load_table(tbl.name())

    q = query(scan_resolved_heavy(tbl))
    expected = q.collect()

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    assert_frame_equal(q.collect(), expected)
    assert q._ldf._retained_parquet_footers(columns=True) == [[(0, n_columns)]]


@pytest.mark.write_disk
def test_scan_iceberg_pruned_metadata_without_field_ids(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Files without field IDs (e.g. `add_files`) are left unpruned.
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", LongType()),
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(
        pa.table(
            {"a": pa.array([1, 2], pa.int64()), "b": pa.array([3, 4], pa.int64())}
        ),
        path,
    )
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.rename_column("a", "renamed")
    tbl = catalog.load_table(tbl.name())

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    lf = scan_resolved_heavy(tbl).select("renamed")

    assert_frame_equal(lf.collect(), pl.DataFrame({"renamed": [1, 2]}))
    assert lf._ldf._retained_parquet_footers(columns=True) == [[(0, 2)]]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_pruned_metadata(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Selecting `v` keeps the delete key `k` and prunes `x`.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(2, "v", StringType()),
            NestedField(3, "x", LongType()),
        ),
    )
    tbl.append(pa.table({"k": [1, 2], "v": ["a", "b"], "x": [3, 4]}))
    tbl = _add_equality_deletes(tbl, _keys(1), [1])

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    q = scan_resolved_heavy(tbl).select("v")
    assert_frame_equal(q.collect(), pl.DataFrame({"v": ["b"]}))
    assert q._ldf._retained_parquet_footers(columns=True) == [[(0, 2)]]


@pytest.mark.write_disk
@pytest.mark.parametrize(("extra_columns", "n_columns"), [("raise", 2), ("ignore", 1)])
def test_scan_parquet_pruned_metadata_mapped_extra_columns(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    extra_columns: Literal["raise", "ignore"],
    n_columns: int,
) -> None:
    # extra_columns='raise' must still see `a`, which is not in the mapping.
    def field(name: str, id: int) -> pa.Field:
        return pa.field(name, pa.int64(), metadata={"PARQUET:field_id": str(id)})

    path = tmp_path / "x.parquet"
    pq.write_table(
        pa.table(
            {"a": [1], "b": [2]}, schema=pa.schema([field("a", 1), field("b", 2)])
        ),
        path,
    )

    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", "1")

    lf = pl.scan_parquet(
        path,
        _column_mapping=(
            "iceberg-column-mapping",
            pa.schema([field("b", 2), field("c", 3)]),
        ),
        extra_columns=extra_columns,
        missing_columns="insert",
    ).select("b")

    assert lf._ldf._retained_parquet_footers(columns=True) == [[(0, n_columns)]]
    with (
        pytest.raises(pl.exceptions.SchemaError, match="extra column")
        if extra_columns == "raise"
        else contextlib.nullcontext()
    ):
        assert_frame_equal(lf.collect(), pl.DataFrame({"b": [2]}))


@pytest.mark.write_disk
def test_scan_iceberg_name_mapping_projections(tmp_path: Path) -> None:
    # Projections that leave out (nested) columns of files without field IDs, or
    # project no column of the file at all.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "s", StructType(NestedField(3, "x", StringType()))),
            NestedField(
                4,
                "m",
                MapType(
                    5,
                    StringType(),
                    6,
                    StructType(NestedField(7, "y", LongType())),
                    value_required=False,
                ),
            ),
            NestedField(
                8,
                "l",
                ListType(
                    9,
                    StructType(NestedField(10, "z", LongType())),
                    element_required=False,
                ),
            ),
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(
        pa.table(
            {
                "a": pa.array([1, 2], pa.int64()),
                "s": pa.array([{"x": "p"}, {"x": "q"}]),
                "m": pa.array(
                    [[("k", {"y": 1})], []],
                    pa.map_(pa.string(), pa.struct([("y", pa.int64())])),
                ),
                "l": pa.array(
                    [[{"z": 1}], None], pa.list_(pa.struct([("z", pa.int64())]))
                ),
            }
        ),
        path,
    )
    tbl.add_files([format_file_uri_iceberg(path)])

    lf = pl.scan_iceberg(tbl, use_metadata_statistics=False)
    df = lf.collect()
    assert df.height == 2

    assert_frame_equal(lf.select("a").collect(), df.select("a"))
    assert_frame_equal(lf.drop("s").collect(), df.drop("s"))
    assert_frame_equal(lf.select("m").collect(), df.select("m"))
    assert_frame_equal(lf.select("l").collect(), df.select("l"))
    assert_frame_equal(lf.drop("l", "m").collect(), df.drop("l", "m"))
    assert lf.select(pl.len()).collect().item() == 2
    assert lf.with_row_index().select("index").collect().to_series().to_list() == [
        0,
        1,
    ]


@pytest.mark.write_disk
def test_scan_iceberg_name_mapping_of_dropped_columns_only(tmp_path: Path) -> None:
    # The name mapping only names a column that has been dropped, so it maps no
    # current column. It still exists: the file's unmapped columns are not read by
    # name, and the current column is missing from the file.
    tbl, catalog = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": pa.array([1, 2], pa.int64())}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.add_column("b", LongType())
        update.delete_column("a")
    with tbl.transaction() as tx:
        tx.set_properties(
            {
                "schema.name-mapping.default": json.dumps(
                    [{"field-id": 1, "names": ["a"]}]
                )
            }
        )
    tbl = catalog.load_table(tbl.name())

    expect = pl.DataFrame({"b": pl.Series([None, None], dtype=pl.Int64)})
    lf = pl.scan_iceberg(tbl)
    assert_frame_equal(lf.collect(), expect)
    assert_frame_equal(lf.filter(pl.col("b").is_null()).collect(), expect)


@pytest.mark.write_disk
def test_scan_iceberg_name_mapping_change_rescans(tmp_path: Path) -> None:
    # The name mapping can change without a new snapshot; collecting the same
    # LazyFrame again uses the new one.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", LongType())
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(
        pa.table({"a": pa.array([1], pa.int64()), "b": pa.array([2], pa.int64())}),
        path,
    )
    tbl.add_files([format_file_uri_iceberg(path)])

    lf = pl.scan_iceberg(tbl)
    assert lf.collect().rows() == [(1, 2)]

    swapped = [{"field-id": 1, "names": ["b"]}, {"field-id": 2, "names": ["a"]}]
    with tbl.transaction() as tx:
        tx.set_properties({"schema.name-mapping.default": json.dumps(swapped)})
    tbl.refresh()

    assert lf.collect().rows() == [(2, 1)]


@pytest.mark.write_disk
def test_scan_iceberg_partial_field_ids(tmp_path: Path) -> None:
    # As in Iceberg Java, a file with field IDs is read by them; its fields without
    # one are missing.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", StringType()),
            NestedField(3, "s", StructType(NestedField(4, "x", LongType()))),
        ),
    )

    def field_id(field: pa.Field, id: int) -> pa.Field:
        return field.with_metadata({b"PARQUET:field_id": str(id).encode()})

    schema = pa.schema(
        [
            field_id(pa.field("a", pa.int64()), 1),
            pa.field("b", pa.string()),
            field_id(pa.field("s", pa.struct([pa.field("x", pa.int64())])), 3),
        ]
    )
    path = tmp_path / "partial-field-ids.parquet"
    pq.write_table(
        pa.table(
            {"a": [1, 2], "b": ["x", "y"], "s": [{"x": 1}, {"x": 2}]}, schema=schema
        ),
        path,
    )
    tbl.add_files([format_file_uri_iceberg(path)])

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(),
        pl.DataFrame(
            {
                "a": [1, 2],
                "b": pl.Series([None, None], dtype=pl.String),
                "s": pl.Series([{"x": None}, {"x": None}]).cast(
                    pl.Struct({"x": pl.Int64})
                ),
            }
        ),
    )


@pytest.mark.write_disk
def test_scan_iceberg_timestamp_millis_files(tmp_path: Path) -> None:
    # Iceberg Java reads TIMESTAMP_MILLIS columns, e.g. of files added with
    # `add_files`.
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "ts", TimestampType()))
    )
    path = tmp_path / "millis.parquet"
    pq.write_table(
        pa.table(
            {
                "ts": pa.array(
                    [datetime(2024, 1, 1, 12, 0, 0, 500000)], pa.timestamp("ms")
                )
            }
        ),
        path,
    )
    tbl.add_files([format_file_uri_iceberg(path)])

    assert pl.scan_iceberg(tbl).collect().to_series().to_list() == [
        datetime(2024, 1, 1, 12, 0, 0, 500000)
    ]


def _append_hand_built_data_file(
    tbl: pyiceberg.table.Table, table: pa.Table, **data_file_args: Any
) -> pyiceberg.table.Table:
    """Append `table` as a data file with metadata from `data_file_args`."""
    from pyiceberg.manifest import DataFile, DataFileContent, FileFormat
    from pyiceberg.typedef import Record

    local_path = Path(
        tbl.location().removeprefix("file://"), "data", f"{uuid.uuid4()}.parquet"
    )
    local_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, local_path)

    data_file = DataFile.from_args(
        **{
            "content": DataFileContent.DATA,
            "file_path": format_file_uri_iceberg(local_path),
            "file_format": FileFormat.PARQUET,
            "partition": Record(),
            "record_count": table.num_rows,
            "file_size_in_bytes": local_path.stat().st_size,
            **data_file_args,
        }
    )
    data_file.spec_id = tbl.spec().spec_id

    with tbl.transaction() as tx, tx.update_snapshot().fast_append() as append:
        append.append_data_file(data_file)

    return tbl.catalog.load_table(tbl.name())


@pytest.mark.write_disk
def test_scan_iceberg_unknown_record_count(tmp_path: Path) -> None:
    # Some format v1 writers write -1 for an unknown record count.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", LongType())),
        properties={"format-version": "1"},
    )
    schema = pa.schema(
        [pa.field("x", pa.int64(), metadata={b"PARQUET:field_id": b"1"})]
    )
    tbl = _append_hand_built_data_file(
        tbl, pa.table({"x": [1, 2, 3]}, schema=schema), record_count=-1
    )

    lf = pl.scan_iceberg(tbl)
    assert lf.select(pl.len()).collect().item() == 3
    assert lf.collect().height == 3

    tbl = _append_hand_built_data_file(tbl, pa.table({"x": [4, 5]}, schema=schema))

    lf = pl.scan_iceberg(tbl)
    assert lf.select(pl.len()).collect().item() == 5
    assert lf.collect().height == 5


@pytest.mark.write_disk
def test_scan_iceberg_null_count_beyond_u32(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "x", LongType()), NestedField(2, "y", LongType())
        ),
    )
    schema = pa.schema(
        [
            pa.field("x", pa.int64(), metadata={b"PARQUET:field_id": b"1"}),
            pa.field("y", pa.int64(), metadata={b"PARQUET:field_id": b"2"}),
        ]
    )
    # Metadata as for a file with more rows than fit in a u32, of which all `x` are
    # null.
    n = 2**32 + 10
    tbl = _append_hand_built_data_file(
        tbl,
        pa.table({"x": [None, None], "y": [1, 2]}, schema=schema),
        record_count=n,
        null_value_counts={1: n, 2: 0},
    )

    lf = pl.scan_iceberg(tbl)
    assert lf.filter(pl.col("x").is_null()).select(
        "y"
    ).collect().to_series().to_list() == [1, 2]
    assert lf.filter(pl.col("y") > 0).select("y").collect().to_series().to_list() == [
        1,
        2,
    ]


@pytest.mark.write_disk
@pytest.mark.parametrize("mixed", [False, True], ids=["container_counts", "mixed"])
def test_scan_iceberg_container_null_counts_31402(tmp_path: Path, mixed: bool) -> None:
    # DuckDB writes null counts for struct, list and map columns themselves.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(
                1,
                "s",
                StructType(
                    NestedField(2, "x", LongType()),
                    NestedField(3, "t", StructType(NestedField(4, "y", LongType()))),
                ),
            ),
            NestedField(5, "l", ListType(6, LongType(), element_required=False)),
            NestedField(
                7, "m", MapType(8, StringType(), 9, LongType(), value_required=False)
            ),
            NestedField(10, "i", LongType()),
        ),
    )
    schema = tbl.schema()
    files = [
        (
            {
                "s": [{"x": None, "t": {"y": None}}, {"x": 1, "t": {"y": 2}}],
                "l": [[None], [1]],
                "m": [[("a", None)], [("b", 1)]],
                "i": [None, 1],
            },
            {"s": 0, "s.x": 1, "s.t": 0, "s.t.y": 1, "l": 0, "l.element": 1}
            | {"m": 0, "m.key": 0, "m.value": 1, "i": 1},
        ),
        (
            {
                "s": [None, {"x": 1, "t": {"y": 2}}],
                "l": [None, [2]],
                "m": [None, [("c", 2)]],
                "i": [2, 3],
            },
            {"s": 1, "s.x": 1, "s.t": 1, "s.t.y": 1, "l": 1, "l.element": 1}
            | {"m": 1, "m.key": 1, "m.value": 1, "i": 0},
        ),
    ]
    for i, (rows, counts) in enumerate(files):
        tbl = _append_hand_built_data_file(
            tbl,
            pa.table(rows, schema=schema_to_pyarrow(schema)),
            null_value_counts={}
            if mixed and i == 0
            else {schema.find_field(k).field_id: v for k, v in counts.items()},
        )

    # Only the struct's counts are unknown.
    stats = resolved_table_statistics(tbl, filter_columns=["s", "l", "m", "i"])
    assert stats is not None
    assert stats["s_nc"].null_count() == 2
    assert set(stats.select("l_nc", "m_nc", "i_nc").rows()) == {
        (None, None, None) if mixed else (0, 0, 1),
        (1, 1, 0),
    }

    lf = pl.scan_iceberg(tbl)
    expected = lf.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    assert expected.height == 4
    x = pl.col("s").struct.field("x")
    for predicate in [
        x.is_null(),
        x.is_not_null(),
        x == 1,
        pl.col("s").struct.field("t").struct.field("y").is_null(),
        pl.col("s").is_null(),
        pl.col("l").is_null(),
        pl.col("l").is_not_null(),
        pl.col("m").is_null(),
        pl.col("m").is_not_null(),
    ]:
        assert_frame_equal(lf.filter(predicate).collect(), expected.filter(predicate))


@pytest.mark.write_disk
def test_scan_iceberg_metadata_file_removed_after_load(tmp_path: Path) -> None:
    # E.g. by `write.metadata.previous-versions-max` after newer commits.
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    df = pl.DataFrame({"a": [1, 2]})
    tbl.append(df.to_arrow())
    Path(tbl.metadata_location.removeprefix("file:").removeprefix("//")).unlink()

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df)


@pytest.mark.write_disk
def test_scan_iceberg_reader_pyiceberg_negated_predicates_keep_nulls(
    tmp_path: Path,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "i", LongType()), NestedField(2, "s", StringType())
        ),
    )
    df = pl.DataFrame({"i": [1, 2, None], "s": ["ab", "cd", None]})
    tbl.append(df.to_arrow())

    lf = pl.scan_iceberg(tbl, reader_override="pyiceberg")
    for predicate in [
        ~pl.col("i").is_in([1, 3], nulls_equal=True),
        pl.col("i").ne_missing(1),
        ~pl.col("s").str.starts_with("a"),
    ]:
        assert_frame_equal(
            lf.filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.parametrize(
    ("dtype", "iceberg_type", "values"),
    [
        (pl.Int8, IntegerType(), [0, 1, -1, 127, -128]),
        (pl.Int32, IntegerType(), [0, 34, -1, 2**31 - 1, -(2**31)]),
        (pl.Int64, LongType(), [0, 34, -1, 2**63 - 1, -(2**63)]),
        (pl.UInt32, LongType(), [0, 34, 2**32 - 1]),
        (pl.UInt64, LongType(), [0, 34, 2**63 - 1]),
        (pl.Date, DateType(), [date(2017, 11, 16), date(1969, 12, 31), date(1, 1, 1)]),
        (pl.Time, TimeType(), [time(22, 31, 8), time(0), time(23, 59, 59, 999999)]),
        *[
            (
                dtype,
                TimestampType(),
                [datetime(2017, 11, 16, 22, 31, 8), datetime(1969, 12, 31, 23, 59)],
            )
            for dtype in [pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")]
        ],
        (
            pl.Datetime("us", "UTC"),
            TimestamptzType(),
            [datetime(2017, 11, 16, 22, 31, 8, tzinfo=zoneinfo.ZoneInfo("UTC"))],
        ),
        (
            pl.Decimal(38, 2),
            DecimalType(38, 2),
            [
                D("14.20"),
                D("0"),
                D("-0.01"),
                D("1.27"),
                D("1.28"),
                D("-1.28"),
                D("-1.29"),
                D("999999999999999999999999999999999999.99"),
                D("-999999999999999999999999999999999999.99"),
            ],
        ),
        (pl.String, StringType(), ["iceberg", "", "a", "😁", "abcd", "abcde"]),
        (pl.Binary, BinaryType(), [b"\x00\x01\x02\x03", b"", b"\xff", b"abcdefg"]),
    ],
)
def test_mm3_hash_matches_iceberg_bucket_hash(
    dtype: pl.DataType, iceberg_type: Any, values: list[Any]
) -> None:
    hash_func = BucketTransform(16).transform(iceberg_type, bucket=False)

    s = pl.Series("a", [*values, None], dtype=dtype)
    expected = pl.Series("a", [*map(hash_func, values), None], dtype=pl.Int32)

    assert_series_equal(
        s.to_frame().select(pl.col("a")._mm3_hash()).to_series(), expected
    )
    assert_series_equal(
        s.to_frame().lazy().select(pl.col("a")._mm3_hash()).collect().to_series(),
        expected,
    )


def test_mm3_hash_timestamp_ns_truncates_to_micros() -> None:
    hash_func = BucketTransform(16).transform(TimestampNanoType(), bucket=False)
    nanos = [0, 1, 999, 1000, -1, -999, -1000, -1001, 1510871468123456789]

    s = pl.Series("a", nanos, dtype=pl.Int64).cast(pl.Datetime("ns"))
    expected = pl.Series("a", [hash_func(v) for v in nanos], dtype=pl.Int32)

    assert_series_equal(
        s.to_frame().select(pl.col("a")._mm3_hash()).to_series(), expected
    )


def test_mm3_hash_null_and_unsupported() -> None:
    assert_series_equal(
        pl.select(pl.lit(None)._mm3_hash()).to_series(),
        pl.Series("literal", [None], dtype=pl.Int32),
    )

    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.select(pl.lit(1.0)._mm3_hash())

    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.LazyFrame({"a": [1.0]}).select(pl.col("a")._mm3_hash()).collect_schema()


def _local_path(path: str) -> Path | None:
    """`None` if `path` is not local."""
    if path.startswith("file://") or "://" not in path:
        local = Path(path.removeprefix("file://"))
        local.parent.mkdir(parents=True, exist_ok=True)
        return local
    return None


def _write_table_file(tbl: Any, path: str, data: bytes) -> int:
    """Returns the size."""
    if (local := _local_path(path)) is not None:
        local.write_bytes(data)
    else:
        with tbl.io.new_output(path).create(overwrite=True) as f:
            f.write(data)
    return len(data)


def _write_parquet_file(tbl: Any, path: str, table: Any) -> int:
    """Returns the size."""
    if (local := _local_path(path)) is not None:
        pq.write_table(table, local)
        return local.stat().st_size
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return _write_table_file(tbl, path, buffer.getvalue())


def _add_position_deletes(
    tbl: Any,
    deletes: dict[str, list[int]],
    *,
    single_delete_file: bool = False,
    partition: Any = None,
    path_bounds: bool = True,
    deletion_vectors: bool = False,
    stale_deletion_vectors: dict[str, list[int]] | None = None,
    referenced_data_file: bool = False,
    row_bounds: dict[int, tuple[bytes, bytes]] | None = None,
    summary: dict[str, str] | None = None,
    equality_ids: list[int] | None = None,
    branch: str = "main",
    file_format: Any = None,
) -> Any:
    """
    Commit a snapshot to `branch` adding one position delete file per data file.

    `row_bounds` adds (lower, upper) bounds of the deleted rows' columns, by field ID.
    `summary` holds properties of the snapshot summary, written as given.
    With `equality_ids`, the delete files are listed as equality deletes of those field
    IDs instead (for checks that refuse them from the manifests: the files are not).

    With `single_delete_file`, one delete file holds the deletes of all data files (it
    is then scoped to the partition rather than to a data file). `partition` is the
    partition tuple of the delete files (default: unpartitioned). Without
    `path_bounds`, the delete files have no `file_path` bounds, so they are scoped to
    the partition even when they reference one data file.

    With `deletion_vectors`, each data file gets a deletion vector (Puffin file) with
    `referenced_data_file` set and no `file_path` bounds, as Iceberg Java writes them.
    `stale_deletion_vectors` adds another deletion vector of the data file before it,
    in the same Puffin file, which the delete file entry does not reference.
    With `referenced_data_file`, Parquet delete files of one data file set
    `referenced_data_file` (in a format version 3 manifest). `file_format` only labels
    the Parquet delete files.

    PyIceberg cannot write merge-on-read deletes, so the delete files, the delete
    manifest and the manifest list are written with its low-level writers.
    """
    import uuid

    import pyarrow as pa
    from pyiceberg.avro.file import AvroOutputFile
    from pyiceberg.manifest import (
        DataFile,
        DataFileContent,
        FileFormat,
        ManifestContent,
        ManifestEntry,
        ManifestEntryStatus,
        ManifestWriterV2,
        write_manifest_list,
    )
    from pyiceberg.table.refs import SnapshotRefType
    from pyiceberg.table.snapshots import Operation, Snapshot, Summary
    from pyiceberg.table.update import AddSnapshotUpdate, SetSnapshotRefUpdate
    from pyiceberg.typedef import Record

    class DeleteManifestWriter(ManifestWriterV2):  # type: ignore[misc]
        def content(self) -> ManifestContent:
            return ManifestContent.DELETES

        @property
        def version(self) -> Any:
            # Format version 3 data files hold `referenced_data_file`.
            return 3 if deletion_vectors or referenced_data_file else 2

        def new_writer(self) -> Any:
            return AvroOutputFile[ManifestEntry](
                output_file=self._output_file,
                file_schema=self._with_partition(self.version),
                record_schema=self._with_partition(self.version),
                schema_name="manifest_entry",
                metadata=self._meta,
            )

        @property
        def _meta(self) -> dict[str, str]:
            return {**super()._meta, "content": "deletes"}

    path_field_id, pos_field_id = 2147483546, 2147483545
    delete_schema = pa.schema(
        [
            pa.field(
                "file_path",
                pa.string(),
                nullable=False,
                metadata={"PARQUET:field_id": str(path_field_id)},
            ),
            pa.field(
                "pos",
                pa.int64(),
                nullable=False,
                metadata={"PARQUET:field_id": str(pos_field_id)},
            ),
        ]
    )

    parent = tbl.snapshot_by_name(branch)
    snapshot_id = uuid.uuid4().int >> 65
    sequence_number = tbl.metadata.last_sequence_number + 1

    groups = (
        [deletes]
        if single_delete_file
        else [{data_path: positions} for data_path, positions in deletes.items()]
    )
    delete_files = []
    if deletion_vectors:
        assert not single_delete_file
        for data_path, positions in deletes.items():
            path = f"{tbl.location()}/data/dv-{uuid.uuid4()}.puffin"
            stale = (stale_deletion_vectors or {}).get(data_path)
            blobs = [
                *([_deletion_vector_blob(stale)] if stale is not None else []),
                _deletion_vector_blob(positions),
            ]
            cardinalities = [
                *([len(stale)] if stale is not None else []),
                len(positions),
            ]
            offsets = [4]
            for b in blobs[:-1]:
                offsets.append(offsets[-1] + len(b))
            blob = blobs[-1]
            footer = json.dumps(
                {
                    "blobs": [
                        {
                            "type": "deletion-vector-v1",
                            "fields": [pos_field_id - 1],
                            "snapshot-id": -1,
                            "sequence-number": -1,
                            "offset": offset,
                            "length": len(b),
                            "properties": {
                                "referenced-data-file": data_path,
                                "cardinality": str(cardinality),
                            },
                        }
                        for b, offset, cardinality in zip(
                            blobs, offsets, cardinalities, strict=True
                        )
                    ]
                }
            ).encode()
            puffin = b"".join(
                [
                    b"PFA1",
                    *blobs,
                    b"PFA1",
                    footer,
                    len(footer).to_bytes(4, "little"),
                    bytes(4),
                    b"PFA1",
                ]
            )
            _write_table_file(tbl, path, puffin)
            data_file = DataFile.from_args(
                _table_format_version=3,
                content=DataFileContent.POSITION_DELETES,
                file_path=path,
                file_format=FileFormat.PUFFIN,
                partition=Record() if partition is None else partition,
                record_count=len(positions),
                file_size_in_bytes=len(puffin),
                referenced_data_file=data_path,
                content_offset=offsets[-1],
                content_size_in_bytes=len(blob),
            )
            data_file.spec_id = tbl.spec().spec_id
            delete_files.append(data_file)
        groups = []

    for group in groups:
        path = f"{tbl.location()}/data/delete-{uuid.uuid4()}.parquet"
        rows = [(p, pos) for p in sorted(group) for pos in group[p]]
        size = _write_parquet_file(
            tbl,
            path,
            pa.table(
                {"file_path": [p for p, _ in rows], "pos": [pos for _, pos in rows]},
                schema=delete_schema,
            ),
        )
        assert not (referenced_data_file and single_delete_file)
        data_file = DataFile.from_args(
            _table_format_version=3 if referenced_data_file else 2,
            **(
                {"referenced_data_file": next(iter(group))}
                if referenced_data_file
                else {}
            ),
            content=(
                DataFileContent.POSITION_DELETES
                if equality_ids is None
                else DataFileContent.EQUALITY_DELETES
            ),
            equality_ids=equality_ids,
            file_path=path,
            file_format=FileFormat.PARQUET if file_format is None else file_format,
            partition=Record() if partition is None else partition,
            record_count=len(rows),
            file_size_in_bytes=size,
            lower_bounds={
                **({path_field_id: min(group).encode()} if path_bounds else {}),
                **{i: lo for i, (lo, _) in (row_bounds or {}).items()},
            },
            upper_bounds={
                **({path_field_id: max(group).encode()} if path_bounds else {}),
                **{i: hi for i, (_, hi) in (row_bounds or {}).items()},
            },
        )
        data_file.spec_id = tbl.spec().spec_id
        delete_files.append(data_file)

    manifest_path = f"{tbl.location()}/metadata/{uuid.uuid4()}-m0.avro"
    with DeleteManifestWriter(
        spec=tbl.spec(),
        schema=tbl.schema(),
        output_file=tbl.io.new_output(manifest_path),
        snapshot_id=snapshot_id,
        avro_compression="deflate",
    ) as writer:
        for data_file in delete_files:
            writer.add(
                ManifestEntry.from_args(
                    status=ManifestEntryStatus.ADDED,
                    snapshot_id=snapshot_id,
                    data_file=data_file,
                )
            )
    delete_manifest = writer.to_manifest_file()

    list_path = f"{tbl.location()}/metadata/snap-{snapshot_id}-{uuid.uuid4()}.avro"
    with write_manifest_list(
        format_version=2,
        output_file=tbl.io.new_output(list_path),
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent.snapshot_id,
        sequence_number=sequence_number,
        avro_compression="deflate",
    ) as list_writer:
        list_writer.add_manifests([delete_manifest, *parent.manifests(tbl.io)])

    snapshot = Snapshot.model_validate(
        {
            "snapshot-id": snapshot_id,
            "parent-snapshot-id": parent.snapshot_id,
            "sequence-number": sequence_number,
            "manifest-list": list_path,
            "summary": Summary(Operation.DELETE, **(summary or {})),
            "schema-id": tbl.schema().schema_id,
        }
    )
    set_ref = SetSnapshotRefUpdate.model_validate(
        {"ref-name": branch, "type": SnapshotRefType.BRANCH, "snapshot-id": snapshot_id}
    )
    tbl.catalog.commit_table(
        tbl,
        requirements=(),
        updates=(AddSnapshotUpdate(snapshot=snapshot), set_ref),
    )
    return tbl.catalog.load_table(tbl.name())


def _deletion_vector_blob(positions: list[int]) -> bytes:
    """A `deletion-vector-v1` Puffin blob deleting `positions` (< 2**32)."""
    import zlib

    from pyroaring import BitMap  # type: ignore[import-not-found]

    bitmap = BitMap(positions)
    bitmap.run_optimize()
    # One 32-bit Roaring bitmap, of key 0 (the upper 32 bits of the positions).
    vector: bytes = (
        (1).to_bytes(8, "little") + (0).to_bytes(4, "little") + bitmap.serialize()
    )
    body = b"\xd1\xd3\x39\x64" + vector
    return len(body).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")


def test_iceberg_native_storage_options(monkeypatch: pytest.MonkeyPatch) -> None:
    import polars.io.iceberg._plugin as plugin

    class Table:
        def __init__(
            self,
            properties: dict[str, Any],
            location: str = "s3://bucket/t",
            table_properties: dict[str, str] | None = None,
        ) -> None:
            self.io = type("IO", (), {"properties": properties})()
            self._location = location
            self.properties = table_properties or {}

        def location(self) -> str:
            return self._location

    # Polars' own reads and writes (PyIceberg planner, sink) take them as the plugin
    table = Table(
        {"s3.region": "eu-west-1", "s3.access-key-id": "k", "s3.secret-access-key": "s"}
    )
    assert plugin._native_storage_options(table, None) == {  # type: ignore[arg-type]
        "aws_region": "eu-west-1",
        "aws_access_key_id": "k",
        "aws_secret_access_key": "s",
    }
    # the user's credentials replace the catalog's
    assert plugin._native_storage_options(table, {"aws_profile": "p"}) == {  # type: ignore[arg-type]
        "aws_region": "eu-west-1",
        "aws_profile": "p",
    }
    for key in (
        "aws_container_authorization_token_file",
        "container_authorization_token_file",
    ):
        assert plugin._native_storage_options(table, {key: "/f"}) == {  # type: ignore[arg-type]
            "aws_region": "eu-west-1",
            key: "/f",
        }
    # remote signing has no object store equivalent: the user's options alone
    table = Table({"s3.remote-signing-enabled": "true", "s3.region": "eu-west-1"})
    assert plugin._native_storage_options(table, None) is None  # type: ignore[arg-type]
    assert plugin._native_storage_options(table, {"s3.region": "us-east-1"}) == {  # type: ignore[arg-type]
        "aws_region": "us-east-1"
    }
    # with empty values unset
    assert plugin._native_storage_options(table, {"s3.region": ""}) == {}  # type: ignore[arg-type]
    # properties of other backends don't apply
    table = Table({"s3.region": "eu-west-1", "adls.account-name": "a"}, "gs://b/t")
    assert plugin._native_storage_options(table, None) == {}  # type: ignore[arg-type]
    table = Table({"s3.region": "eu-west-1"}, "file:///tmp/t")
    assert plugin._native_storage_options(table, None) == {}  # type: ignore[arg-type]
    # unless the data files are elsewhere
    table = Table(
        {"s3.region": "eu-west-1"},
        "file:///tmp/t",
        {"write.data.path": "s3://bucket/data"},
    )
    assert plugin._native_storage_options(table, None) == {  # type: ignore[arg-type]
        "aws_region": "eu-west-1"
    }
    # files read on another backend than the data path take that backend's
    table = Table({"s3.region": "eu-west-1"}, "gs://b/t")
    assert plugin._native_storage_options(table, None, "s3://b/f.parquet") == {  # type: ignore[arg-type]
        "aws_region": "eu-west-1"
    }
    table = Table(
        {"s3.region": "eu-west-1"}, "s3://b/t", {"write.data.path": "s3://b/d"}
    )
    assert plugin._native_storage_options(table, None, "gs://b/f.parquet") == {}  # type: ignore[arg-type]
    # an alias of the same backend keeps the data path
    assert plugin._native_storage_options(table, None, "s3a://b/f.parquet") == {  # type: ignore[arg-type]
        "aws_region": "eu-west-1"
    }
    # boolean values, which PyIceberg takes
    table = Table({"s3.force-virtual-addressing": True})
    assert plugin._native_storage_options(table, None) == {  # type: ignore[arg-type]
        "aws_virtual_hosted_style_request": "true"
    }
    # the storage host is not the OAuth authority host: the URL gives it
    table = Table(
        {"adls.account-host": "h.blob.core.windows.net", "adls.account-name": "a"},
        "abfss://c@a.dfs.core.windows.net/t",
    )
    assert plugin._native_storage_options(table, None) == {  # type: ignore[arg-type]
        "azure_storage_account_name": "a"
    }
    # the user's keys come last, in their order: of two aliases, the later one wins
    table = Table({"s3.endpoint": "c"})
    user = {"aws_endpoint": "first", "aws_endpoint_url": "last"}
    out = plugin._native_storage_options(table, user)  # type: ignore[arg-type]
    assert out is not None
    assert list(out.items()) == [
        ("aws_endpoint", "first"),
        ("aws_endpoint_url", "last"),
    ]
    # empty user values are unset: they keep the catalog's credentials
    table = Table({"s3.access-key-id": "k", "s3.secret-access-key": "s"})
    assert plugin._native_storage_options(table, {"aws_session_token": ""}) == {  # type: ignore[arg-type]
        "aws_access_key_id": "k",
        "aws_secret_access_key": "s",
    }


def _add_equality_deletes(
    tbl: Any,
    rows: Any,
    equality_ids: list[int],
    *,
    partition: Any = None,
    spec_id: int | None = None,
    data: Any = None,
    position_deletes: dict[str, list[int]] | None = None,
    manifests: int = 1,
    stats: bool = False,
    file_format: Any = None,
    without_sequence_number: bool = False,
    data_file_format: Any = None,
    record_count: int | None = None,
    data_record_count: int | None = None,
    data_partition: Any = None,
    data_without_sequence_number: bool = False,
    data_spec_id: int | None = None,
) -> Any:
    """
    Commit a snapshot adding an equality delete file holding `rows`.

    Without `partition`, the delete is global. `data` adds a data file in the same
    snapshot (same sequence number), in `data_partition` (default: `partition`) of
    spec `data_spec_id` (default: the delete's), or as an existing entry without
    sequence number with `data_without_sequence_number`. `position_deletes` maps
    "data" (that file) or a data file path to deleted positions.
    `file_format` and `data_file_format` only label the files, `record_count` and
    `data_record_count` replace their record counts. PyIceberg cannot write delete
    files, so this uses its low-level writers.
    """
    import uuid

    from pyiceberg.avro.file import AvroOutputFile
    from pyiceberg.io.pyarrow import schema_to_pyarrow
    from pyiceberg.manifest import (
        DataFile,
        DataFileContent,
        FileFormat,
        ManifestContent,
        ManifestEntry,
        ManifestEntryStatus,
        ManifestWriterV2,
        write_manifest_list,
    )
    from pyiceberg.table.refs import SnapshotRefType
    from pyiceberg.table.snapshots import Operation, Snapshot, Summary
    from pyiceberg.table.update import AddSnapshotUpdate, SetSnapshotRefUpdate
    from pyiceberg.typedef import Record

    class DeleteManifestWriter(ManifestWriterV2):  # type: ignore[misc]
        def content(self) -> ManifestContent:
            return ManifestContent.DELETES

        def new_writer(self) -> Any:
            return AvroOutputFile[ManifestEntry](
                output_file=self._output_file,
                file_schema=self._with_partition(self.version),
                record_schema=self._with_partition(self.version),
                schema_name="manifest_entry",
                metadata=self._meta,
            )

        @property
        def _meta(self) -> dict[str, str]:
            return {**super()._meta, "content": "deletes"}

        def prepare_entry(self, entry: ManifestEntry) -> ManifestEntry:
            # An existing entry without sequence number violates the spec.
            if without_sequence_number:
                return entry
            return super().prepare_entry(entry)

    class DataManifestWriter(ManifestWriterV2):  # type: ignore[misc]
        def prepare_entry(self, entry: ManifestEntry) -> ManifestEntry:
            if data_without_sequence_number:
                return entry
            return super().prepare_entry(entry)

    spec = tbl.specs()[tbl.spec().spec_id if spec_id is None else spec_id]
    partition = Record() if partition is None else partition
    parent = tbl.current_snapshot()
    snapshot_id = uuid.uuid4().int >> 65
    sequence_number = tbl.metadata.last_sequence_number + 1

    def write(t: Any, name: str) -> tuple[str, int]:
        schema = schema_to_pyarrow(tbl.schema().select(*t.column_names))
        path = f"{tbl.location()}/data/{name}-{uuid.uuid4()}.parquet"
        return path, _write_parquet_file(tbl, path, t.cast(schema))

    def manifest(
        writer_cls: Any, files: list[Any], existing: bool = False, of_spec: Any = None
    ) -> Any:
        path = f"{tbl.location()}/metadata/{uuid.uuid4()}-m.avro"
        with writer_cls(
            spec=spec if of_spec is None else of_spec,
            schema=tbl.schema(),
            output_file=tbl.io.new_output(path),
            snapshot_id=snapshot_id,
            avro_compression="deflate",
        ) as writer:
            for file in files:
                writer.add_entry(
                    ManifestEntry.from_args(
                        status=ManifestEntryStatus.EXISTING
                        if existing
                        else ManifestEntryStatus.ADDED,
                        snapshot_id=snapshot_id,
                        data_file=file,
                    )
                )
        return writer.to_manifest_file()

    path, size = write(rows, "eq-delete")
    metrics: dict[str, Any] = {}
    if stats:
        from pyiceberg.conversions import to_bytes

        lower, upper, nulls, values = {}, {}, {}, {}
        for name in rows.column_names:
            field = tbl.schema().find_field(name)
            column = [v for v in rows[name].to_pylist() if v is not None]
            nulls[field.field_id] = rows.num_rows - len(column)
            values[field.field_id] = rows.num_rows
            if column:
                lower[field.field_id] = to_bytes(field.field_type, min(column))
                upper[field.field_id] = to_bytes(field.field_type, max(column))
        metrics = {
            "lower_bounds": lower,
            "upper_bounds": upper,
            "null_value_counts": nulls,
            "value_counts": values,
        }
    delete_file = DataFile.from_args(
        content=DataFileContent.EQUALITY_DELETES,
        equality_ids=equality_ids,
        file_path=path,
        file_format=FileFormat.PARQUET if file_format is None else file_format,
        partition=partition,
        record_count=rows.num_rows if record_count is None else record_count,
        file_size_in_bytes=size,
        **metrics,
    )
    delete_file.spec_id = spec.spec_id
    new_manifests = [
        manifest(DeleteManifestWriter, [delete_file], existing=without_sequence_number)
        for _ in range(manifests)
    ]

    if data is not None:
        data_path, data_size = write(data, "data")
        data_file = DataFile.from_args(
            content=DataFileContent.DATA,
            file_path=data_path,
            file_format=FileFormat.PARQUET
            if data_file_format is None
            else data_file_format,
            partition=partition if data_partition is None else data_partition,
            record_count=data.num_rows
            if data_record_count is None
            else data_record_count,
            file_size_in_bytes=data_size,
        )
        data_spec = spec if data_spec_id is None else tbl.specs()[data_spec_id]
        data_file.spec_id = data_spec.spec_id
        new_manifests.append(
            manifest(
                DataManifestWriter,
                [data_file],
                existing=data_without_sequence_number,
                of_spec=data_spec,
            )
        )

        position_files = []
        for target, positions in (position_deletes or {}).items():
            target = data_path if target == "data" else target
            pos_path, pos_size = _write_position_delete_rows(tbl, target, positions)
            pos_file = DataFile.from_args(
                content=DataFileContent.POSITION_DELETES,
                file_path=pos_path,
                file_format=FileFormat.PARQUET,
                partition=partition,
                record_count=len(positions),
                file_size_in_bytes=pos_size,
                lower_bounds={2147483546: target.encode()},
                upper_bounds={2147483546: target.encode()},
            )
            pos_file.spec_id = spec.spec_id
            position_files.append(pos_file)
        if position_files:
            new_manifests.append(manifest(DeleteManifestWriter, position_files))

    list_path = f"{tbl.location()}/metadata/snap-{snapshot_id}-{uuid.uuid4()}.avro"
    with write_manifest_list(
        format_version=2,
        output_file=tbl.io.new_output(list_path),
        snapshot_id=snapshot_id,
        parent_snapshot_id=None if parent is None else parent.snapshot_id,
        sequence_number=sequence_number,
        avro_compression="deflate",
    ) as list_writer:
        list_writer.add_manifests(
            [*new_manifests, *([] if parent is None else parent.manifests(tbl.io))]
        )

    snapshot = Snapshot.model_validate(
        {
            "snapshot-id": snapshot_id,
            "parent-snapshot-id": None if parent is None else parent.snapshot_id,
            "sequence-number": sequence_number,
            "manifest-list": list_path,
            "summary": Summary(
                Operation.OVERWRITE if data is not None else Operation.DELETE
            ),
            "schema-id": tbl.schema().schema_id,
        }
    )
    set_ref = SetSnapshotRefUpdate.model_validate(
        {"ref-name": "main", "type": SnapshotRefType.BRANCH, "snapshot-id": snapshot_id}
    )
    tbl.catalog.commit_table(
        tbl,
        requirements=(),
        updates=(AddSnapshotUpdate(snapshot=snapshot), set_ref),
    )
    return tbl.catalog.load_table(tbl.name())


def _write_position_delete_rows(
    tbl: Any, data_path: str, positions: list[int]
) -> tuple[str, int]:
    import uuid

    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            pa.field(
                "file_path",
                pa.string(),
                nullable=False,
                metadata={"PARQUET:field_id": "2147483546"},
            ),
            pa.field(
                "pos",
                pa.int64(),
                nullable=False,
                metadata={"PARQUET:field_id": "2147483545"},
            ),
        ]
    )
    path = f"{tbl.location()}/data/pos-delete-{uuid.uuid4()}.parquet"
    local = path.removeprefix("file://")
    pq.write_table(
        pa.table(
            {"file_path": [data_path] * len(positions), "pos": positions}, schema=schema
        ),
        local,
    )
    return path, Path(local).stat().st_size


def _equality_table(tmp_path: Path, **kwargs: Any) -> pyiceberg.table.Table:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
        **kwargs,
    )
    return tbl


def _keys(*values: int | None) -> Any:
    import pyarrow as pa

    return pa.table({"k": pa.array(values, pa.int64())})


# Tables with equality deletes, with their live rows: `name -> builder(tmp_path)`. Also
# planned by both planners and checked against the manifests in
# `test_iceberg_plugin.py`.
EQUALITY_FIXTURES: dict[str, Callable[[Path], tuple[Any, list[tuple[Any, ...]]]]] = {}


def _equality_fixture(f: Any) -> Any:
    EQUALITY_FIXTURES[f.__name__.removeprefix("_eq_")] = f
    return f


@_equality_fixture
def _eq_basic(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3, None], "v": ["a", "b", "c", "n"]}))
    tbl = _add_equality_deletes(tbl, _keys(2, None), [1])
    tbl = _add_equality_deletes(
        tbl, _keys(3), [1], data=pa.table({"k": [3], "v": ["d"]})
    )
    tbl.append(pa.table({"k": [4], "v": ["e"]}))
    return tbl, [(1, "a"), (3, "d"), (4, "e")]


@_equality_fixture
def _eq_scopes(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
    )
    tbl.append(pa.table({"k": [1, 2], "p": ["a", "a"]}))
    with tbl.update_spec() as update:
        update.add_identity("p")
    tbl.append(pa.table({"k": [1, 2, 3, 1, 2, 3], "p": ["a"] * 3 + ["b"] * 3}))
    # Partition `a` of spec 1, every partition (spec 0), and partition `b` on (k, p).
    tbl = _add_equality_deletes(tbl, _keys(1), [1], spec_id=1, partition=Record("a"))
    tbl = _add_equality_deletes(tbl, _keys(2), [1], spec_id=0)
    tbl = _add_equality_deletes(
        tbl,
        pa.table({"k": pa.array([3], pa.int64()), "p": ["b"]}),
        [2, 1],
        spec_id=1,
        partition=Record("b"),
    )
    return tbl, [(1, "a"), (3, "a"), (1, "b")]


@_equality_fixture
def _eq_two_specs(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(2, "p", StringType()),
            NestedField(3, "q", StringType()),
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    rows = {"p": ["a", "a"], "q": ["a", "a"]}
    tbl.append(pa.table({"k": [1, 2], **rows}))
    with tbl.update_spec() as update:
        update.remove_field("p")
        update.add_identity("q")
    tbl.append(pa.table({"k": [3, 4], **rows}))
    # Partition `a` of spec 1, not of spec 0: equal tuples of two specs.
    tbl = _add_equality_deletes(tbl, _keys(1, 3), [1], spec_id=1, partition=Record("a"))
    return tbl, [(1, "a", "a"), (2, "a", "a"), (4, "a", "a")]


@_equality_fixture
def _eq_dropped_key(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "id", LongType()))
    )
    tbl.append(pa.table({"id": pa.array([1, 2], pa.int64())}))
    with tbl.update_schema() as update:
        update.add_column("k", IntegerType())
    tbl.append(
        pa.table(
            {
                "id": pa.array([3, 4, 5], pa.int64()),
                "k": pa.array([10, 20, 30], pa.int32()),
            }
        )
    )
    # The key reads as null in the first file.
    tbl = _add_equality_deletes(
        tbl, pa.table({"k": pa.array([20, None], pa.int32())}), [2]
    )
    with tbl.update_schema() as update:
        update.update_column("k", LongType())
    tbl = _add_equality_deletes(tbl, pa.table({"k": pa.array([30], pa.int64())}), [2])
    with tbl.update_schema() as update:
        update.rename_column("k", "kk")
    with tbl.update_schema() as update:
        update.delete_column("kk")
    # A new column takes the dropped key's name.
    with tbl.update_schema() as update:
        update.add_column("kk", StringType())
    tbl.append(pa.table({"id": pa.array([6], pa.int64()), "kk": ["x"]}))
    return tbl, [(3, None), (6, "x")]


@_equality_fixture
def _eq_position_and_vector(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3, 4], "v": ["a", "b", "c", "d"]}))
    path = next(iter(tbl.scan().plan_files())).file.file_path
    tbl = _add_position_deletes(tbl, {path: [0]}, deletion_vectors=True)
    tbl = _add_equality_deletes(tbl, _keys(3), [1])
    # An upsert: the equality delete removes the old row, the position delete `new 1`.
    tbl = _add_equality_deletes(
        tbl,
        _keys(4),
        [1],
        data=pa.table({"k": [4, 4], "v": ["new 1", "new 2"]}),
        position_deletes={"data": [0]},
    )
    return tbl, [(2, "b"), (4, "new 2")]


@_equality_fixture
def _eq_void_spec(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
        properties={"format-version": "1"},
    )
    tbl.append(pa.table({"k": [1, 1, 2], "p": ["a", "b", "a"]}))
    # A v1 table keeps a removed partition field as `void`.
    with tbl.update_spec() as update:
        update.remove_field("p")
    with tbl.transaction() as tx:
        tx.upgrade_table_version(format_version=2)
    tbl.refresh()
    tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(None))
    return tbl, [(2, "a")]


@_equality_fixture
def _eq_zero_records(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.manifest import FileFormat

    tbl = _equality_table(tmp_path)
    # Neither planner plans a data file without records, nor checks an equality delete
    # without records (here also without sequence number).
    tbl = _add_equality_deletes(
        tbl,
        _keys(),
        [1],
        data=pa.table({"k": pa.array([], pa.int64()), "v": pa.array([], pa.string())}),
        without_sequence_number=True,
    )
    # Applies only to the file without records, so its format is not refused.
    tbl = _add_equality_deletes(tbl, _keys(1), [1], file_format=FileFormat.AVRO)
    tbl.append(pa.table({"k": [1, 2], "v": ["a", "b"]}))
    return tbl, [(1, "a"), (2, "b")]


@_equality_fixture
def _eq_unknown_counts(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3], "v": ["a", "b", "c"]}))
    # Some writers record -1 for an unknown count.
    tbl = _add_equality_deletes(
        tbl,
        _keys(2),
        [1],
        record_count=-1,
        data=pa.table({"k": [4, 5], "v": ["d", "e"]}),
        data_record_count=-1,
    )
    tbl = _add_equality_deletes(tbl, _keys(5), [1])
    return tbl, [(1, "a"), (3, "c"), (4, "d")]


@_equality_fixture
def _eq_rewritten_manifests(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa

    from polars.io.iceberg._maintenance import rewrite_manifests

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2], "v": ["a", "b"]}))
    tbl.append(pa.table({"k": [3, 4], "v": ["c", "d"]}))
    tbl = _add_equality_deletes(tbl, _keys(1, 3), [1])
    # The rewritten entries keep sequence numbers 1 and 2 in a manifest of sequence 4.
    assert rewrite_manifests(tbl)[0] == 2
    tbl.refresh()
    tbl = _add_equality_deletes(tbl, _keys(2), [1])
    return tbl, [(4, "d")]


@_equality_fixture
def _eq_transforms(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(2, "v", StringType()),
            NestedField(3, "n", IntegerType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(3, 1000, BucketTransform(4), "n_bucket")
        ),
    )
    bucket = BucketTransform(4).transform(IntegerType())
    rows = [(1, "a1", 1), (2, "b1", 2), (3, "a2", 3), (4, "b2", 4)]
    tbl.append(
        pa.table(
            {
                "k": [r[0] for r in rows],
                "v": [r[1] for r in rows],
                "n": pa.array([r[2] for r in rows], pa.int32()),
            }
        )
    )
    tbl = _add_equality_deletes(
        tbl, _keys(1, 2, 3, 4), [1], partition=Record(bucket(1))
    )
    with tbl.update_spec() as update:
        update.add_field("v", TruncateTransform(1), "v_trunc")
    tbl.append(
        pa.table({"k": [5, 6], "v": ["a3", "b3"], "n": pa.array([5, 5], pa.int32())})
    )
    tbl = _add_equality_deletes(tbl, _keys(5, 6), [1], partition=Record(bucket(5), "a"))
    live = [r for r in rows if bucket(r[2]) != bucket(1)]
    return tbl, [*live, (6, "b3", 5)]


@_equality_fixture
def _eq_decimal_partition(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "d", DecimalType(9, 2))
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "d")),
    )
    tbl.append(
        pa.table(
            {"k": [1, 2], "d": pa.array([D("1.00"), D("2.00")], pa.decimal128(9, 2))}
        )
    )
    # Partition values of the wider type take more bytes.
    with tbl.update_schema() as update:
        update.update_column("d", DecimalType(10, 2))
    tbl = _add_equality_deletes(tbl, _keys(1, 2), [1], partition=Record(D("1.00")))
    return tbl, [(2, D("2.00"))]


@_equality_fixture
def _eq_key_types(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
    )
    tbl.append(pa.table({"k": [1, 2], "v": ["a", "b"]}))
    md_path = Path(tbl.metadata_location.removeprefix("file:").removeprefix("//"))
    md = json.loads(md_path.read_text())
    md["schemas"][-1]["fields"] += [
        {"id": 3, "name": "u", "required": False, "type": "uuid", "initial-default": "00000000-0000-0000-0000-000000000001"},
        {"id": 4, "name": "f", "required": False, "type": "fixed[2]", "initial-default": "4142"},
        {"id": 5, "name": "t", "required": False, "type": "time", "initial-default": "11:30:00"},
        {"id": 6, "name": "d", "required": False, "type": "decimal(9, 2)", "initial-default": "1.50"},
        {"id": 7, "name": "ts", "required": False, "type": "timestamp", "initial-default": "2025-01-01T00:00:00"},
    ]  # fmt: skip
    md["last-column-id"] = 7
    # Spec 1: identity(d). Files of spec 0 take the initial-default of `d`.
    md["partition-specs"].append(
        {
            "spec-id": 1,
            "fields": [
                {"source-id": 6, "field-id": 1000, "name": "d", "transform": "identity"}
            ],
        }
    )
    md["default-spec-id"] = 1
    md["last-partition-id"] = 1000
    md_path.write_text(json.dumps(md))
    tbl = catalog.load_table(tbl.name())

    u = uuid.UUID(int=1).bytes
    defaults = (u, b"AB", time(11, 30), D("1.50"), datetime(2025, 1, 1))

    def key(k: int, d: D | None) -> Any:
        return pa.table(
            {
                "k": pa.array([k], pa.int64()),
                "u": pa.array([u], pa.binary(16)),
                "f": pa.array([b"AB"], pa.binary(2)),
                "t": pa.array([time(11, 30)], pa.time64("us")),
                "d": pa.array([d], pa.decimal128(9, 2)),
                "ts": pa.array([datetime(2025, 1, 1)], pa.timestamp("us")),
            }
        )

    ids = [1, 3, 4, 5, 6, 7]
    # Every key but `k` takes its initial-default in the first file.
    tbl = _add_equality_deletes(tbl, key(1, D("1.50")), ids, spec_id=0)
    # Files of partitions d = 2.50 and d = null, without the columns `u` to `ts`.
    no_keys = {"k": pa.array([5, 6], pa.int64()), "v": ["e", "f"]}
    tbl = _add_equality_deletes(
        tbl,
        key(99, D("2.50")),
        ids,
        partition=Record(D("2.50")),
        data=pa.table(no_keys),
    )
    no_keys = {"k": pa.array([7, 8], pa.int64()), "v": ["g", "h"]}
    tbl = _add_equality_deletes(
        tbl, key(99, None), ids, partition=Record(None), data=pa.table(no_keys)
    )
    tbl = _add_equality_deletes(
        tbl, key(5, D("2.50")), ids, partition=Record(D("2.50"))
    )
    # A null partition value is not replaced by the initial-default.
    tbl = _add_equality_deletes(tbl, key(7, D("1.50")), ids, spec_id=0)
    tbl = _add_equality_deletes(tbl, key(8, None), ids, partition=Record(None))
    u_, f, t, d, ts = defaults
    return tbl, [
        (2, "b", u_, f, t, d, ts),
        (6, "f", u_, f, t, D("2.50"), ts),
        (7, "g", u_, f, t, None, ts),
    ]


@_equality_fixture
def _eq_name_mapping(tmp_path: Path) -> tuple[Any, list[tuple[Any, ...]]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = _equality_table(tmp_path)
    # A file without field IDs, read with the table's name mapping.
    path = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"k": pa.array([1, 2], pa.int64()), "v": ["a", "b"]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    tbl = _add_equality_deletes(tbl, _keys(1), [1])
    return tbl, [(2, "b")]


@pytest.mark.write_disk
@pytest.mark.parametrize("name", sorted(EQUALITY_FIXTURES))
def test_scan_iceberg_equality_deletes_fixtures(tmp_path: Path, name: str) -> None:
    tbl, expect = EQUALITY_FIXTURES[name](tmp_path)

    q = pl.scan_iceberg(tbl)
    out = q.collect()
    assert sorted(out.rows(), key=repr) == sorted(expect, key=repr)
    assert q.select(pl.len()).collect().item() == len(expect)
    # Slices and row indices follow the order of a full read.
    assert_frame_equal(q.head(2).collect(), out.head(2))
    assert_frame_equal(q.tail(2).collect(), out.tail(2))
    assert_frame_equal(q.with_row_index().collect(), out.with_row_index())


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3, None], "v": ["a", "b", "c", "n"]}))
    tbl = _add_equality_deletes(tbl, _keys(2, None), [1])
    after_first_delete = tbl.metadata.current_snapshot_id
    # Same snapshot: the delete applies to older data only.
    tbl = _add_equality_deletes(
        tbl, _keys(3), [1], data=pa.table({"k": [3], "v": ["same commit"]})
    )

    q = pl.scan_iceberg(tbl)
    expect = pl.DataFrame({"k": [1, 3], "v": ["a", "same commit"]})
    assert_frame_equal(q.collect().sort("k"), expect)
    assert q.select(pl.len()).collect().item() == 2
    assert sorted(q.select("v").collect()["v"]) == ["a", "same commit"]
    assert_frame_equal(q.filter(pl.col("v") != "x").collect().sort("k"), expect)
    assert_frame_equal(
        pl.scan_iceberg(tbl, snapshot_id=after_first_delete).collect().sort("k"),
        pl.DataFrame({"k": [1, 3], "v": ["a", "c"]}),
    )


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_scopes(tmp_path: Path) -> None:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
    )
    tbl.append(pa.table({"k": [1, 2], "p": ["a", "a"]}))
    with tbl.update_spec() as update:
        update.add_identity("p")
    tbl.append(pa.table({"k": [1, 2, 3, 1, 2, 3], "p": ["a"] * 3 + ["b"] * 3}))

    # Partition `a` of spec 1 only: not the spec 0 file, not partition `b`.
    tbl = _add_equality_deletes(tbl, _keys(1), [1], spec_id=1, partition=Record("a"))
    # Spec 0 is unpartitioned: every partition.
    tbl = _add_equality_deletes(tbl, _keys(2), [1], spec_id=0)

    q = pl.scan_iceberg(tbl)
    assert sorted(q.collect().rows()) == [(1, "a"), (1, "b"), (3, "a"), (3, "b")]
    # Both deletes apply under a partition filter.
    assert sorted(q.filter(pl.col("p") == "a").collect().rows()) == [
        (1, "a"),
        (3, "a"),
    ]
    assert sorted(q.filter(pl.col("p") == "b").collect().rows()) == [
        (1, "b"),
        (3, "b"),
    ]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_key_schema_evolution(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "id", LongType()))
    )
    tbl.append(pa.table({"id": pa.array([1, 2], pa.int64())}))
    with tbl.update_schema() as update:
        update.add_column("k", IntegerType())
    tbl.append(
        pa.table(
            {
                "id": pa.array([3, 4, 5], pa.int64()),
                "k": pa.array([10, 20, 30], pa.int32()),
            }
        )
    )
    # The key reads as null in the older file.
    tbl = _add_equality_deletes(
        tbl, pa.table({"k": pa.array([20, None], pa.int32())}), [2]
    )
    with tbl.update_schema() as update:
        update.update_column("k", LongType())
    with tbl.update_schema() as update:
        update.rename_column("k", "kk")
    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == [(3, 10), (5, 30)]
    with tbl.update_schema() as update:
        update.delete_column("kk")

    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == [(3,), (5,)]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_key_date_to_timestamp(tmp_path: Path) -> None:
    import datetime

    import pyarrow as pa
    from pyiceberg.table.update import AddSchemaUpdate, SetCurrentSchemaUpdate
    from pyiceberg.types import TimestampNanoType

    from polars.io.iceberg._planning import _widest_type

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "k", DateType())
        ),
    )
    # Iceberg v3 promotes `date` to `timestamp`; PyIceberg's schema update cannot.
    timestamp_schema = IcebergSchema(
        NestedField(1, "id", LongType()),
        NestedField(2, "k", TimestampType()),
        schema_id=1,
    )
    tbl.catalog.commit_table(
        tbl,
        requirements=(),
        updates=(
            AddSchemaUpdate(schema=timestamp_schema),
            SetCurrentSchemaUpdate(),
        ),
    )
    tbl = tbl.catalog.load_table(tbl.name())
    k = pa.array([datetime.datetime(2025, 1, 1), datetime.datetime(2025, 1, 2)])
    tbl.append(pa.table({"id": pa.array([1, 2], pa.int64()), "k": k}))
    tbl = _add_equality_deletes(tbl, pa.table({"k": k[:1]}), [2])
    # The dropped key takes the widest type it had.
    with tbl.update_schema() as update:
        update.delete_column("k")

    assert pl.scan_iceberg(tbl).collect().rows() == [(2,)]
    assert _widest_type(2, [DateType(), TimestampNanoType()]) == TimestampNanoType()


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_upsert_in_one_commit(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [5, 6], "v": ["old", "x"]}))
    # The equality delete removes the old row, the position delete `new 1`.
    tbl = _add_equality_deletes(
        tbl,
        _keys(5),
        [1],
        data=pa.table({"k": [5, 5], "v": ["new 1", "new 2"]}),
        position_deletes={"data": [0]},
    )

    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == [(5, "new 2"), (6, "x")]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_with_deletion_vector(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3, 4], "v": ["a", "b", "c", "d"]}))
    path = next(iter(tbl.scan().plan_files())).file.file_path
    tbl = _add_position_deletes(tbl, {path: [0]}, deletion_vectors=True)
    tbl = _add_equality_deletes(tbl, _keys(3), [1])

    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == [(2, "b"), (4, "d")]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_aggregates(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 1, 2, 3, None], "v": ["a", "a", "b", "c", None]}))
    # The minimum (two rows), the maximum and the null row.
    tbl = _add_equality_deletes(tbl, _keys(1, 3, None), [1])

    q = pl.scan_iceberg(tbl).select(
        pl.len(),
        pl.col("k").min().alias("min"),
        pl.col("k").max().alias("max"),
        pl.col("v").null_count(),
    )
    assert q.collect().row(0) == (1, 2, 2, 0)
    q = pl.scan_iceberg(tbl, fast_deletion_count=True)
    assert q.select(pl.len()).collect().item() == 1


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_key_in_several_files(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3], "v": ["a", "b", "c"]}))
    # Only the last delete of key 1 is newer than its last version, in any read order.
    for version in ("a2", "a3"):
        tbl = _add_equality_deletes(tbl, _keys(1), [1])
        pl.LazyFrame({"k": [1], "v": [version]}).sink_iceberg(tbl, mode="append")
        tbl.refresh()
    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == [
        (1, "a3"),
        (2, "b"),
        (3, "c"),
    ]
    for k in range(10, 15):
        tbl = _add_equality_deletes(tbl, _keys(k), [1])
    tbl = _add_equality_deletes(tbl, _keys(1, 2), [1])

    assert pl.scan_iceberg(tbl).collect().rows() == [(3, "c")]


@pytest.mark.write_disk
def test_scan_iceberg_incremental_scan_with_equality_deletes(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1], "v": ["a"]}))
    start = tbl.metadata.current_snapshot_id
    tbl.append(pa.table({"k": [2], "v": ["b"]}))
    tbl = _add_equality_deletes(tbl, _keys(2), [1])

    # Deletes are not applied to appended rows.
    rows = pl.scan_iceberg(tbl, from_snapshot_id_exclusive=start).collect().rows()
    assert rows == [(2, "b")]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("case", "expect"),
    [
        ("float_key", "key 'd' of type double"),
        ("nested_key", "not a top-level column"),
        ("other_file_format", "format AVRO"),
        # The ORC data file makes the scan fall back to the PyIceberg reader.
        ("reader_fallback", "PyIceberg reader"),
        # An existing entry without sequence number violates the spec.
        ("without_sequence_number", "no data sequence number"),
        ("nan_partition", "floating-point value"),
        ("nested_float_partition", "floating-point value"),
        # Not refused: the delete applies once.
        ("listed_twice", [(2, "b")]),
    ],
)
def test_scan_iceberg_equality_deletes_refused(
    tmp_path: Path, case: str, expect: str | list[tuple[Any, ...]]
) -> None:
    import pyarrow as pa
    from pyiceberg.manifest import FileFormat
    from pyiceberg.typedef import Record

    if case == "float_key":
        tbl, _ = new_iceberg_table(
            tmp_path, schema=IcebergSchema(NestedField(1, "d", DoubleType()))
        )
        tbl.append(pa.table({"d": [1.0]}))
        tbl = _add_equality_deletes(tbl, pa.table({"d": [1.0]}), [1])
    elif case == "nested_key":
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "s", StructType(NestedField(2, "a", LongType())))
            ),
        )
        tbl.append(pa.table({"s": [{"a": 1}]}))
        tbl = _add_equality_deletes(tbl, pa.table({"s": [{"a": 1}]}), [2])
    elif case == "nan_partition":
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "k", LongType()), NestedField(2, "p", DoubleType())
            ),
            partition_spec=PartitionSpec(
                PartitionField(2, 1000, IdentityTransform(), "p")
            ),
        )
        tbl.append(pa.table({"k": [0], "p": [1.0]}))
        # PyIceberg cannot append NaN partition values: a NaN file with a no-op delete.
        tbl = _add_equality_deletes(
            tbl,
            _keys(99),
            [1],
            partition=Record(float("nan")),
            data=pa.table({"k": [1], "p": [float("nan")]}),
        )
        # Another NaN object than the data file's partition value.
        tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(float("nan")))
    elif case == "nested_float_partition":
        tbl, _ = new_iceberg_table(
            tmp_path,
            schema=IcebergSchema(
                NestedField(1, "k", LongType()),
                NestedField(2, "s", StructType(NestedField(3, "d", DoubleType()))),
            ),
            partition_spec=PartitionSpec(
                PartitionField(3, 1000, IdentityTransform(), "d")
            ),
        )
        tbl.append(pa.table({"k": [1], "s": [{"d": 1.0}]}))
        tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(1.0))
    else:
        tbl = _equality_table(tmp_path)
        tbl.append(pa.table({"k": [1, 2], "v": ["a", "b"]}))
        kwargs: dict[str, Any] = {
            "other_file_format": {"file_format": FileFormat.AVRO},
            "reader_fallback": {
                "data": pa.table({"k": [3], "v": ["c"]}),
                "data_file_format": FileFormat.ORC,
            },
            "without_sequence_number": {"without_sequence_number": True},
            "listed_twice": {"manifests": 2},
        }[case]
        tbl = _add_equality_deletes(tbl, _keys(1), [1], **kwargs)

    if isinstance(expect, str):
        with pytest.raises(NotImplementedError, match=expect):
            pl.scan_iceberg(tbl).collect()
    else:
        assert pl.scan_iceberg(tbl).collect().rows() == expect


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_filter_on_other_column(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2], "v": ["a", "b"]}))
    # The delete file's `v` statistics say nothing about the rows deleted by `k`.
    tbl = _add_equality_deletes(
        tbl, pa.table({"k": [1], "v": pa.array([None], pa.string())}), [1], stats=True
    )

    assert pl.scan_iceberg(tbl).filter(pl.col("v") == "a").collect().is_empty()
    q = pl.scan_iceberg(tbl, reader_override="pyiceberg")
    for query in [q, q.filter(pl.col("v") == "a")]:
        with pytest.raises(NotImplementedError, match="PyIceberg reader cannot apply"):
            query.collect()
    # The PyIceberg reader is refused only if a delete applies to a scanned file.
    tbl.append(pa.table({"k": [10], "v": ["c"]}))
    q = pl.scan_iceberg(tbl, reader_override="pyiceberg")
    assert q.filter(pl.col("k") == 10).collect().rows() == [(10, "c")]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_void_spec(tmp_path: Path) -> None:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
        properties={"format-version": "1"},
    )
    tbl.append(pa.table({"k": [1, 1], "p": ["a", "b"]}))
    # A v1 table keeps a removed partition field as `void`.
    with tbl.update_spec() as update:
        update.remove_field("p")
    with tbl.transaction() as tx:
        tx.upgrade_table_version(format_version=2)
    tbl.refresh()
    fields = tbl.spec().fields
    assert fields
    assert all(isinstance(f.transform, VoidTransform) for f in fields)
    # Deletes of an all-void spec apply to every partition.
    tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(None))

    assert pl.scan_iceberg(tbl).collect().is_empty()
    assert pl.scan_iceberg(tbl).filter(pl.col("p") == "b").collect().is_empty()


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_older_than_scanned_files(tmp_path: Path) -> None:
    import pyarrow as pa
    from pyiceberg.manifest import FileFormat

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1], "v": ["a"]}))
    # The AVRO delete applies only to the pruned old file, so it is not refused.
    tbl = _add_equality_deletes(tbl, _keys(1), [1], file_format=FileFormat.AVRO)
    tbl.append(pa.table({"k": [10, 11], "v": ["b", "c"]}))
    tbl = _add_equality_deletes(tbl, _keys(11), [1])

    out = pl.scan_iceberg(tbl).filter(pl.col("k") >= 10).collect()
    assert out.rows() == [(10, "b")]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_float_partitions(tmp_path: Path) -> None:
    import pyarrow as pa
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", DoubleType())
        ),
    )
    with tbl.update_spec() as update:
        update.add_identity("p")
    tbl.append(pa.table({"k": [1, 2], "p": [0.5, 1.5]}))
    # Spec 0 is unpartitioned: a global delete.
    tbl = _add_equality_deletes(tbl, _keys(1), [1], spec_id=0)
    assert pl.scan_iceberg(tbl).collect().rows() == [(2, 1.5)]

    # A delete of one double partition: refused.
    tbl = _add_equality_deletes(tbl, _keys(2), [1], spec_id=1, partition=Record(1.5))
    with pytest.raises(NotImplementedError, match="floating-point value"):
        pl.scan_iceberg(tbl).collect()


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_double_partition_filter(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", DoubleType())
        ),
    )
    with tbl.update_spec() as update:
        update.add_identity("p")
    tbl.append(pa.table({"k": [1, 2], "p": [0.1, 0.1]}))
    # Spec 0 is unpartitioned: a global delete. PyIceberg's planning prunes it by
    # its `p` statistics.
    deletes = pa.table({"k": [1], "p": pa.array([None], pa.float64())})
    tbl = _add_equality_deletes(tbl, deletes, [1], spec_id=0, stats=True)

    assert pl.scan_iceberg(tbl).collect().rows() == [(2, 0.1)]
    native = pl.scan_iceberg(tbl).filter(pl.col("p") == 0.1)
    reader = pl.scan_iceberg(tbl, reader_override="pyiceberg").filter(
        pl.col("p") == 0.1
    )
    from polars.io.iceberg._maintenance import _pyiceberg_rounds_doubles

    if _pyiceberg_rounds_doubles():
        # PyIceberg reads the double partition value 0.1 as float32.
        for q in (native, reader):
            with pytest.raises(NotImplementedError, match="reads double partition"):
                q.collect()
    else:
        assert native.collect().rows() == [(2, 0.1)]
        with pytest.raises(NotImplementedError, match="PyIceberg reader cannot apply"):
            reader.collect()


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("predicate", "expect"),
    [
        (pl.col("v") == "c", [(1, "a"), (4, "d")]),
        # Every live row matches.
        (pl.col("v") != "b", []),
    ],
)
def test_dml_iceberg_equality_deletes_delete(
    tmp_path: Path, predicate: pl.Expr, expect: list[tuple[Any, ...]]
) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3, 4], "v": ["a", "b", "c", "d"]}))
    tbl = _add_equality_deletes(tbl, _keys(2), [1])

    # The rewrite keeps key 2 deleted.
    pl.delete_iceberg(tbl, predicate)
    tbl.refresh()
    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == expect


@pytest.mark.write_disk
def test_dml_iceberg_equality_deletes_concurrent_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3], "v": ["a", "b", "c"]}))
    commit_table = tbl.catalog.commit_table

    def delete_meanwhile(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(tbl.catalog, "commit_table", commit_table)
        # Another writer deletes key 1 before Polars commits its rewrite.
        _add_equality_deletes(
            tbl.catalog.load_table(tbl.name()), _keys(1), [1], stats=True
        )
        return commit_table(*args, **kwargs)

    monkeypatch.setattr(tbl.catalog, "commit_table", delete_meanwhile)
    with pytest.raises(
        pyiceberg.exceptions.ValidationException, match="another writer deleted rows"
    ):
        pl.delete_iceberg(tbl, pl.col("k") == 3)

    tbl = tbl.catalog.load_table(tbl.name())
    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == [(2, "b"), (3, "c")]


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_one_pass_and_two_passes(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    tbl.append(pa.table({"k": [1, 2, 3, None], "v": ["a", "b", "c", "n"]}))
    tbl.append(pa.table({"k": [4, 5], "v": ["d", "e"]}))
    tbl = _add_equality_deletes(tbl, _keys(2, None, 5), [1])
    # The key is renamed, and a new column takes its old name.
    with tbl.update_schema() as update:
        update.rename_column("k", "key")
    with tbl.update_schema() as update:
        update.add_column("k", StringType())
    tbl.append(pa.table({"key": [2, 6], "v": ["b2", "f"], "k": ["x", "y"]}))

    q = pl.scan_iceberg(tbl)
    assert sorted(q.select("key", "v").collect().rows()) == [
        (1, "a"),
        (2, "b2"),
        (3, "c"),
        (4, "d"),
        (6, "f"),
    ]
    # A slice in the scan makes every file use two passes.
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda q: q,
        lambda q: q.select("v", "k"),
        lambda q: q.select(pl.len()),
        lambda q: q.filter(pl.col("key") > 1).select("v"),
        lambda q: q.filter(pl.col("k").is_null()).select("v"),
    ]
    for query in queries:
        assert_frame_equal(
            query(q).collect(),
            query(q.head(10**9)).collect(),
            check_row_order=False,
        )


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_struct_field_selection(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(
                2,
                "s",
                StructType(
                    NestedField(3, "x", LongType()), NestedField(4, "y", StringType())
                ),
            ),
        ),
    )
    tbl.append(
        pa.table({"k": [1, 2, 3], "s": [{"x": x, "y": str(x)} for x in [10, 20, 30]]})
    )
    tbl = _add_equality_deletes(tbl, _keys(2), [1])

    # Only `x` of `s` is read, plus the key for the probe.
    def query(q: pl.LazyFrame) -> pl.LazyFrame:
        return q.select(pl.col("s").struct.field("x"))

    expect = pl.DataFrame({"x": [10, 30]})
    assert_frame_equal(query(pl.scan_iceberg(tbl)).collect(), expect)
    assert_frame_equal(query(pl.scan_iceberg(tbl).head(10**9)).collect(), expect)


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_filter_in_reader(tmp_path: Path) -> None:
    import pyarrow as pa

    tbl = _equality_table(tmp_path)
    # Deleted rows hold a `v` that does not cast to an integer, and the greatest keys.
    tbl.append(pa.table({"k": [1, 2, 3], "v": ["1", "bad", "3"]}))
    tbl.append(pa.table({"k": [4, 5, 6], "v": ["4", "bad", "bad"]}))
    tbl = _add_equality_deletes(tbl, _keys(2, 5, 6), [1])

    q = pl.scan_iceberg(tbl)
    live = pl.LazyFrame({"k": [1, 3, 4], "v": ["1", "3", "4"]})
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda q: q.filter(pl.col("k") > 1).select("v"),
        lambda q: q.filter(pl.col("k").is_in([2, 3])).select(pl.len()),
        lambda q: q.filter((pl.col("v").cast(pl.Int64) > 3) | (pl.col("k") == 1)),
        lambda q: q.sort("k", descending=True).head(2),
        lambda q: q.filter(pl.col("k") >= 4).head(1),
    ]
    for query in queries:
        expect = query(live).collect()
        assert_frame_equal(query(q).collect(), expect, check_row_order=False)
        assert_frame_equal(
            query(q.head(10**9)).collect(), expect, check_row_order=False
        )


@pytest.mark.write_disk
def test_scan_iceberg_equality_deletes_join_runtime_filter(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import pyarrow as pa

    # The scans here are far smaller than the probe sides worth filtering by default.
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    tbl = _equality_table(tmp_path)
    for i in range(2):
        ks = range(100 * i, 100 * i + 100)
        tbl.append(pa.table({"k": pa.array(ks, pa.int64()), "v": [str(k) for k in ks]}))
    tbl = _add_equality_deletes(tbl, _keys(150, 160), [1])

    def query(q: pl.LazyFrame) -> pl.LazyFrame:
        return q.join(small_build_side(150, 160, 170, key="k"), on="k")

    q = pl.scan_iceberg(tbl)
    assert 'col("k").dynamic_predicate()' in query(q).explain(engine="streaming")

    expect = pl.DataFrame({"k": [170], "v": ["170"], "e": [2]})
    assert_frame_equal(query(q).collect(engine="streaming"), expect)
    assert_frame_equal(query(q.head(10**9)).collect(), expect)


@pytest.mark.write_disk
def test_scan_iceberg_row_lineage(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> None:
    from pyiceberg.avro.file import AvroFile, AvroOutputFile
    from pyiceberg.manifest import MANIFEST_LIST_FILE_SCHEMAS, ManifestFile

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "id", LongType()))
    )
    tbl.append(pa.table({"id": [10, 20, 30]}))
    available = _lineage_plugin(plmonkeypatch)
    with pytest.raises(ValueError, match="requires an Iceberg v3"):
        pl.scan_iceberg(tbl, row_lineage=True).collect()

    # A v2 data file without stored lineage, in a manifest with a first row ID.
    md_path = Path(tbl.metadata_location.removeprefix("file:").removeprefix("//"))
    metadata = json.loads(md_path.read_text())
    metadata["format-version"] = 3
    metadata["next-row-id"] = 103
    snapshot = metadata["snapshots"][-1]
    snapshot.update({"first-row-id": 100, "added-rows": 3})
    list_path = str(tmp_path / "v3-list.avro")
    list_schema = MANIFEST_LIST_FILE_SCHEMAS[3]
    first_id_idx = next(
        i for i, f in enumerate(list_schema.fields) if f.field_id == 520
    )
    with (
        AvroFile[ManifestFile](
            tbl.io.new_input(snapshot["manifest-list"]),
            list_schema,
            read_types={-1: ManifestFile},
        ) as reader,
        AvroOutputFile[ManifestFile](
            tbl.io.new_output(list_path),
            list_schema,
            "manifest_file",
            record_schema=list_schema,
            metadata={
                "format-version": "3",
                "snapshot-id": str(snapshot["snapshot-id"]),
                "sequence-number": "1",
            },
        ) as writer,
    ):
        for manifest in reader:
            manifest[first_id_idx] = 100
            writer.write_block([manifest])
    snapshot["manifest-list"] = list_path
    location = tmp_path / "v3.metadata.json"
    location.write_text(json.dumps(metadata))
    if not available:
        with pytest.raises(NotImplementedError, match=r"iceberg\.v2"):
            pl.scan_iceberg(str(location), row_lineage=True).collect()
        return
    q = pl.scan_iceberg(str(location), row_lineage=True)
    expect = pl.DataFrame(
        {
            "id": [10, 20, 30],
            "_row_id": [100, 101, 102],
            "_last_updated_sequence_number": [1, 1, 1],
        }
    )
    assert_frame_equal(q.collect(), expect)
    assert q.filter(pl.col("_row_id") == 101).select("id").collect().item() == 20
    assert q.select(
        "_last_updated_sequence_number"
    ).collect().to_series().to_list() == [1, 1, 1]
    assert pl.scan_iceberg(str(location)).collect_schema().names() == ["id"]


def _lineage_table(
    tmp_path: Path,
    files: dict[str, list[int]],
    manifests: dict[str, tuple[int, list[tuple[str, str, int | None, int | None]]]],
    snapshots: list[tuple[str, list[tuple[str, int | None]]]],
    partitions: dict[str, int] | None = None,
) -> str:
    """Write a v3 table with one Int64 column `v`, and return its metadata path.

    `manifests`: name -> (adding snapshot, entries of (status, data file, data
    sequence number, stored first row ID)). `snapshots`: (operation, manifests of
    its list with their first row ID), with IDs and sequence numbers 1, 2, ...
    `partitions`: manifest name -> value of the identity partition column `p` of its
    entries. Given, the table has a second Int64 column `p`, not in the files.
    """
    from pyiceberg.avro.file import AvroOutputFile
    from pyiceberg.io.pyarrow import PyArrowFileIO
    from pyiceberg.manifest import (
        MANIFEST_ENTRY_SCHEMAS,
        MANIFEST_LIST_FILE_SCHEMAS,
        DataFile,
        DataFileContent,
        FileFormat,
        ManifestContent,
        ManifestEntry,
        ManifestEntryStatus,
        ManifestFile,
        data_file_with_partition,
        manifest_entry_schema_with_data_file,
    )
    from pyiceberg.table.metadata import new_table_metadata
    from pyiceberg.table.snapshots import Operation, Snapshot, Summary
    from pyiceberg.typedef import Record

    file_io = PyArrowFileIO()
    schema = IcebergSchema(NestedField(1, "v", LongType()))
    spec = PartitionSpec()
    entry_schema = MANIFEST_ENTRY_SCHEMAS[3]
    if partitions is not None:
        schema = IcebergSchema(*schema.fields, NestedField(2, "p", LongType()))
        spec = PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p"))
        entry_schema = manifest_entry_schema_with_data_file(
            3, data_file_with_partition(spec.partition_type(schema), 3)
        )

    def write(path: str, schema: Any, name: str, records: list[Any]) -> None:
        with AvroOutputFile[Any](file_io.new_output(path), schema, name) as writer:
            writer.write_block(records)

    field = pa.field("v", pa.int64(), metadata={"PARQUET:field_id": "1"})
    paths = {name: str(tmp_path / f"{name}.parquet") for name in files}
    for name, values in files.items():
        data = pa.table([pa.array(values, pa.int64())], schema=pa.schema([field]))
        pq.write_table(data, paths[name])
    written: dict[str, dict[str, Any]] = {}
    for name, (added_by, entries) in manifests.items():
        path = str(tmp_path / f"{name}.avro")
        records = [
            ManifestEntry.from_args(
                _table_format_version=3,
                status=ManifestEntryStatus[status],
                snapshot_id=seq or added_by,
                sequence_number=seq,
                file_sequence_number=seq,
                data_file=DataFile.from_args(
                    _table_format_version=3,
                    content=DataFileContent.DATA,
                    file_path=paths[file],
                    file_format=FileFormat.PARQUET,
                    partition=Record()
                    if partitions is None
                    else Record(partitions[name]),
                    record_count=len(files[file]),
                    file_size_in_bytes=Path(paths[file]).stat().st_size,
                    first_row_id=first_row_id,
                ),
            )
            for status, file, seq, first_row_id in entries
        ]
        write(path, entry_schema, "manifest_entry", records)
        counts = {
            s: [len(files[e[1]]) for e in entries if e[0] == s]
            for s in ("ADDED", "EXISTING", "DELETED")
        }
        written[name] = {
            "manifest_path": path,
            "manifest_length": Path(path).stat().st_size,
            "partition_spec_id": 0,
            "content": ManifestContent.DATA,
            "sequence_number": added_by,
            "min_sequence_number": added_by,
            "added_snapshot_id": added_by,
            "added_files_count": len(counts["ADDED"]),
            "existing_files_count": len(counts["EXISTING"]),
            "deleted_files_count": len(counts["DELETED"]),
            "added_rows_count": sum(counts["ADDED"]),
            "existing_rows_count": sum(counts["EXISTING"]),
            "deleted_rows_count": sum(counts["DELETED"]),
        }
    snapshot_list = []
    for i, (operation, listed) in enumerate(snapshots, 1):
        path = str(tmp_path / f"list-{i}.avro")
        write(
            path,
            MANIFEST_LIST_FILE_SCHEMAS[3],
            "manifest_file",
            [
                ManifestFile.from_args(
                    _table_format_version=3, **written[m], first_row_id=first_row_id
                )
                for m, first_row_id in listed
            ],
        )
        with_ids = [(m, r) for m, r in listed if r is not None]
        snapshot_list.append(
            Snapshot.model_validate(
                {
                    "snapshot-id": i,
                    "parent-snapshot-id": i - 1 if i > 1 else None,
                    "sequence-number": i,
                    "timestamp-ms": i,
                    "manifest-list": path,
                    "summary": Summary(operation=Operation(operation)),
                    "first-row-id": min((r for _, r in with_ids), default=None),
                    "added-rows": sum(
                        written[m]["added_rows_count"]
                        + written[m]["existing_rows_count"]
                        for m, _ in with_ids
                    )
                    if with_ids
                    else None,
                    "schema-id": 0,
                }
            )
        )
    metadata = new_table_metadata(
        schema,
        spec,
        SortOrder(),
        str(tmp_path),
        {"format-version": "3"},
    ).model_copy(
        update={
            "snapshots": snapshot_list,
            "current_snapshot_id": len(snapshot_list),
            "last_sequence_number": len(snapshot_list),
            "next_row_id": 1000,
        }
    )
    location = tmp_path / "lineage.metadata.json"
    # `model_dump_json` refuses v3.
    dump = metadata.model_dump(mode="json", by_alias=True, exclude_none=True)
    location.write_text(json.dumps(dump))
    return str(location)


def _lineage_plugin(plmonkeypatch: PlMonkeyPatch) -> bool:
    """Require the plugin planner. False if the plugin cannot plan row lineage."""
    plugin = pytest.importorskip("polars_iceberg")
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
    return "polars.io_plugin.iceberg.v2" in plugin._polars_io_plugin_ids


@pytest.mark.write_disk
def test_scan_iceberg_row_lineage_inheritance(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # DELETED does not use up IDs, a stored first row ID is kept, and the EXISTING
    # entry of file "c" has no data sequence number.
    location = _lineage_table(
        tmp_path,
        {"a": [1, 2, 3], "b": [4, 5], "c": [6], "d": [7, 8]},
        {
            "m": (
                1,
                [
                    ("DELETED", "a", 1, None),
                    ("ADDED", "b", 1, None),
                    ("EXISTING", "c", None, None),
                    ("EXISTING", "d", 1, 500),
                ],
            )
        },
        [("append", [("m", 100)])],
    )
    available = _lineage_plugin(plmonkeypatch)
    q = pl.scan_iceberg(location, row_lineage=True)
    if not available:
        with pytest.raises(NotImplementedError, match=r"iceberg\.v2"):
            q.collect()
        return
    assert q.select("v", "_row_id").collect().sort("v").rows() == [
        (4, 100),
        (5, 101),
        (6, 102),
        (7, 500),
        (8, 501),
    ]
    # Only a query that reads the version needs the sequence number.
    other = pl.LazyFrame({"_row_id": [102]})
    assert q.select("_row_id").join(other, on="_row_id").collect().rows() == [(102,)]
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"c\.parquet"):
        q.select("_last_updated_sequence_number").collect()
    ctx = pl.SQLContext()
    ctx.register("t", q)
    assert ctx.execute("SELECT v FROM t WHERE _row_id = 501").collect().rows() == [(8,)]
    # explain() lists the lineage columns the scan outputs.
    plan = q.select("_row_id").join(other, on="_row_id").explain()
    assert [x.strip() for x in plan.splitlines() if "LINEAGE" in x] == [
        "ROW_LINEAGE: _row_id"
    ]
    plan = q.filter(pl.col("_last_updated_sequence_number") == 1).select("v").explain()
    assert "ROW_LINEAGE: _last_updated_sequence_number" in plan


@pytest.mark.write_disk
def test_scan_iceberg_row_lineage_upgrade_range(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Lists 1 and 2 model pre-upgrade lists without first row IDs. List 3 assigns
    # them, list 4 keeps them.
    location = _lineage_table(
        tmp_path,
        {"a": [10, 11], "b": [20, 21], "c": [30], "d": [40]},
        {
            "m1": (1, [("ADDED", "a", 1, None)]),
            "m2": (2, [("ADDED", "b", 2, None)]),
            "m3": (3, [("ADDED", "c", 3, None)]),
            "m4": (4, [("ADDED", "d", 4, None)]),
        },
        [
            ("append", [("m1", None)]),
            ("append", [("m2", None), ("m1", None)]),
            ("append", [("m3", 0), ("m2", 1), ("m1", 3)]),
            ("append", [("m4", 5), ("m3", 0), ("m2", 1), ("m1", 3)]),
        ],
    )

    def rows(**kwargs: Any) -> list[tuple[int, int | None, int | None]]:
        q = pl.scan_iceberg(location, row_lineage=True, **kwargs)
        return q.collect().sort("v").rows()

    if not _lineage_plugin(plmonkeypatch):
        with pytest.raises(NotImplementedError, match=r"iceberg\.v2"):
            rows()
        return
    b, c, d = [(20, 1, 2), (21, 2, 2)], [(30, 0, 3)], [(40, 5, 4)]
    assert rows() == [(10, 3, 1), (11, 4, 1), *b, *c, *d]
    assert rows(snapshot_id=2) == [(v, None, None) for v in (10, 11, 20, 21)]
    assert rows(from_snapshot_id_exclusive=1) == [*b, *c, *d]
    span = {"from_snapshot_id_exclusive": 1, "to_snapshot_id_inclusive": 3}
    assert rows(**span) == [*b, *c]
    span["to_snapshot_id_inclusive"] = 2
    assert rows(**span) == [(20, None, None), (21, None, None)]


@pytest.mark.write_disk
def test_scan_iceberg_row_lineage_range_rules(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    files = {"a": [10], "b": [20], "c": [30]}

    def rows(location: str, **kwargs: Any) -> list[Any]:
        q = pl.scan_iceberg(location, row_lineage=True, **kwargs)
        return q.collect().sort("v").rows()

    # The first list after the upgrade belongs to a delete, which an incremental
    # range does not read. A later append carries the manifest of "b".
    (tmp_path / "delete").mkdir()
    delete = _lineage_table(
        tmp_path / "delete",
        files,
        {
            "m1": (1, [("ADDED", "a", 1, None)]),
            "m2": (2, [("ADDED", "b", 2, None)]),
            "m4": (4, [("ADDED", "c", 4, None)]),
        },
        [
            ("append", [("m1", None)]),
            ("append", [("m2", None), ("m1", None)]),
            ("delete", [("m2", 1), ("m1", 0)]),
            ("append", [("m4", 2), ("m2", 1), ("m1", 0)]),
        ],
    )
    # The first list after the upgrade merges the manifest of "b" into "m3".
    (tmp_path / "merge").mkdir()
    merge = _lineage_table(
        tmp_path / "merge",
        files,
        {
            "m1": (1, [("ADDED", "a", 1, None)]),
            "m2": (2, [("ADDED", "b", 2, None)]),
            "m3": (3, [("EXISTING", "b", 2, None), ("ADDED", "c", 3, None)]),
        },
        [
            ("append", [("m1", None)]),
            ("append", [("m2", None), ("m1", None)]),
            ("append", [("m3", 0), ("m1", 2)]),
        ],
    )
    # "m4" holds an ADDED entry of "a" from snapshot 1, outside the range.
    (tmp_path / "entry").mkdir()
    entry = _lineage_table(
        tmp_path / "entry",
        files,
        {
            "m1": (1, [("ADDED", "a", 1, None)]),
            "m2": (2, [("ADDED", "a", 2, None)]),
            "m3": (3, [("DELETED", "a", 2, None)]),
            "m4": (4, [("ADDED", "a", 1, None)]),
        },
        [
            ("append", [("m1", 90)]),
            ("append", [("m2", 100)]),
            ("delete", [("m3", 101)]),
            ("append", [("m4", 101)]),
        ],
    )
    if not _lineage_plugin(plmonkeypatch):
        with pytest.raises(NotImplementedError, match=r"iceberg\.v2"):
            rows(delete)
        return
    span = {"from_snapshot_id_exclusive": 1, "to_snapshot_id_inclusive": 3}
    assert rows(delete, **span) == [(20, None, None)]
    assert rows(delete, from_snapshot_id_exclusive=1) == [(20, 1, 2), (30, 2, 4)]
    assert rows(merge, **span) == [(20, None, None), (30, 1, 3)]
    assert rows(merge) == [(10, 2, 1), (20, 0, 2), (30, 1, 3)]
    assert rows(entry, from_snapshot_id_exclusive=1) == [(10, 100, 2)]


@pytest.mark.write_disk
def test_scan_iceberg_row_lineage_readded_file(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # File "x" is appended in partition 1, removed, and appended again in partition 2.
    location = _lineage_table(
        tmp_path,
        {"x": [42]},
        {
            "m1": (1, [("ADDED", "x", 1, None)]),
            "m2": (2, [("DELETED", "x", 1, None)]),
            "m3": (3, [("ADDED", "x", 3, None)]),
        },
        [
            ("append", [("m1", 100)]),
            ("delete", [("m2", 101)]),
            ("append", [("m3", 101)]),
        ],
        partitions={"m1": 1, "m2": 1, "m3": 2},
    )
    q = pl.scan_iceberg(location, row_lineage=True, to_snapshot_id_inclusive=3)
    if not _lineage_plugin(plmonkeypatch):
        with pytest.raises(NotImplementedError, match=r"iceberg\.v2"):
            q.collect()
        return
    pruned = q.filter(pl.col("p") == 1)
    assert q.collect().sort("p").rows() == [(42, 1, 100, 1), (42, 2, 101, 3)]
    assert pruned.collect().rows() == [(42, 1, 100, 1)]
    other = pl.LazyFrame({"v": [42]})
    assert q.select("v").join(other, on="v").collect().rows() == [(42,), (42,)]
    assert pruned.select("v").collect().rows() == [(42,)]


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("key_id", "stored_type"),
    [(2147483540, pa.int64()), (2147483539, pa.int64()), (1, pa.string())],
    ids=["row_id_key", "sequence_number_key", "string_row_id"],
)
@pytest.mark.parametrize("lineage_column", ["_row_id", "_last_updated_sequence_number"])
def test_scan_iceberg_row_lineage_equality_deletes_without_first_row_id(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    key_id: int,
    stored_type: Any,
    lineage_column: str,
) -> None:
    if not _lineage_plugin(plmonkeypatch):
        pytest.skip("requires plugin contract iceberg.v2")
    # The data file also stores `k` under a lineage field ID. A delete keyed on that ID
    # is malformed, and only a historical schema holding the ID makes the planner
    # accept it. Key 1 is an ordinary key, with a String field under `_row_id`'s ID.
    field_id = key_id if key_id > 1 else 2147483540
    field = pa.field(
        "legacy", stored_type, metadata={"PARQUET:field_id": str(field_id)}
    )
    write_table = pq.write_table

    def write(table: pa.Table, path: str, *args: Any, **kwargs: Any) -> None:
        if not Path(path).name.startswith("eq-delete"):
            table = table.append_column(field, table["k"].cast(stored_type))
        elif key_id > 1:
            table = pa.Table.from_arrays([table["k"]], schema=pa.schema([field]))
        write_table(table, path, *args, **kwargs)

    tbl = _equality_table(tmp_path)
    data = pa.table({"k": [1, 2, 3], "v": ["a", "b", "c"]})
    with patch.object(pq, "write_table", write):
        tbl = _add_equality_deletes(tbl, _keys(99), [key_id], data=data)
        tbl = _add_equality_deletes(tbl, _keys(2), [key_id])
    path = Path(tbl.metadata_location.removeprefix("file:").removeprefix("//"))
    metadata = json.loads(path.read_text())
    # v3 without first row IDs: the lineage columns are null.
    _upgrade_to_v3(metadata)
    if key_id > 1:
        historical = copy.deepcopy(metadata["schemas"][0])
        historical["schema-id"] = 1
        historical["fields"].append(
            {"id": key_id, "name": "dropped", "required": False, "type": "long"}
        )
        metadata["schemas"].append(historical)
        metadata["last-column-id"] = key_id
    location = tmp_path / "v3.metadata.json"
    location.write_text(json.dumps(metadata))

    q = pl.scan_iceberg(str(location), row_lineage=True, use_metadata_statistics=False)
    expect = [(1, "a", None, None), (3, "c", None, None)]
    assert q.collect().rows() == expect
    assert q.select("k").collect().rows() == [(1,), (3,)]
    assert q.select(lineage_column).collect().rows() == [(None,), (None,)]
    assert q.head(99).collect().rows() == expect


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("unsigned", "signed", "overflow"),
    [(pl.UInt32, pl.Int32, 2**31), (pl.UInt64, pl.Int64, 2**63)],
)
def test_scan_iceberg_unsigned_parquet_fields(
    tmp_path: Path, unsigned: pl.DataType, signed: pl.DataType, overflow: int
) -> None:
    # PyIceberg maps Arrow uint32/uint64 to Iceberg int/long but writes the
    # Parquet field as unsigned.
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'iceberg_catalog.sqlite'}",
        warehouse=format_file_uri_iceberg(tmp_path),
    )
    catalog.create_namespace("ns")

    df = pl.DataFrame({"a": [1, 2, None]}, schema={"a": unsigned})
    tbl = catalog.create_table("ns.t", schema=df.to_arrow().schema)
    tbl.append(df.to_arrow())

    expected = df.cast(signed)
    q = pl.scan_iceberg(tbl)
    assert q.collect_schema() == {"a": signed}
    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(q.filter(pl.col("a") > 1).collect(), expected.slice(1, 1))

    # PyIceberg can't write stats for this, so add a stats-less file directly.
    path = tmp_path / "overflow.parquet"
    pq.write_table(
        pl.DataFrame({"a": [overflow]}, schema={"a": unsigned}).to_arrow(),
        path,
        write_statistics=False,
    )
    tbl.add_files([str(path)])

    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.scan_iceberg(tbl).collect()
