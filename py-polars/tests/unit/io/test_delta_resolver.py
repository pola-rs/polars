from __future__ import annotations

import pickle
import shutil
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pytest
from deltalake import DeltaTable

import polars as pl
from polars.io.cloud._utils import NoPickleOption
from polars.io.delta._scan_resolver import DeltaScanResolver
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch


@pytest.fixture(params=["deltalake", "pyarrow"])
def planner(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def test_resolver_operation_order_and_empty_projection(
    tmp_path: Path, planner: str
) -> None:
    frame = pl.DataFrame({"a": range(8), "b": range(8, 16)})
    frame.write_delta(tmp_path)
    scan = pl.scan_delta(tmp_path, use_pyarrow=planner == "pyarrow")
    for query, expected in [
        (scan.head(3).filter(pl.col("a") > 1), frame.head(3).filter(pl.col("a") > 1)),
        (scan.filter(pl.col("a") > 1).head(3), frame.filter(pl.col("a") > 1).head(3)),
        (scan.slice(2, 3), frame.slice(2, 3)),
        (scan.slice(-3, 2), frame.slice(-3, 2)),
        (
            scan.filter(pl.col("b") > 10).select("a"),
            frame.filter(pl.col("b") > 10).select("a"),
        ),
        (scan.select(pl.len()), pl.DataFrame({"len": [8]}, schema={"len": pl.UInt32})),
        (scan.select(pl.col("b").sum()), frame.select(pl.col("b").sum())),
    ]:
        assert_frame_equal(query.collect(), expected)
    assert scan.select(pl.len()).collect().item() == 8
    assert scan.drop("*").collect().height == frame.height


@pytest.mark.parametrize("operation", ["self_join", "concat"])
def test_resolver_shared_frame_single_resolution(
    tmp_path: Path, planner: str, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    frame = pl.DataFrame({"a": [1, 2, 3]})
    frame.write_delta(tmp_path)
    calls = []
    original = DeltaScanResolver.resolve_lazyframe

    def capture(self: DeltaScanResolver, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(DeltaScanResolver, "resolve_lazyframe", capture)
    scan = pl.scan_delta(tmp_path, use_pyarrow=planner == "pyarrow")
    query = (
        scan.join(scan, on="a") if operation == "self_join" else pl.concat([scan, scan])
    )
    assert query.collect().height == (3 if operation == "self_join" else 6)
    assert len(calls) == 1
    plan = query.explain()
    assert plan.count("CACHE[id:") == 2


def test_resolver_live_schema_change_rejected(tmp_path: Path, planner: str) -> None:
    pl.DataFrame({"a": [1]}).write_delta(tmp_path)
    table = DeltaTable(tmp_path)
    scan = pl.scan_delta(table, use_pyarrow=planner == "pyarrow")
    assert scan.collect_schema() == {"a": pl.Int64}
    pl.DataFrame({"a": ["changed"]}).write_delta(
        table, mode="overwrite", delta_write_options={"schema_mode": "overwrite"}
    )
    with pytest.raises(pl.exceptions.SchemaError, match="schema changed"):
        scan.collect()


@pytest.mark.parametrize("pickled", [False, True])
def test_resolver_explicit_version_rejects_replaced_table(
    tmp_path: Path, planner: str, pickled: bool
) -> None:
    pl.DataFrame({"a": [1]}).write_delta(tmp_path)
    scan = pl.scan_delta(
        DeltaTable(tmp_path), version=0, use_pyarrow=planner == "pyarrow"
    )
    if pickled:
        scan = pickle.loads(pickle.dumps(scan))
    # The scan reopens the URI for time travel: another table there is not its table.
    shutil.rmtree(tmp_path)
    pl.DataFrame({"a": [2]}).write_delta(tmp_path)
    with pytest.raises(pl.exceptions.ComputeError, match="it was replaced"):
        scan.collect()


@pytest.mark.parametrize("pickled", [False, True])
def test_resolver_explicit_version_of_recreated_table(
    tmp_path: Path, planner: str, pickled: bool
) -> None:
    # Re-creating a table over its history gives it a new id: an older version of the
    # same log is still the supplied table's.
    pl.DataFrame({"a": [1]}).write_delta(tmp_path)
    DeltaTable.create(tmp_path, schema=pa.schema([("c", pa.int64())]), mode="overwrite")
    table = DeltaTable(tmp_path)
    assert table.version() == 1
    scan = pl.scan_delta(table, version=0, use_pyarrow=planner == "pyarrow")
    if pickled:
        scan = pickle.loads(pickle.dumps(scan))
    assert scan.collect().to_dict(as_series=False) == {"a": [1]}


def test_resolver_runtime_filter_mixed_scan_and_repeated_collect(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Exercise runtime-filter attachment even though the probe scans are small.
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    frame = pl.DataFrame({"x": range(300)})
    frame.write_delta(tmp_path / "delta")
    frame.write_parquet(tmp_path / "data.parquet")
    query = pl.concat(
        [
            pl.scan_delta(tmp_path / "delta"),
            pl.scan_parquet(tmp_path / "data.parquet"),
        ]
    ).join(pl.LazyFrame({"x": [150, 160]}).filter(pl.col("x") > 0), on="x")
    assert query.explain(engine="streaming").count("dynamic_predicate()") == 2
    expected = pl.DataFrame({"x": [150, 150, 160, 160]})
    for _ in range(2):
        assert_frame_equal(query.collect(engine="streaming").sort("x"), expected)
        assert query.explain(engine="streaming").count("dynamic_predicate()") == 2


def test_resolver_shared_scan_independent_runtime_filters(tmp_path: Path) -> None:
    frame = pl.DataFrame({"x": range(300)})
    frame.write_delta(tmp_path)
    scan = pl.scan_delta(tmp_path)
    left = scan.join(pl.LazyFrame({"x": [150, 160]}).filter(pl.col("x") > 0), on="x")
    right = scan.join(pl.LazyFrame({"x": [50, 60]}).filter(pl.col("x") > 0), on="x")
    query = pl.concat([left, right])
    expected = pl.DataFrame({"x": [50, 60, 150, 160]})
    for _ in range(2):
        assert_frame_equal(query.collect(engine="streaming").sort("x"), expected)
    assert query.explain(engine="streaming").count("CACHE[id:") == 2


def test_resolver_metadata_count_needs_no_data_file(
    tmp_path: Path, planner: str
) -> None:
    if planner == "pyarrow":
        pytest.skip("PyArrow reads its own file metadata")
    frame = pl.DataFrame({"a": range(8)})
    frame.write_delta(tmp_path)
    scan = pl.scan_delta(tmp_path)
    scan.collect_schema()
    for path in tmp_path.glob("*.parquet"):
        path.unlink()
    assert scan.select(pl.len()).collect().item() == 8


@pytest.mark.parametrize(
    "counts", [[None], [-1], ["bad"], [True], [1 << 64], [1, None]]
)
def test_resolver_ignores_incomplete_or_malformed_metadata_counts(
    counts: list[Any],
) -> None:
    from polars.io.delta._scan_resolver import _metadata_row_count

    # Object dtype permits values outside the integer contract in this unit probe.
    statistics = pl.DataFrame({"len": pl.Series(counts, dtype=pl.Object)})
    assert (
        _metadata_row_count(statistics, len(counts), None, has_deletion_vectors=False)
        is None
    )


def test_resolver_metadata_count_completeness_and_deletions() -> None:
    from polars.io.delta._scan_resolver import _metadata_row_count

    assert _metadata_row_count(None, 1, None, has_deletion_vectors=False) is None
    assert (
        _metadata_row_count(
            pl.DataFrame({"other": [1]}), 1, None, has_deletion_vectors=False
        )
        is None
    )
    assert (
        _metadata_row_count(
            pl.DataFrame({"len": [8]}), 2, None, has_deletion_vectors=False
        )
        is None
    )
    assert (
        _metadata_row_count(
            pl.DataFrame({"len": [None]}), 1, None, has_deletion_vectors=False
        )
        is None
    )
    assert _metadata_row_count(
        pl.DataFrame({"len": []}), 0, None, has_deletion_vectors=False
    ) == (0, 0)
    assert (
        _metadata_row_count(
            pl.DataFrame({"len": [8]}), 1, None, has_deletion_vectors=True
        )
        is None
    )


def test_resolver_concurrent_first_lookups_adopt_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import polars.io.delta._utils as delta_utils

    pl.DataFrame({"a": [1]}).write_delta(tmp_path)
    resolver = DeltaScanResolver(
        table_=NoPickleOption(None),
        table_uri_=str(tmp_path),
        version=None,
        storage_options=None,
        credential_provider_builder=None,
        delta_table_options=None,
        use_pyarrow=False,
        pyarrow_options=None,
    )
    original = delta_utils._get_delta_lake_table
    calls = 0
    inner_version: list[int] = []
    second_opened = threading.Event()

    def lookup(**kwargs: Any) -> DeltaTable:
        nonlocal calls
        calls += 1
        table = original(**kwargs)
        if calls > 1:
            second_opened.set()
            return table
        # This is the older lookup: it read its snapshot, then the table was
        # appended to and a second thread looked it up and finished first.
        pl.DataFrame({"a": [2]}).write_delta(tmp_path, mode="append")
        inner = threading.Thread(
            target=lambda: inner_version.append(resolver.table().version())
        )
        inner.start()
        second_opened.wait(timeout=0.2)
        lookup.inner = inner  # type: ignore[attr-defined]
        return table

    monkeypatch.setattr(delta_utils, "_get_delta_lake_table", lookup)
    outer_version = resolver.table().version()
    lookup.inner.join()  # type: ignore[attr-defined]
    assert inner_version == [outer_version] == [resolver.table().version()]


def test_pyarrow_filter_orders_enum_by_category_not_by_string(
    io_files_path: Path,
) -> None:
    schema = pa.schema(
        [
            pl.DataFrame({"name": pl.Series(["Joey"], dtype=pl.Enum(["Joey", "Ivan"]))})
            .to_arrow(compat_level=pl.CompatLevel.oldest())
            .schema.field("name"),
            pa.field("age", pa.int64()),
        ]
    )
    scan = pl.scan_delta(
        io_files_path / "delta-table",
        version=0,
        use_pyarrow=True,
        pyarrow_options={"schema": schema},
    )
    eager = scan.collect()
    for predicate in [
        pl.col("name") < "Ivan",
        pl.col("name").is_between(pl.lit("Joey"), pl.lit("Ivan")),
    ]:
        assert_frame_equal(scan.filter(predicate).collect(), eager.filter(predicate))
    assert eager.filter(pl.col("name") < "Ivan").height == 1


@pytest.mark.parametrize("dtype", ["list", "struct"])
def test_pyarrow_filter_compares_nested_columns_in_polars(
    tmp_path: Path, dtype: str
) -> None:
    make = (lambda v: [v]) if dtype == "list" else (lambda v: {"f": v})
    frame = pl.DataFrame({"x": [make(1), make(2)], "y": [make(1), make(3)]})
    frame.write_delta(tmp_path)
    scan = pl.scan_delta(tmp_path, use_pyarrow=True)
    for predicate in [pl.col("x") == pl.col("y"), pl.col("x") != pl.col("y")]:
        assert_frame_equal(scan.filter(predicate).collect(), frame.filter(predicate))


def test_pyarrow_scan_is_keyed_by_the_version_of_its_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pl.DataFrame({"a": [1, 2]}).write_delta(tmp_path)
    resolver = DeltaScanResolver(
        table_=NoPickleOption(DeltaTable(tmp_path)),
        table_uri_=str(tmp_path),
        use_pyarrow=True,
        version=None,
        storage_options=None,
        credential_provider_builder=None,
        delta_table_options=None,
        pyarrow_options=None,
    )
    # Another collection of the same scan replaces the shared slot right after this
    # one stored the version of its dataset: the key must not be read back from it.
    stored: list[int | None] = []

    def get(self: DeltaScanResolver) -> int | None:
        return 999 if len(stored) >= 2 else stored[-1]

    def set_(self: DeltaScanResolver, value: int | None) -> None:
        stored.append(value)

    monkeypatch.setattr(DeltaScanResolver, "_resolved_version", property(get, set_))
    _, props = resolver.resolve_lazyframe(
        projection=None,
        limit=None,
        filters=[],
        filter_columns=[],
        filter_drop_columns_idx=None,
        existing_resolved_version_key=None,
    )
    assert props.version_key == "0"


def test_pyarrow_filter_is_applied_again_to_what_the_dataset_returns(
    tmp_path: Path,
) -> None:
    pl.DataFrame({"a": [1, 2]}).write_delta(tmp_path)
    appended = pl.DataFrame({"a": [3, 4], "b": [1.0, None]})
    appended.write_delta(
        tmp_path, mode="append", delta_write_options={"schema_mode": "merge"}
    )
    scan = pl.scan_delta(tmp_path, use_pyarrow=True)
    eager = scan.collect()
    for predicate in [
        pl.col("b").is_not_null(),
        pl.col("b") < 5,
    ]:
        assert_frame_equal(
            scan.filter(predicate).collect(),
            eager.filter(predicate),
            check_row_order=False,
        )


def test_pyarrow_filter_on_a_retyped_column_is_applied_in_polars(
    tmp_path: Path,
) -> None:
    pl.DataFrame({"s": ["1", "2", "10"]}).write_delta(tmp_path)
    scan = pl.scan_delta(
        tmp_path,
        use_pyarrow=True,
        pyarrow_options={"schema": pa.schema([pa.field("s", pa.int64())])},
    )
    eager = scan.collect()
    for predicate in [pl.col("s") > 5, pl.col("s") < 5, pl.col("s").is_in([2, 10])]:
        assert_frame_equal(
            scan.filter(predicate).collect(),
            eager.filter(predicate),
            check_row_order=False,
        )


def test_pyarrow_filter_date_membership_with_a_time_of_day_literal(
    tmp_path: Path,
) -> None:
    from datetime import date, datetime

    pl.DataFrame({"d": [date(2024, 1, 1), date(2024, 1, 2)]}).write_delta(tmp_path)
    scan = pl.scan_delta(
        tmp_path,
        use_pyarrow=True,
        pyarrow_options={"schema": pa.schema([pa.field("d", pa.date64())])},
    )
    eager = scan.collect()
    predicate = pl.col("d").is_in([datetime(2024, 1, 1, 12)])
    assert_frame_equal(scan.filter(predicate).collect(), eager.filter(predicate))
