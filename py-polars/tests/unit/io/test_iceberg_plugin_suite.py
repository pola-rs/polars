"""
Re-runs the Iceberg test suite (`test_iceberg.py`) with the plugin planner.

Scans resolved by the engine (`IcebergScanResolver.to_dataset_scan`) are planned with
the `polars_iceberg` plugin. Tests calling `_to_dataset_scan_impl()` directly inspect
the PyIceberg planner's intermediate data and keep using it, as do scans with
`reader_override="pyiceberg"`.
"""

from __future__ import annotations

import functools
import threading
from typing import Any

import pytest

pytest.importorskip("polars_iceberg")

import polars_iceberg

import polars.io.iceberg._dataset as iceberg_dataset
from polars.io.iceberg._maintenance import _pyiceberg_rounds_doubles
from tests.unit.io.test_iceberg import *  # noqa: F403

# These tests count the reads of PyIceberg's FileIO, which the plugin planner does not
# use: it reads through Polars' storage, cached on the Rust side (tested in
# `test_iceberg_plugin.py`).
_XFAIL_METADATA_FILE_CACHE = [
    "test_scan_iceberg_metadata_file_cache",
    "test_scan_iceberg_metadata_file_cache_disabled",
    "test_scan_iceberg_metadata_file_cache_incremental",
]


def _xfail_copy(
    f: Any,
    reason: str,
    raises: type[BaseException] | tuple[type[BaseException], ...] | None = None,
) -> Any:
    # Wrap so the mark does not leak onto the test in `test_iceberg.py`.
    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return f(*args, **kwargs)

    return pytest.mark.xfail(reason=reason, raises=raises, strict=True)(wrapper)


for _name in _XFAIL_METADATA_FILE_CACHE:
    globals()[_name] = _xfail_copy(
        globals()[_name], "plugin planner does not read through the PyIceberg FileIO"
    )

# The plugin plans the files itself, not with PyIceberg's `plan_files`.
test_scan_iceberg_native_reads_use_planning_file_io = _xfail_copy(
    test_scan_iceberg_native_reads_use_planning_file_io,  # noqa: F405
    "the plugin planner does not plan with PyIceberg",
    raises=AssertionError,
)

# The plugin cannot read a removed metadata file: the scan falls back to the PyIceberg
# planner, which the suite does not allow.
test_scan_iceberg_metadata_file_removed_after_load = _xfail_copy(
    test_scan_iceberg_metadata_file_removed_after_load,  # noqa: F405
    "falls back to the PyIceberg planner",
    raises=FileNotFoundError,
)


def _xfail_cases(
    f: Any,
    reason: str,
    cases: dict[str, type[BaseException] | tuple[type[BaseException], ...]],
    expect: dict[str, Any] | None = None,
) -> Any:
    # Strict xfail of the cases in `cases`. `expect` overrides the `expect` argument.
    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        case = kwargs.get("case", "")
        if expect is not None and case in expect:
            kwargs["expect"] = expect[case]
        if (raises := cases.get(case)) is None:
            return f(*args, **kwargs)
        try:
            f(*args, **kwargs)
        except raises:
            pytest.xfail(reason)
        pytest.fail(f"[XPASS(strict)] {reason}")

    return wrapper


if "polars.io_plugin.iceberg.v2" not in polars_iceberg._polars_io_plugin_ids:
    # A plugin without `iceberg.v2` refuses equality deletes; the refusal test fails
    # on its message instead.
    for _name in [
        n
        for n in list(globals())
        if n.startswith("test_scan_iceberg_equality_")
        or n == "test_dml_iceberg_equality_deletes_concurrent_delete"
    ]:
        globals()[_name] = _xfail_copy(
            globals()[_name],
            "the plugin refuses equality deletes",
            raises=(AssertionError, NotImplementedError)
            if _name == "test_scan_iceberg_equality_deletes_refused"
            else NotImplementedError,
        )
else:
    # The plugin loads metadata paths, so PyIceberg's FileIO opens nothing.
    test_scan_iceberg_metadata_path_file_cache = _xfail_copy(
        test_scan_iceberg_metadata_path_file_cache,  # noqa: F405
        "the plugin does not load metadata files with PyIceberg",
        raises=AssertionError,
    )
    # The plugin plans equality deletes of double partitions, which the PyIceberg
    # planner refuses (`pytest.raises` fails with `Failed`).
    test_scan_iceberg_equality_deletes_float_partitions = _xfail_copy(
        test_scan_iceberg_equality_deletes_float_partitions,  # noqa: F405
        "the plugin plans double partitions",
        raises=pytest.fail.Exception,
    )
    if _pyiceberg_rounds_doubles():
        # The PyIceberg planner refuses this scan. The plugin plans it.
        test_scan_iceberg_equality_deletes_double_partition_filter = _xfail_copy(
            test_scan_iceberg_equality_deletes_double_partition_filter,  # noqa: F405
            "the plugin reads double partition values exactly",
            raises=pytest.fail.Exception,
        )
    test_scan_iceberg_equality_deletes_refused = _xfail_cases(
        test_scan_iceberg_equality_deletes_refused,  # noqa: F405
        "the plugin plans double partitions, and refuses an ORC data file itself",
        {
            # The plugin refuses the ORC file, the suite forbids the fallback.
            "reader_fallback": AssertionError,
        },
        # The plugin plans the double partitions: the deletes apply.
        expect={"nested_float_partition": [], "nan_partition": [(0, 1.0)]},
    )

_in_engine_call = threading.local()
_to_dataset_scan = iceberg_dataset.IcebergScanResolver.to_dataset_scan


def _to_dataset_scan_with_plugin(self: Any, **kwargs: Any) -> Any:
    _in_engine_call.value = True
    try:
        return _to_dataset_scan(self, **kwargs)
    finally:
        _in_engine_call.value = False


@pytest.fixture(autouse=True)
def _route_engine_scans_to_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        iceberg_dataset,
        "use_plugin_planner",
        lambda: getattr(_in_engine_call, "value", False),
    )
    # Fail instead of silently planning unsupported tables with PyIceberg, so that
    # passing tests are known to use the plugin.
    monkeypatch.setattr(
        iceberg_dataset,
        "plugin_planner_required",
        lambda: getattr(_in_engine_call, "value", False),
    )
    monkeypatch.setattr(
        iceberg_dataset.IcebergScanResolver,
        "to_dataset_scan",
        _to_dataset_scan_with_plugin,
    )
